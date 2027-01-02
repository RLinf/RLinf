# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LIBERO Pi0.5 adapter for the SGLang action endpoint."""

import base64
import io
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image

from rlinf.models.embodiment.openpi.modules.model import IMAGE_KEYS, IMAGE_RESOLUTION
from rlinf.models.embodiment.sglang_adapter import RequestContext, SGLangEmbodiedAdapter


def _observation_array(value: torch.Tensor | np.ndarray) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu()
        if value.dtype in (torch.bfloat16, torch.float16):
            value = value.float()
    return np.asarray(value)


def _encode_image(value: torch.Tensor | np.ndarray) -> dict[str, str]:
    pixels = _observation_array(value)
    if np.issubdtype(pixels.dtype, np.floating):
        pixels = (255 * pixels).astype(np.uint8)
    if pixels.shape[0] == 3:
        pixels = pixels.transpose(1, 2, 0)
    image = Image.fromarray(pixels)
    height, width = IMAGE_RESOLUTION
    if image.size != (width, height):
        scale = max(image.width / width, image.height / height)
        resized = image.resize(
            (int(image.width / scale), int(image.height / scale)),
            resample=Image.Resampling.BILINEAR,
        )
        image = Image.new(resized.mode, (width, height))
        x, y = (width - resized.width) // 2, (height - resized.height) // 2
        image.paste(resized, (x, y))
    stream = io.BytesIO()
    image.save(stream, format="PNG", compress_level=1)
    return {"b64_json": base64.b64encode(stream.getvalue()).decode("ascii")}


class OpenpiSGLangAdapter(SGLangEmbodiedAdapter):
    """Apply Pi0.5 LIBERO quantile and token transforms around each request."""

    def __init__(self, cfg: DictConfig, rank: int) -> None:
        from sentencepiece import SentencePieceProcessor

        model = cfg.rollout.model
        self.config_name = model.openpi.config_name
        if (
            not model.pi05
            or self.config_name != "pi05_libero"
            or cfg.env.eval.env_type != "libero"
        ):
            raise ValueError(
                "SGLang OpenPI evaluation requires pi05_libero and a LIBERO environment"
            )
        self.horizon = int(model.openpi.action_horizon)
        self.model_dim = int(model.openpi.model_action_dim)
        self.env_dim = int(model.action_dim)
        self.chunk = int(model.num_action_chunks)
        self.steps = int(model.openpi.num_steps)
        if not 0 < self.chunk <= self.horizon:
            raise ValueError(
                f"Expected 1 <= num_action_chunks <= {self.horizon}, got {self.chunk}"
            )
        data_cfg = model.get("openpi_data") or {}
        norm_path = data_cfg.get("norm_stats_path") or (
            Path(model.model_path) / "physical-intelligence/libero/norm_stats.json"
        )
        norm_path = Path(norm_path).expanduser()
        if norm_path.is_dir():
            norm_path = norm_path / "norm_stats.json"
        norm_stats = json.loads(norm_path.read_text())["norm_stats"]
        self.state_q01 = np.asarray(norm_stats["state"]["q01"])
        self.state_q99 = np.asarray(norm_stats["state"]["q99"])
        self.action_q01 = np.asarray(norm_stats["actions"]["q01"])[: self.env_dim]
        self.action_q99 = np.asarray(norm_stats["actions"]["q99"])[: self.env_dim]

        tokenizer_path = data_cfg.get("tokenizer_path")
        if tokenizer_path is None:
            from huggingface_hub import hf_hub_download

            tokenizer_path = hf_hub_download(
                "google/paligemma-3b-pt-224", "tokenizer.model"
            )
        self.tokenizer = SentencePieceProcessor(
            model_file=str(Path(tokenizer_path).expanduser())
        )
        self.max_token_len = int(model.openpi.max_token_len)
        self.rng = None
        seed = model.openpi.get("eval_seed")
        if seed is not None:
            from rlinf.scheduler import Worker

            self.rng = torch.Generator(device=Worker.torch_device_type).manual_seed(
                seed
            )

    @staticmethod
    def request_groups(env_obs: dict[str, Any]) -> list[list[int]]:
        """Split the env batch into the single observations supported by Pi0.5."""
        return [[i] for i in range(len(env_obs["task_descriptions"]))]

    def encode_request(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "eval",
        context: RequestContext | None = None,
    ) -> tuple[dict, torch.Tensor]:
        """Encode transformed RGB views, masks and the native tokenizer output."""
        task = env_obs["task_descriptions"][0]
        prompt = task.strip().replace("_", " ").replace("\n", " ")
        # pi05_libero uses the prompt without discretized state tokens.
        tokens = self.tokenizer.encode(prompt, add_bos=True)
        tokens += self.tokenizer.encode("\n")
        tokens = tokens[: self.max_token_len]
        padding = self.max_token_len - len(tokens)
        state = _observation_array(env_obs["states"][0])
        q01 = self.state_q01[: state.size]
        q99 = self.state_q99[: state.size]
        state = (state - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
        observation = {
            "images": {
                IMAGE_KEYS[0]: _encode_image(env_obs["main_images"][0]),
                IMAGE_KEYS[1]: _encode_image(env_obs["wrist_images"][0]),
            },
            "image_masks": dict(zip(IMAGE_KEYS, (True, True, False), strict=True)),
            "camera_order": list(IMAGE_KEYS),
            "state": state.tolist(),
            "tokens": tokens + [0] * padding,
            "token_masks": [True] * len(tokens) + [False] * padding,
        }
        if self.rng is not None:
            observation["noise"] = torch.randn(
                (1, self.horizon, self.model_dim),
                generator=self.rng,
                device=self.rng.device,
            )[0].tolist()
        padded_state = np.pad(state, (0, max(self.model_dim - state.size, 0)))
        return {
            "input": {
                "task": task,
                "observation": observation,
            },
            "parameters": {
                "num_inference_steps": self.steps,
                "action_horizon": self.horizon,
            },
            "runtime": {"cuda_graph": False, "prefix_cache": False},
        }, torch.from_numpy(padded_state).unsqueeze(0)

    def decode_response(
        self,
        response: dict,
        state: torch.Tensor,
        mode: Literal["train", "eval"] = "eval",
    ) -> tuple[torch.Tensor, dict]:
        """Denormalize and slice the LIBERO action chunk."""
        (entry,) = response["data"]
        actions = torch.as_tensor(entry["action"]["values"], dtype=torch.float32)
        # Some servers trim the model padding to the checkpoint's LIBERO dimension.
        if actions.shape == (self.horizon, self.env_dim):
            actions = torch.nn.functional.pad(
                actions, (0, self.model_dim - self.env_dim)
            )
        if (
            actions.shape != (self.horizon, self.model_dim)
            or not torch.isfinite(actions).all()
        ):
            raise ValueError(
                f"Expected finite model actions of shape {(self.horizon, self.model_dim)}, "
                f"received {tuple(actions.shape)}"
            )
        actions = _observation_array(actions[: self.chunk, : self.env_dim])
        count = self.action_q01.size
        scale = self.action_q99 - self.action_q01 + 1e-6
        unnormalized = (actions[:, :count] + 1.0) / 2.0 * scale + self.action_q01
        actions = np.concatenate((unnormalized, actions[:, count:]), axis=-1)
        return torch.from_numpy(actions.astype(np.float32)).unsqueeze(0), {}
