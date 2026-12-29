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

"""GR00T N1.5 evaluation and PPO rollout over SGLang's ``/v1/actions/generations``.

The server owns preprocessing and action decoding. A request carries raw env
observations (uint8 main and wrist images, raw state, task strings), and the
response holds LIBERO env actions (``action_space="env"``): the server
un-normalizes with the checkpoint's statistics and maps the gripper with
``sign(1 - 2g)``, the same conversion as
:func:`rlinf.models.embodiment.gr00t.simulation_io.convert_to_libero_action_n1d5`.
The env side applies no further gripper change for ``model_type=gr00t``.

Training rollouts use the same endpoint with the RL options: one SDE step drawn
per request (as the HF rollout draws one per batch), the denoising chain,
per-element log-probs, the value and the preprocessed model inputs. The server
does not send the pixels back. The adapter rebuilds the Eagle frames from the
camera images with the HF rollout's host image path while the server runs, and
checks them against the server's fingerprint of the pixels its model consumed.
``forward_inputs`` carries them as uint8 ``eagle_frames``, which the GR00T actor
maps to the same bf16 pixel values the HF rollout stores. The adapter selects
the sampled step's log probabilities so the actor can recompute them directly.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch

from rlinf.models.embodiment.gr00t.simulation_io import (
    eagle_frames,
    eagle_pixel_table,
)
from rlinf.models.embodiment.sglang_adapter import RequestContext, SGLangEmbodiedAdapter

if TYPE_CHECKING:
    from omegaconf import DictConfig

    from rlinf.hybrid_engines.sglang.common.weight_target import SGLangWeightTarget
    from rlinf.models.embodiment.sglang_adapter import WeightLoader

# Actor tensors the server does not hold: SigLIP pooling head and lm_head.
_UNSERVED_PREFIXES = (
    "backbone.eagle_model.vision_model.vision_model.head.",
    "backbone.eagle_model.language_model.lm_head.",
)
_SERVED_PREFIXES = ("backbone.eagle_model.", "action_head.")
_WRAPPER_NAMES = ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module.", "_orig_mod.")
_VALUE_HEAD_PREFIX = "action_head.value_head."
_SERVER_MAX_SEQ_LEN = 570
_PRECISIONS = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
# Same weights as SGLang's GR00T N1.5 `pixel_fingerprint`.
_FINGERPRINT_PERIOD = 4093
# A Ray actor runs torch ops on one thread, so a train request's envs are rebuilt
# in jobs of _REBUILD_ENVS_PER_JOB on _REBUILD_THREADS threads; small jobs also stay
# in cache (measured: B=64 in about 50 ms, under the server's time for the request).
_REBUILD_THREADS = 4
_REBUILD_ENVS_PER_JOB = 2


class GR00TSGLangAdapter(SGLangEmbodiedAdapter):
    """Send one env step of GR00T N1.5 observations and parse env action chunks.

    All envs of a step go in one request: the server runs a request as one
    batch, and splitting the envs changes the padded batch and the actions.
    """

    train_endpoint = SGLangEmbodiedAdapter.eval_endpoint
    # The critic uses the pooled VLM features and state before action sampling.
    can_reuse_observation_value = True
    supports_training = True
    target_module = "policy_model"

    def __init__(self, cfg: DictConfig, rank: int) -> None:
        model_cfg = cfg.rollout.model
        del rank
        self.enable_offload = cfg.rollout.get("enable_offload", False)
        self.num_action_chunks = int(model_cfg.num_action_chunks)
        self.action_dim = int(model_cfg.action_dim)
        self.num_inference_steps = int(model_cfg.denoising_steps)
        self.model_dtype = _PRECISIONS[str(model_cfg.get("precision", "bf16"))]
        rl_cfg = model_cfg.get("rl_head_config", None) or {}
        self.noise_method = str(rl_cfg.get("noise_method", "flow_sde"))
        self.noise_level = float(rl_cfg.get("noise_level", 0.5))
        self.ignore_last = bool(rl_cfg.get("ignore_last", False))
        self.add_value_head = bool(model_cfg.get("add_value_head", False))
        # Rebuilds a train request's Eagle frames while the server runs it.
        self._rebuild_pool = ThreadPoolExecutor(
            max_workers=_REBUILD_THREADS, thread_name_prefix="gr00t-eagle-frames"
        )

    @classmethod
    def validate_training(cls, cfg: DictConfig) -> None:
        """Reject RL head settings the server's rollout does not reproduce."""
        actor_model, rollout_model = cfg.actor.model, cfg.rollout.model
        for key in (
            "model_type",
            "model_path",
            "precision",
            "num_action_chunks",
            "action_dim",
            "denoising_steps",
            "embodiment_tag",
            "obs_converter_type",
            "add_value_head",
            "rl_head_config",
        ):
            if actor_model.get(key) != rollout_model.get(key):
                raise ValueError(
                    f"GR00T SGLang training requires the same model.{key} "
                    "for actor and rollout"
                )
        rl_cfg = rollout_model.rl_head_config
        noise_method = rl_cfg.get("noise_method", "flow_sde")
        if noise_method not in ("flow_sde", "flow_cps"):
            raise ValueError(
                "GR00T SGLang rollout supports noise_method flow_sde or flow_cps, "
                f"got {noise_method!r}"
            )
        if (
            noise_method == "flow_sde"
            and rl_cfg.get("ignore_last", False)
            and rollout_model.denoising_steps < 2
        ):
            raise ValueError("ignore_last requires at least two denoising steps")
        unsupported = {
            "add_value_head": rollout_model.get("add_value_head", False),
            "disable_dropout": True,
            "joint_logprob": False,
            "noise_anneal": False,
            "safe_get_logprob": False,
            "use_vlm_value": False,
            "value_vlm_mode": "mean_token",
            "padding_value": _SERVER_MAX_SEQ_LEN,
        }
        for key, expected in unsupported.items():
            if rl_cfg.get(key, expected) != expected:
                raise ValueError(
                    f"GR00T SGLang rollout requires rl_head_config.{key}={expected!r}"
                )
        if rollout_model.get("embodiment_tag") != "libero_franka":
            raise ValueError("GR00T SGLang env actions support libero_franka only")
        server = cfg.rollout.sglang.server
        pipeline_config = server.get("pipeline_config", None) or {}
        if pipeline_config.get("materialize_dtype", "bf16") != rollout_model.precision:
            raise ValueError(
                "GR00T SGLang pipeline_config.materialize_dtype must match "
                "rollout.model.precision for action chain replay"
            )
        if rollout_model.precision != "bf16":
            raise ValueError("GR00T SGLang PPO replays bf16 state and pixel values")
        if rollout_model.get("add_value_head", False) and not (
            pipeline_config.get("with_value_head")
            or pipeline_config.get("value_head_path")
        ):
            raise ValueError(
                "add_value_head needs rollout.sglang.server.pipeline_config."
                "with_value_head=true so the server holds the synchronized critic"
            )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n15 import (
            GR00TN15DenoiseStage,
        )

        if not GR00TN15DenoiseStage.supports_action_rollout:
            raise RuntimeError(
                "GR00T training requires a SGLang checkout with GR00T N1.5 "
                "action-rollout support in the serving environment"
            )

    @staticmethod
    def map_weight_name(name: str, *, select_layer: int | None = None) -> str | None:
        """Map an actor key to its GR00T checkpoint key, or None if not served."""
        for wrapper in _WRAPPER_NAMES:
            name = name.replace(wrapper, "")
        if not name.startswith(_SERVED_PREFIXES) or name.startswith(_UNSERVED_PREFIXES):
            return None
        prefix = "backbone.eagle_model.language_model.model.layers."
        if select_layer is not None and name.startswith(prefix):
            layer = int(name.removeprefix(prefix).split(".", 1)[0])
            if layer >= select_layer:
                return None
        return name

    @classmethod
    def create_weight_target_from_config(
        cls,
        load_weights: WeightLoader,
        model_path: str,
        *,
        model_config: Mapping[str, Any],
    ) -> SGLangWeightTarget:
        """Target the server's ``policy_model`` by checkpoint keys plus the critic."""
        from rlinf.hybrid_engines.sglang.common.weight_target import (
            SGLangWeightTarget,
        )

        checkpoint = _local_checkpoint_dir(model_path)
        # The checkpoint can include language layers beyond the served backbone.
        config = json.loads((checkpoint / "config.json").read_text())
        mapper = functools.partial(
            cls.map_weight_name,
            select_layer=int(config["backbone_cfg"]["select_layer"]),
        )
        target = SGLangWeightTarget(
            load_weights,
            checkpoint_dir=checkpoint,
            target_module=cls.target_module,
            name_mapper=mapper,
        )
        target.shapes = {
            k: shape for k, shape in target.shapes.items() if mapper(k) == k
        }
        if not target.shapes:
            raise ValueError(f"No GR00T N1.5 serving weights found in {checkpoint}")
        if model_config.get("add_value_head", False) and not any(
            k.startswith(_VALUE_HEAD_PREFIX) for k in target.shapes
        ):
            target.shapes.update(_value_head_shapes())
        return target

    def request_groups(self, env_obs: dict[str, Any]) -> list[list[int]]:
        """Keep the step together even when several servers are available."""
        return [list(range(len(env_obs["task_descriptions"])))]

    def prepare_request_context(
        self, env_obs: dict[str, Any], context: RequestContext
    ) -> RequestContext:
        """Draw one SDE step and noise seed per batch before off-thread encoding."""
        if context.mode != "train":
            return context
        last = self.num_inference_steps - 1
        if self.noise_method == "flow_sde" and self.ignore_last:
            last -= 1
        return replace(
            context,
            extra={
                **context.extra,
                "sde_step": int(torch.randint(0, last + 1, (1,)).item()),
                "noise_seed": int(torch.randint(2**31 - 1, (1,)).item()),
            },
        )

    def encode_request(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "eval",
        context: RequestContext | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build the action request for every env in ``env_obs``.

        Args:
            env_obs: LIBERO observations with ``main_images`` and
                ``wrist_images`` (uint8 ``[N, H, W, 3]``), ``states``
                (``[N, 8]``) and ``task_descriptions`` (``N`` strings).
            mode: ``"eval"`` returns actions only; ``"train"`` also asks for
                the RL rollout outputs.
            context: For ``"train"``, the ``sde_step`` and
                ``noise_seed`` from :meth:`prepare_request_context`.

        Returns:
            The request payload and the state the response parser checks.
        """
        if mode not in ("train", "eval"):
            raise ValueError(f"Unsupported GR00T SGLang mode: {mode!r}")
        tasks = [str(task) for task in env_obs["task_descriptions"]]
        parameters: dict[str, Any] = {
            "action_space": "env",
            "action_chunk": self.num_action_chunks,
            "num_inference_steps": self.num_inference_steps,
        }
        state: dict[str, Any] = {"batch_size": len(tasks)}
        if mode == "train":
            if context is None:
                context = self.prepare_request_context(
                    env_obs, RequestContext(mode=mode)
                )
            sde_step = context.extra["sde_step"]
            parameters.update(
                noise_method=self.noise_method,
                noise_level=self.noise_level,
                sde_steps=[sde_step],
                noise_seed=context.extra["noise_seed"],
                return_chains=True,
                return_log_probs=True,
                return_value=self.add_value_head,
                return_model_inputs=True,
                return_pixel_values=False,
            )
            state["sde_step"] = sde_step
        payload = {
            "input": {
                "task": tasks,
                "observation": {
                    "images": {
                        "image": _uint8_images(env_obs["main_images"]),
                        "wrist_image": _uint8_images(env_obs["wrist_images"]),
                    },
                    "state": torch.as_tensor(env_obs["states"]).float().cpu().numpy(),
                },
            },
            "parameters": parameters,
            "runtime": {"response_format": "envelope", "output_format": "numpy"},
        }
        if self.enable_offload:
            # Reload can change parameter addresses baked into a captured graph.
            payload["runtime"]["cuda_graph"] = False
        if mode == "train":
            images = payload["input"]["observation"]["images"]
            state["frame_jobs"] = [
                self._rebuild_pool.submit(
                    rebuild_eagle_frames,
                    images["image"][start : start + _REBUILD_ENVS_PER_JOB],
                    images["wrist_image"][start : start + _REBUILD_ENVS_PER_JOB],
                )
                for start in range(0, len(tasks), _REBUILD_ENVS_PER_JOB)
            ]
        return payload, state

    def decode_response(
        self,
        response: dict[str, Any],
        state: dict[str, Any],
        mode: Literal["train", "eval"] = "eval",
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Restore env order and return the HF rollout layout for training."""
        data = self._records(response, state)
        if mode == "eval":
            return self._actions(data), {}
        batch = len(data)
        steps = self.num_inference_steps
        chains = _stack(data, "chains").to(self.model_dtype)
        log_probs = _stack(data, "log_probs")
        if tuple(chains.shape[1:2]) != (steps + 1,) or log_probs.shape[1] != steps:
            raise RuntimeError(
                f"GR00T rollout returned {tuple(chains.shape)} chains and "
                f"{tuple(log_probs.shape)} log-probs for {steps} denoising steps"
            )
        # One step is sampled for the entire request. Match the HF policy's
        # cast to model precision followed by fp32 scoring on the actor.
        sampled_log_probs = (
            log_probs[:, state["sde_step"], : self.num_action_chunks, : self.action_dim]
            .to(self.model_dtype)
            .float()
        )
        if self.add_value_head:
            values = _stack(data, "value").reshape(batch, 1).to(self.model_dtype)
        else:
            values = torch.zeros((batch, 1), dtype=self.model_dtype)
        inputs = {
            name: torch.from_numpy(
                np.stack([np.asarray(item["model_inputs"][name]) for item in data])
            )
            for name in data[0]["model_inputs"]
        }
        parts, fingerprints = zip(*(job.result() for job in state["frame_jobs"]))
        _check_pixel_fingerprint(
            inputs.get("pixel_fingerprint"), torch.cat(fingerprints)
        )
        frames = torch.cat(parts)
        forward_inputs = {
            "chains": chains,
            "denoise_inds": torch.full((batch, steps), state["sde_step"]),
            # The HF rollout casts every float32 model input to bf16.
            "state": inputs["state"].to(torch.bfloat16),
            "state_mask": inputs["state_mask"].bool(),
            "eagle_input_ids": inputs["input_ids"].long(),
            "eagle_attention_mask": inputs["attention_mask"].long(),
            "eagle_frames": frames,
            "eagle_image_sizes": torch.tensor(frames.shape[-2:]).expand(
                batch, frames.shape[1], 2
            ),
            "embodiment_id": inputs["embodiment_id"].long().reshape(batch),
        }
        return self._actions(data), {
            "prev_logprobs": sampled_log_probs,
            "prev_values": values,
            "forward_inputs": forward_inputs,
        }

    def _records(self, resp: dict[str, Any], state: dict[str, Any]) -> list[dict]:
        data = sorted(resp.get("data") or [], key=lambda item: item["input_index"])
        if len(data) != state["batch_size"]:
            raise RuntimeError(
                f"Expected {state['batch_size']} GR00T actions, got {len(data)}"
            )
        if any(item["input_index"] != i for i, item in enumerate(data)):
            raise RuntimeError("Invalid GR00T response input_index sequence")
        return data

    def _actions(self, data: list[dict]) -> torch.Tensor:
        actions = np.stack(
            [np.asarray(item["action"]["values"], dtype=np.float32) for item in data]
        )
        expected = (self.num_action_chunks, self.action_dim)
        if actions.shape[1:] != expected:
            raise RuntimeError(
                f"Expected GR00T action chunks of shape {expected}, "
                f"got {actions.shape[1:]}"
            )
        return torch.from_numpy(actions)


def rebuild_eagle_frames(
    main_images: np.ndarray, wrist_images: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rebuild the Eagle frames of one request and fingerprint their pixel values.

    Args:
        main_images: uint8 ``[N, H, W, 3]`` main camera frames as sent.
        wrist_images: uint8 ``[N, H, W, 3]`` wrist camera frames as sent.

    Returns:
        uint8 frames ``[N, 2, 3, 224, 224]`` and the int64 ``[N, 2]``
        fingerprint SGLang's GR00T N1.5 ``pixel_fingerprint`` gives for their
        fp32 pixel values.
    """
    images = torch.stack(
        [torch.from_numpy(main_images), torch.from_numpy(wrist_images)], dim=1
    )
    batch, cameras = images.shape[:2]
    frames = eagle_frames(images.flatten(0, 1))
    frames = frames.reshape(batch, cameras, *frames.shape[1:])
    return frames, pixel_fingerprint(frames)


def pixel_fingerprint(frames: torch.Tensor) -> torch.Tensor:
    """Per sample ``[sum(bits), sum(bits * w)]`` of the frames' fp32 pixel values.

    ``bits`` is the int32 view of each pixel value and ``w_i = i % 4093 + 1``
    over the sample's flattened values; per-level counts give both sums
    exactly without materializing the pixels.
    """
    bits = eagle_pixel_table(torch.float32).view(torch.int32).to(torch.int64)
    flat = frames.reshape(frames.shape[0], -1)
    weights = _fingerprint_weights(flat.shape[1])
    out = torch.empty(flat.shape[0], 2, dtype=torch.int64)
    for row, levels in enumerate(flat):
        counts = torch.bincount(levels, minlength=256)
        # Per-level weight sums stay below 2**53, so float64 adds them exactly.
        weighted = torch.bincount(levels, weights=weights, minlength=256)
        out[row, 0] = (counts * bits).sum()
        out[row, 1] = (weighted.to(torch.int64) * bits).sum()
    return out


@functools.cache
def _fingerprint_weights(count: int) -> torch.Tensor:
    return (torch.arange(count) % _FINGERPRINT_PERIOD + 1).double()


def _check_pixel_fingerprint(
    returned: torch.Tensor | None, rebuilt: torch.Tensor
) -> None:
    if returned is None:
        raise RuntimeError(
            "The GR00T rollout response has no model_inputs.pixel_fingerprint; "
            "the SGLang server must support return_pixel_values=False"
        )
    mismatch = (returned.reshape(-1, 2) != rebuilt).any(dim=1)
    if mismatch.any():
        rows = mismatch.nonzero().flatten().tolist()
        raise RuntimeError(
            f"GR00T pixel fingerprint mismatch on {len(rows)} of {len(mismatch)} "
            f"samples (first {rows[:8]}): the Eagle frames RLinf rebuilt on this "
            "host's CPU differ from the pixels the SGLang server's model consumed. "
            "The image path truncates to uint8, so its result depends on how the "
            "torch CPU build rounds the antialiased resize (AVX512/AVX2 or "
            "non-vectorized), and the server's GPU preprocessing reproduces the "
            "rounding of the host it runs on. Run the rollout worker on the same "
            "kind of host and torch build as its server."
        )


def _value_head_shapes() -> dict[str, tuple[int, ...]]:
    """An SFT checkpoint lacks the critic initialized by the RLinf actor."""
    from rlinf.models.embodiment.gr00t.utils import build_n1d5_value_head

    with torch.device("meta"):
        head = build_n1d5_value_head(use_vlm_value=False)
    return {
        _VALUE_HEAD_PREFIX + name: tuple(param.shape)
        for name, param in head.named_parameters()
    }


def _local_checkpoint_dir(model_path: str) -> Path:
    path = Path(model_path)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            model_path,
            allow_patterns=["*.json", "*.safetensors"],
            local_files_only=True,
        )
    )


def _stack(data: list[dict], key: str) -> torch.Tensor:
    if any(key not in item for item in data):
        raise RuntimeError(f"GR00T rollout response is missing {key!r}")
    return torch.from_numpy(
        np.stack([np.asarray(item[key], dtype=np.float32) for item in data])
    )


def _uint8_images(images: Any) -> np.ndarray:
    array = torch.as_tensor(images).cpu().numpy()
    if array.dtype != np.uint8:
        raise ValueError(f"Expected uint8 env images, got {array.dtype}")
    return array
