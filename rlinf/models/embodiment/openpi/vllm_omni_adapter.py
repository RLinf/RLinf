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

"""OpenPI pi0.5 embodied serving adapter for external vLLM-Omni servers."""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, Literal, Optional

import numpy as np
import torch
from omegaconf import OmegaConf

from rlinf.config import validate_openpi_vllm_omni_cfg
from rlinf.models.embodiment.openpi import _resolve_action_horizon_and_chunk
from rlinf.models.embodiment.openpi.env_io import EnvIO
from rlinf.models.embodiment.openpi.modules.model import (
    IMAGE_KEYS,
    Observation,
    preprocess_observation,
)
from rlinf.models.embodiment.openpi.sampling import rl_sampler
from rlinf.models.embodiment.openpi.transforms.pipeline import (
    build_openpi_transforms,
    extract_openpi_model_overrides,
)
from rlinf.models.embodiment.sglang_adapter import (
    EmbodiedServingAdapter,
    EndpointSpec,
    RequestContext,
)
from rlinf.utils.obs_compression import infer_obs_batch_size


def _pack_tensor(arr: Any) -> dict[str, Any]:
    np_arr = (
        arr.detach().cpu().contiguous().numpy()
        if isinstance(arr, torch.Tensor)
        else np.ascontiguousarray(arr)
    )
    return {
        "__tensor__": True,
        "dtype": str(np_arr.dtype),
        "shape": list(np_arr.shape),
        "data": np_arr.tobytes(),
    }


def _pack_tensors_recursive(obj: Any) -> Any:
    if isinstance(obj, (torch.Tensor, np.ndarray)):
        return _pack_tensor(obj)
    if isinstance(obj, dict):
        return {k: _pack_tensors_recursive(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_pack_tensors_recursive(v) for v in obj]
    return obj


def _unpack_tensors(obj: Any) -> Any:
    if isinstance(obj, dict):
        if obj.get("__tensor__", obj.get(b"__tensor__")):
            data = obj.get("data", obj.get(b"data"))
            dtype = obj.get("dtype", obj.get(b"dtype"))
            shape = obj.get("shape", obj.get(b"shape"))
            if not isinstance(data, (bytes, bytearray, memoryview)):
                raise ValueError(
                    "Malformed '__tensor__' payload: expected bytes 'data', "
                    f"got {type(data).__name__}."
                )
            if (
                dtype is None
                or not isinstance(shape, (list, tuple))
                or any(
                    isinstance(d, bool) or not isinstance(d, int) or d < 0
                    for d in shape
                )
            ):
                raise ValueError(
                    f"Malformed '__tensor__' payload: dtype={dtype!r}, shape={shape!r}."
                )
            if isinstance(dtype, bytes):
                dtype = dtype.decode("utf-8", errors="replace")
            try:
                return (
                    np.frombuffer(data, dtype=np.dtype(dtype))
                    .reshape(tuple(int(d) for d in shape))
                    .copy()
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Malformed '__tensor__' payload (dtype={dtype!r}, shape={shape!r}): {exc}"
                ) from exc
        return {k: _unpack_tensors(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unpack_tensors(v) for v in obj]
    return obj


def _require_tensor(raw: Any, name: str, *, shape: tuple[int, ...]) -> torch.Tensor:
    if raw is None:
        raise ValueError(f"batch_step response is missing {name!r}.")
    try:
        tensor = torch.from_numpy(np.asarray(raw, dtype=np.float32))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name!r} tensor payload: {exc}") from exc
    if tuple(tensor.shape) != shape or not torch.isfinite(tensor).all():
        raise ValueError(
            f"Invalid {name!r} tensor: shape={tuple(tensor.shape)}, "
            f"expected shape={shape}, finite=True."
        )
    return tensor


@dataclass
class _OmniRequestState:
    processed: Observation
    request_id: str
    step_id: int
    expected_version: Optional[str]
    item_ids: list[str]
    batch_size: int
    denoise_inds: Optional[torch.Tensor]


class OpenPIVllmOmniAdapter(EnvIO, EmbodiedServingAdapter):
    """Adapt OpenPI pi0.5 observations, Flow-SDE schedules, and actions for vLLM-Omni."""

    eval_endpoint = EndpointSpec(
        path="/v1/realtime/batch_step",
        request_msgpack=True,
        response_msgpack=True,
    )
    train_endpoint = EndpointSpec(
        path="/v1/realtime/batch_step",
        request_msgpack=True,
        response_msgpack=True,
    )
    supports_training = True
    supports_router = False
    needs_final_forward_inputs = True

    def __init__(self, cfg: Any, rank: int) -> None:
        self.cfg = cfg
        self.rank = rank
        raw_task_type = str(OmegaConf.select(cfg, "runner.task_type", default="") or "")
        self._only_eval = bool(
            OmegaConf.select(cfg, "runner.only_eval", default=False)
            or raw_task_type == "embodied_eval"
        )
        actor_model = OmegaConf.select(cfg, "actor.model", default=None)
        self.model_cfg = (
            cfg.rollout.model
            if (self._only_eval or actor_model is None)
            else actor_model
        )
        omni_cfg = OmegaConf.select(cfg, "rollout.vllm_omni", default=None) or {}
        validate_openpi_vllm_omni_cfg(cfg, only_eval=self._only_eval)

        openpi_cfg = self.model_cfg.get("openpi", {})
        self.device = torch.device("cpu")
        self._config = SimpleNamespace(short_memory=False, pytorch_numerics=False)
        self.config_name = str(openpi_cfg.get("config_name", ""))
        self.action_horizon, _ = _resolve_action_horizon_and_chunk(
            self.model_cfg, openpi_cfg
        )
        self.model_action_dim = int(openpi_cfg.get("model_action_dim", 32))
        self.action_chunk = int(self.model_cfg.num_action_chunks)
        self.action_env_dim = int(self.model_cfg.action_dim)
        self.num_steps = int(self.model_cfg.num_steps)
        state_indices = openpi_cfg.get("state_indices")
        self.state_indices = list(state_indices) if state_indices else None

        self._transport_image_dtype = str(
            omni_cfg.get("image_transport_dtype", "float16")
        )
        raw_expected = omni_cfg.get("expected_policy_version", None)
        self._eval_policy_version: Optional[str] = (
            None if raw_expected is None else str(raw_expected)
        )
        self._value_after_vlm = bool(openpi_cfg.get("value_after_vlm", True))

        data_kwargs = OmegaConf.select(self.model_cfg, "openpi_data", default=None)
        if data_kwargs is not None:
            data_kwargs = OmegaConf.to_container(data_kwargs, resolve=True)
        self.setup_transforms(
            *build_openpi_transforms(
                self.model_cfg.model_path,
                self.config_name,
                data_kwargs=data_kwargs,
                model_overrides=extract_openpi_model_overrides(openpi_cfg),
            )
        )
        self._step_counter = 0
        self._rng = random.Random(
            int(OmegaConf.select(cfg, "rollout.model.seed", default=1140)) + rank
        )

    @classmethod
    def validate_training(cls, cfg: Any) -> None:
        validate_openpi_vllm_omni_cfg(cfg, only_eval=False)

    def _sample_rollout_plan(self, batch_size: int) -> tuple[np.ndarray, torch.Tensor]:
        openpi_cfg = self.model_cfg.get("openpi", {})
        last = (
            self.num_steps - 2
            if bool(openpi_cfg.get("ignore_last", False))
            else self.num_steps - 1
        )
        selected = self._rng.randint(0, last)
        denoise_inds = torch.full(
            (batch_size, self.num_steps), selected, dtype=torch.int64
        )
        noise_method = str(openpi_cfg.get("noise_method", "flow_sde"))
        noise_level = float(openpi_cfg.get("noise_level", 0.5))

        sigmas = torch.zeros((batch_size, self.num_steps), dtype=torch.float32)
        if noise_method == "flow_sde" and noise_level != 0.0:
            timesteps = rl_sampler.get_timesteps(self.num_steps, "cpu")
            denom = torch.where(timesteps == 1, timesteps[1], timesteps)
            schedule = noise_level * torch.sqrt(timesteps / (1.0 - denom))[:-1]
            sigmas[:, selected] = schedule[selected]
        return sigmas.contiguous().numpy(), denoise_inds

    def _build_preprocessed(
        self, env_obs: dict[str, Any]
    ) -> tuple[dict[str, Any], Observation]:
        obs = preprocess_observation(self.env_obs_to_observation(env_obs), train=False)
        image_keys = IMAGE_KEYS[:3]
        np_dtype = (
            np.float16 if self._transport_image_dtype == "float16" else np.float32
        )
        preprocessed: dict[str, Any] = {
            "images": [
                obs.images[k]
                .cpu()
                .permute(0, 3, 1, 2)
                .contiguous()
                .numpy()
                .astype(np_dtype, copy=False)
                for k in image_keys
            ],
            "image_masks": [
                obs.image_masks[k].cpu().bool().numpy() for k in image_keys
            ],
            "lang_tokens": obs.tokenized_prompt.cpu().long().numpy(),
            "lang_masks": obs.tokenized_prompt_mask.cpu().bool().numpy(),
        }
        return preprocessed, obs

    def prepare_request_context(
        self, env_obs: dict[str, Any], context: RequestContext
    ) -> RequestContext:
        """Allocate per-request tracking IDs and Flow-SDE plan on the event loop."""
        batch_size = infer_obs_batch_size(env_obs)
        self._step_counter += 1
        step_id = self._step_counter
        request_id = f"rlinf-r{self.rank}-s{step_id}-{uuid.uuid4().hex[:8]}"
        item_ids = [f"{request_id}:{i}" for i in range(batch_size)]

        sigmas: Optional[np.ndarray] = None
        denoise_inds: Optional[torch.Tensor] = None
        if context.mode == "train":
            if context.weight_version is None:
                raise RuntimeError(
                    "OpenPIVllmOmniAdapter training requires context.weight_version"
                )
            expected_version: Optional[str] = str(int(context.weight_version))
            sigmas, denoise_inds = self._sample_rollout_plan(batch_size)
        elif context.mode == "eval":
            expected_version = (
                str(int(context.weight_version))
                if context.weight_version is not None
                else self._eval_policy_version
            )
        else:
            raise ValueError(f"Unsupported serving mode: {context.mode!r}")

        return replace(
            context,
            extra={
                **context.extra,
                "prepared": (
                    step_id,
                    request_id,
                    item_ids,
                    expected_version,
                    sigmas,
                    denoise_inds,
                ),
            },
        )

    def encode_request(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "eval",
        context: Optional[RequestContext] = None,
    ) -> tuple[dict[str, Any], _OmniRequestState]:
        """Encode observations into a msgpack-ready ``/v1/realtime/batch_step`` payload."""
        if context is None or "prepared" not in context.extra:
            base = context if context is not None else RequestContext(mode=mode)
            if base.mode != mode:
                base = replace(base, mode=mode)
            context = self.prepare_request_context(env_obs, base)

        step_id, request_id, item_ids, expected_version, sigmas, denoise_inds = (
            context.extra["prepared"]
        )
        preprocessed, processed = self._build_preprocessed(env_obs)
        batch_size = int(preprocessed["lang_tokens"].shape[0])
        if mode == "train":
            if sigmas is None or denoise_inds is None:
                raise RuntimeError("Missing sampling plan for training request.")
            preprocessed["sigmas"] = sigmas

        payload: dict[str, Any] = {
            "mode": "policy_inference",
            "request_id": request_id,
            "step_id": step_id,
            "item_ids": item_ids,
            "num_inference_steps": self.num_steps,
            "return_trajectory_latents": mode == "train",
            "batched_response": True,
            "preprocessed_inputs": _pack_tensors_recursive(preprocessed),
        }
        if expected_version is not None:
            payload["expected_policy_version"] = expected_version
        return payload, _OmniRequestState(
            processed=processed,
            request_id=request_id,
            step_id=step_id,
            expected_version=expected_version,
            item_ids=item_ids,
            batch_size=batch_size,
            denoise_inds=denoise_inds,
        )

    def _validate_batch_step_response(
        self, resp: Any, *, state: _OmniRequestState, mode: Literal["train", "eval"]
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not isinstance(resp, dict):
            raise ValueError(
                f"Expected mapping from batch_step, got {type(resp).__name__}."
            )
        if resp.get("status", "ok") != "ok":
            raise ValueError(
                f"batch_step returned non-ok status: {resp.get('status')!r}."
            )
        if resp.get("request_id") != state.request_id:
            raise ValueError(
                f"batch_step request_id mismatch: expected {state.request_id!r}, got {resp.get('request_id')!r}."
            )
        if resp.get("committed_step_id") != state.step_id:
            raise ValueError(
                f"batch_step committed_step_id mismatch: expected {state.step_id!r}, got {resp.get('committed_step_id')!r}."
            )
        raw_actual = resp.get("actual_policy_version")
        if raw_actual is None or str(raw_actual).strip() == "":
            raise ValueError(
                f"batch_step response is missing a non-empty 'actual_policy_version': got {raw_actual!r}."
            )
        if (
            state.expected_version is not None
            and str(raw_actual) != state.expected_version
        ):
            raise ValueError(
                f"batch_step policy version mismatch: expected {state.expected_version!r}, got {raw_actual!r}."
            )
        resp_ids = resp.get("item_ids")
        if (
            not isinstance(resp_ids, (list, tuple))
            or [str(x) for x in resp_ids] != state.item_ids
        ):
            raise ValueError(
                f"batch_step item_ids mismatch: expected {state.item_ids!r}, got {resp_ids!r}."
            )

        model_actions = _require_tensor(
            resp.get("model_actions"),
            "model_actions",
            shape=(state.batch_size, self.action_horizon, self.model_action_dim),
        )
        if mode != "train":
            return model_actions, None, None
        chains = _require_tensor(
            resp.get("chains"),
            "chains",
            shape=(
                state.batch_size,
                self.num_steps + 1,
                self.action_horizon,
                self.model_action_dim,
            ),
        )
        trans_lp = _require_tensor(
            resp.get("transition_logprobs"),
            "transition_logprobs",
            shape=(
                state.batch_size,
                self.num_steps,
                self.action_horizon,
                self.model_action_dim,
            ),
        )
        return model_actions, chains, trans_lp

    def _build_forward_inputs(
        self,
        processed: Observation,
        *,
        chains: torch.Tensor,
        denoise_inds: torch.Tensor,
        actions: torch.Tensor,
        model_actions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_size = int(processed.tokenized_prompt.shape[0])
        state = processed.state.cpu().to(torch.float32)
        if state.shape[-1] > self.model_action_dim:
            raise ValueError(
                f"Normalized state dim {state.shape[-1]} exceeds model_action_dim={self.model_action_dim}."
            )
        if state.shape[-1] < self.model_action_dim:
            state = torch.nn.functional.pad(
                state, (0, self.model_action_dim - state.shape[-1])
            )
        forward_inputs: dict[str, torch.Tensor] = {
            "chains": chains.contiguous(),
            "denoise_inds": denoise_inds.contiguous(),
            "obs_state": state.contiguous(),
            "tokenized_prompt": processed.tokenized_prompt.cpu().contiguous(),
            "tokenized_prompt_mask": processed.tokenized_prompt_mask.cpu().contiguous(),
            "action": actions.reshape(batch_size, -1).contiguous(),
            "model_action": model_actions.reshape(batch_size, -1).contiguous(),
        }
        for key in IMAGE_KEYS:
            forward_inputs[f"obs_image__{key}"] = (
                processed.images[key].cpu().contiguous()
            )
            forward_inputs[f"obs_image_mask__{key}"] = (
                processed.image_masks[key].cpu().contiguous()
            )
        return forward_inputs

    def decode_response(
        self,
        response: Any,
        state: _OmniRequestState,
        mode: Literal["train", "eval"] = "eval",
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Validate ``batch_step`` msgpack response and apply OpenPI output transforms."""
        unpacked = _unpack_tensors(response)
        model_actions, chains, trans_lp = self._validate_batch_step_response(
            unpacked, state=state, mode=mode
        )
        try:
            decoded_actions = self.decode_actions(
                model_actions, state.processed.state.cpu()
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid 'actions' tensor after output transform: {exc}"
            ) from exc
        actions = _require_tensor(
            decoded_actions,
            "actions",
            shape=(state.batch_size, self.action_chunk, self.action_env_dim),
        )

        if mode == "eval":
            return actions, {
                "prev_logprobs": None,
                "prev_values": None,
                "forward_inputs": {
                    "action": actions.reshape(state.batch_size, -1),
                    "model_action": model_actions.reshape(state.batch_size, -1),
                },
                "expert_label_flag": False,
            }

        assert (
            state.denoise_inds is not None
            and chains is not None
            and trans_lp is not None
        )
        cropped = trans_lp[:, :, : self.action_chunk, : self.action_env_dim]
        prev_logprobs = (
            cropped[torch.arange(state.batch_size), state.denoise_inds[:, 0]]
            .to(torch.float32)
            .contiguous()
        )
        forward_inputs = self._build_forward_inputs(
            state.processed,
            chains=chains,
            denoise_inds=state.denoise_inds,
            actions=actions,
            model_actions=model_actions,
        )
        return actions, {
            "prev_logprobs": prev_logprobs,
            "prev_values": None,
            "forward_inputs": forward_inputs,
            "expert_label_flag": False,
        }

    def build_terminal_forward_inputs(
        self, next_obs: dict[str, Any]
    ) -> Optional[dict[str, torch.Tensor]]:
        """Build actor forward_inputs for terminal value recomputation on CPU."""
        if not self._value_after_vlm:
            return None
        _, processed = self._build_preprocessed(next_obs)
        batch_size = int(processed.tokenized_prompt.shape[0])
        return self._build_forward_inputs(
            processed,
            chains=torch.zeros(
                (
                    batch_size,
                    self.num_steps + 1,
                    self.action_horizon,
                    self.model_action_dim,
                ),
                dtype=torch.float32,
            ),
            denoise_inds=torch.zeros((batch_size, self.num_steps), dtype=torch.int64),
            actions=torch.zeros(
                (batch_size, self.action_chunk, self.action_env_dim),
                dtype=torch.float32,
            ),
            model_actions=torch.zeros(
                (batch_size, self.action_horizon, self.model_action_dim),
                dtype=torch.float32,
            ),
        )
