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

"""DuoRT-backed embodied rollout worker."""

from __future__ import annotations

import gc
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils._pytree import tree_map
from tqdm import tqdm

from rlinf.data.schema.embodied_types import (
    PolicyInput,
    PolicyOutput,
    PolicyPart,
    merge_batch_values,
    split_batch_value,
)
from rlinf.hybrid_engines.weight_syncer import WeightSyncer
from rlinf.hybrid_engines.weight_syncer.bucket_syncer import BucketWeightSyncer
from rlinf.models import resolve_model_path
from rlinf.models.embodiment.modules.value_head import ValueHead
from rlinf.models.embodiment.openpi import _resolve_action_horizon_and_chunk
from rlinf.models.embodiment.openpi.checkpoint import (
    _load_safetensors_state_dict,
    _normalize_state_dict,
    resolve_full_weights,
    resolve_model_safetensors,
)
from rlinf.models.embodiment.openpi.modules import gemma
from rlinf.models.embodiment.openpi.modules.model import (
    IMAGE_KEYS,
    Observation,
    preprocess_observation,
)
from rlinf.models.embodiment.openpi.transforms.apply import (
    apply_input_transform,
    apply_output_transform,
)
from rlinf.models.embodiment.openpi.transforms.env import repack_env_obs
from rlinf.models.embodiment.openpi.transforms.pipeline import (
    apply_openpi_model_overrides,
    build_openpi_transforms,
    extract_openpi_model_overrides,
)
from rlinf.scheduler import Channel, Cluster, ComponentPlacement, Worker
from rlinf.utils.ckpt_convertor.openpi._core import as_state_dict
from rlinf.utils.ckpt_convertor.openpi.openpi_to_openpi_pytorch import (
    new_to_old_state_dict,
)
from rlinf.utils.obs_compression import decompress_obs, infer_obs_batch_size
from rlinf.utils.placement import HybridComponentPlacement

if TYPE_CHECKING:
    from duort import Engine
    from duort.rl import RolloutEngine


@dataclass(frozen=True)
class _DuoRTSamplingPlan:
    sigmas: torch.Tensor
    denoise_inds: torch.Tensor
    joint_logprob: bool
    action_chunk: int
    action_dim: int


def _convert_policy_state_dict(
    policy_only: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Convert bare OpenPI (``img.*`` / ``llm.*``) keys to OpenPI PyTorch layout."""
    new_keys = {k: v for k, v in policy_only.items() if k.startswith(("img.", "llm."))}
    converted = {
        k: v for k, v in policy_only.items() if not k.startswith(("img.", "llm."))
    }
    if not new_keys:
        return converted
    mapped = new_to_old_state_dict(new_keys)
    expected = sum(
        3 if ".attn.in_proj_" in k else (2 if ".w_gating" in k else 1) for k in new_keys
    )
    if len(mapped) != expected:
        bad = [k for k, v in new_keys.items() if not new_to_old_state_dict({k: v})]
        raise RuntimeError(f"Unexpected OpenPI policy key(s): {bad[:4]}.")
    converted.update(mapped)
    return converted


def _split_openpi_state(
    state_dict: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Normalize wrapper prefixes and split policy vs ``value_head.*`` tensors."""
    vh_prefix = "value_head."
    policy_raw: dict[str, torch.Tensor] = {}
    vh_state: dict[str, torch.Tensor] = {}
    seen: set[str] = set()
    for raw_key, tensor in _normalize_state_dict(state_dict).items():
        key = raw_key[len("model.") :] if raw_key.startswith("model.") else raw_key
        if key in seen:
            raise ValueError(f"Duplicate normalized OpenPI key {key!r}.")
        seen.add(key)
        if key.startswith(vh_prefix):
            vh_state[key[len(vh_prefix) :]] = tensor
        else:
            policy_raw[key] = tensor
    return _convert_policy_state_dict(policy_raw), vh_state


def _load_openpi_checkpoint_dict(checkpoint_path: str) -> dict[str, torch.Tensor]:
    """Load an OpenPI ``.pt`` or ``.safetensors`` checkpoint without ``config.json``."""
    full_pt = resolve_full_weights(checkpoint_path)
    if full_pt is not None:
        return as_state_dict(
            torch.load(str(full_pt), map_location="cpu", weights_only=False)
        )
    st_path = resolve_model_safetensors(checkpoint_path)
    if st_path is not None:
        return _load_safetensors_state_dict(st_path)
    raise FileNotFoundError(
        f"Expected an OpenPI safetensors or .pt checkpoint at {checkpoint_path!r}."
    )


def _validate_value_head_weights(
    value_head: ValueHead, vh_tensors: dict[str, torch.Tensor]
) -> None:
    if not vh_tensors:
        raise RuntimeError("Missing value_head weights for add_value_head=True.")
    expected = value_head.state_dict()
    unexpected = sorted(set(vh_tensors) - set(expected))
    missing = sorted(set(expected) - set(vh_tensors))
    if unexpected or missing:
        raise RuntimeError(
            "ValueHead key mismatch: "
            f"missing={missing[:8]}, unexpected={unexpected[:8]}."
        )
    for name, ref in expected.items():
        got = tuple(vh_tensors[name].shape)
        if got != tuple(ref.shape):
            raise ValueError(
                f"ValueHead shape mismatch for {name!r}: "
                f"expected {tuple(ref.shape)}, got {got}."
            )


class _DuoRTWeightTarget(torch.nn.Module):
    """Receive bucket-synced actor weights for ``RolloutEngine`` and ``ValueHead``."""

    def __init__(
        self, rollout: RolloutEngine, value_head: ValueHead | None = None
    ) -> None:
        super().__init__()
        self.rollout = rollout
        self.value_head = value_head
        self._pending_vh: dict[str, torch.Tensor] = {}

    def begin_update(self) -> None:
        self._pending_vh.clear()
        self.rollout.begin_weight_update()

    def abort_update(self) -> None:
        self._pending_vh.clear()
        self.rollout.abort_weight_update()

    def finish_update(self) -> int:
        if self.value_head is not None:
            _validate_value_head_weights(self.value_head, self._pending_vh)
        loaded = self.rollout.finish_weight_update(strict=True)
        if self.value_head is not None:
            self.value_head.load_state_dict(self._pending_vh, strict=True)
            loaded += len(self._pending_vh)
            self._pending_vh.clear()
        return loaded

    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        del strict, assign
        policy_state, vh_tensors = _split_openpi_state(state_dict)
        if vh_tensors:
            if self.value_head is None:
                raise RuntimeError(
                    "Received value_head weights on a worker with add_value_head=False."
                )
            for name, tensor in vh_tensors.items():
                self._pending_vh[name] = tensor.detach().to(device="cpu", copy=True)
        if policy_state:
            self.rollout.update_weights(policy_state)
        return torch.nn.modules.module._IncompatibleKeys([], [])


class DuoRTRolloutWorker(Worker):
    """Embodied rollout worker serving OpenPI Pi0.5 via ``duort``.

    Evaluation uses ``duort.Engine.infer_batch``; training uses
    ``duort.rl.RolloutEngine`` for CUDA-Graph Flow-SDE rollouts, critic hidden
    pooling, and zero-recapture hot weight updates.
    """

    _engine: Engine | RolloutEngine | None = None
    _rollout: RolloutEngine | None = None
    _value_head: ValueHead | None = None
    _weight_target: _DuoRTWeightTarget | None = None
    _input_transform_fn: Any = None
    _output_transform_fn: Any = None
    _openpi_config_name: str = ""
    _state_indices: list[int] | None = None
    _engine_device: torch.device | None = None
    _num_images: int = 0
    _model_action_horizon: int = 0
    _model_action_dim: int = 0
    _num_steps: int = 0
    _max_batch_size: int = 0
    _default_max_slice_ms: float = 100.0

    def __init__(
        self, cfg: DictConfig, placement: ComponentPlacement | None = None
    ) -> None:
        Worker.__init__(self)
        self._duort_cfg = cfg.rollout.get("duort", {})
        self.cfg = cfg
        self.only_eval = bool(
            cfg.runner.get("only_eval", False)
            or cfg.runner.get("task_type") == "embodied_eval"
        )
        self.model_cfg = cfg.rollout.model if self.only_eval else cfg.actor.model
        self.actor_group_name = (
            cfg.actor.get("group_name", None)
            if cfg.get("actor", None) is not None
            else None
        )
        self.num_pipeline_stages = int(cfg.rollout.pipeline_stage_num)
        self.enable_offload = bool(cfg.rollout.get("enable_offload", False))
        self.placement = (
            placement
            if placement is not None
            else HybridComponentPlacement(cfg, Cluster())
        )

        self.actor_weight_src_rank = 0
        self._weight_sync_rollout_ranks = list(
            range(self.placement.get_world_size("rollout"))
        )
        self._weight_sync_is_sender = self._rank == 0

        train_env_cfg = cfg.env.get("train", None)
        eval_env_cfg = cfg.env.get("eval", None)
        self.enable_train = not self.only_eval and train_env_cfg is not None
        self.enable_eval = (
            cfg.runner.get("val_check_interval", -1) > 0 or self.only_eval
        )
        self.rollout_epoch = int(train_env_cfg.rollout_epoch) if train_env_cfg else 1
        self.eval_rollout_epoch = (
            int(eval_env_cfg.rollout_epoch) if self.enable_eval else 1
        )
        self.total_num_train_envs = (
            int(train_env_cfg.total_num_envs) if self.enable_train else 0
        )
        self.total_num_eval_envs = (
            int(eval_env_cfg.total_num_envs) if self.enable_eval else 0
        )
        self.train_batch_size = self.total_num_train_envs // self.num_pipeline_stages
        self.eval_batch_size = self.total_num_eval_envs // self.num_pipeline_stages
        self.per_node_train_batch_size = (
            self.train_batch_size // self._world_size if self.enable_train else 0
        )
        self.per_node_eval_batch_size = (
            self.eval_batch_size // self._world_size if self.enable_eval else 0
        )
        num_chunks = int(self.model_cfg.num_action_chunks)
        self.n_train_chunk_steps = (
            int(train_env_cfg.max_steps_per_rollout_epoch) // num_chunks
            if self.enable_train
            else 0
        )
        self.n_eval_chunk_steps = (
            int(eval_env_cfg.max_steps_per_rollout_epoch) // num_chunks
            if self.enable_eval
            else 0
        )
        self.collect_transitions = bool(cfg.rollout.get("collect_transitions", False))
        self.collect_prev_infos = bool(cfg.rollout.get("collect_prev_infos", True))
        self.version = 0
        self.policy_step = 0
        self.weight_syncer = None
        self._sync_weight_comm_options = None
        if not self.only_eval:
            weight_syncer_cfg = OmegaConf.select(cfg, "weight_syncer", default=None)
            if weight_syncer_cfg is None:
                raise ValueError("rollout.weight_syncer config must be provided.")
            self.weight_syncer = WeightSyncer.create(weight_syncer_cfg)
            self._sync_weight_comm_options = self.weight_syncer.comm_options

        if self.enable_offload:
            raise NotImplementedError(
                "DuoRTRolloutWorker does not support rollout.enable_offload yet."
            )
        if cfg.runner.get("enable_decoupled_mode", False):
            raise NotImplementedError(
                "DuoRTRolloutWorker does not support runner.enable_decoupled_mode yet."
            )
        if len(self.global_accelerator_ids) != 1:
            raise ValueError(
                "Expected one GPU per DuoRT rollout worker, got "
                f"{self.global_accelerator_ids}."
            )

    @property
    def collect_raw_transition_obs(self) -> bool:
        """Whether trajectory parts carry raw observations for the actor."""
        return self.collect_transitions

    @staticmethod
    def _build_value_head(model_cfg: Any, device: torch.device) -> ValueHead | None:
        if not bool(model_cfg.get("add_value_head", False)):
            return None
        openpi_cfg = model_cfg.get("openpi", {})
        if not bool(openpi_cfg.get("value_after_vlm", False)):
            raise NotImplementedError(
                "DuoRTRolloutWorker requires model.openpi.value_after_vlm=True."
            )
        vlm_width = gemma.get_config(
            str(openpi_cfg.get("paligemma_variant", "gemma_2b"))
        ).width
        custom_hidden = openpi_cfg.get("value_head_hidden_sizes", None)
        hidden = (
            tuple(int(h) for h in custom_hidden) if custom_hidden else (1024, 512, 256)
        )
        vh = ValueHead(
            input_dim=vlm_width,
            hidden_sizes=hidden,
            output_dim=1,
            activation="relu",
            bias_last=True,
        ).to(device=device, dtype=torch.float32)
        vh.eval()
        vh.requires_grad_(False)
        return vh

    def init_worker(self) -> None:
        """Initialize ``duort.Engine`` (eval) or ``duort.rl.RolloutEngine`` (train)."""
        from duort import Engine
        from duort.rl import RolloutEngine, build_deployment_from_state_dict

        from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
        from rlinf.models.embodiment.openpi.transforms.core import compose

        if self._engine is not None:
            raise RuntimeError("DuoRT engine is already initialized.")
        if not self.only_eval:
            overrides = OmegaConf.masked_copy(
                self.cfg.rollout.model, ["model_path", "precision"]
            )
            self.model_cfg = OmegaConf.merge(self.model_cfg, overrides)

        checkpoint_dir = resolve_model_path(str(self.model_cfg.model_path))
        openpi_cfg = self.model_cfg.get("openpi", {})
        action_horizon = int(
            _resolve_action_horizon_and_chunk(self.model_cfg, openpi_cfg)[0]
        )
        if action_horizon < 2:
            raise ValueError(
                f"Expected action_horizon >= 2 for DuoRT, got {action_horizon}."
            )
        max_action_dim = int(openpi_cfg.get("model_action_dim", 32))
        raw_steps = OmegaConf.select(openpi_cfg, "num_steps", default=None)
        num_steps = (
            int(raw_steps) if raw_steps is not None else int(self.model_cfg.num_steps)
        )
        num_images = int(openpi_cfg.get("num_images_in_input", 3))
        config_name = str(openpi_cfg.get("config_name", ""))

        data_kwargs = OmegaConf.select(self.model_cfg, "openpi_data", default=None)
        if data_kwargs is not None:
            data_kwargs = OmegaConf.to_container(data_kwargs, resolve=True)
        model_overrides = extract_openpi_model_overrides(openpi_cfg)
        upstream_cfg = get_openpi_config(
            config_name, model_path=checkpoint_dir, data_kwargs=data_kwargs
        )
        resolved_model = apply_openpi_model_overrides(
            upstream_cfg.model, model_overrides
        )
        if not resolved_model.pi05:
            raise ValueError(
                f"Expected a Pi0.5 OpenPI config (pi05=True), got {config_name!r}."
            )
        max_token_len = int(resolved_model.max_token_len)

        fast_precision = str(self._duort_cfg.get("fast_precision", "bf16"))
        if fast_precision not in ("bf16", "fp8"):
            raise ValueError(
                f"Expected fast_precision in ('bf16', 'fp8'), got {fast_precision!r}."
            )
        configured_max_batch = self._duort_cfg.get("max_batch_size", None)
        max_batch_size = int(
            configured_max_batch
            if configured_max_batch is not None
            else max(self.per_node_train_batch_size, self.per_node_eval_batch_size, 1)
        )
        slow_rate_hz = float(self._duort_cfg.get("slow_rate_hz", 5.0))
        fast_rate_hz = float(self._duort_cfg.get("fast_rate_hz", 20.0))
        deadline_ms = float(self._duort_cfg.get("deadline_ms", 35.0))
        dev_index = (
            int(self.torch_platform.current_device())
            if self.torch_device_type == "cuda"
            else 0
        )
        self._engine_device = torch.device(f"{self.torch_device_type}:{dev_index}")
        min_horizon_ms = (1000.0 / fast_rate_hz) + deadline_ms + 10.0
        step_dt_ms = max(2.0, min_horizon_ms / max(int(action_horizon) - 1, 1))

        input_transforms, output_transforms = build_openpi_transforms(
            checkpoint_dir,
            config_name,
            data_kwargs=data_kwargs,
            model_overrides=model_overrides,
        )
        self._input_transform_fn = compose(input_transforms)
        self._output_transform_fn = compose(output_transforms)
        self._openpi_config_name = config_name
        state_indices = openpi_cfg.get("state_indices")
        self._state_indices = list(state_indices) if state_indices else None
        self._value_head = (
            None
            if self.only_eval
            else self._build_value_head(self.model_cfg, self._engine_device)
        )

        raw_ckpt = self.cfg.runner.get("ckpt_path")
        ckpt_source = resolve_model_path(str(raw_ckpt)) if raw_ckpt else checkpoint_dir
        policy_state, vh_state = _split_openpi_state(
            _load_openpi_checkpoint_dict(ckpt_source)
        )
        if self._value_head is not None and vh_state:
            _validate_value_head_weights(self._value_head, vh_state)
            self._value_head.load_state_dict(vh_state, strict=True)

        model_kwargs = {
            "chunk_size": int(action_horizon),
            "action_dim": max_action_dim,
            "max_action_dim": max_action_dim,
            "num_inference_steps": num_steps,
            "prompt_len": max_token_len,
            "num_cameras": num_images,
        }
        configured_slice = self._duort_cfg.get("max_slice_ms", None)
        max_slice_ms = (
            float(configured_slice)
            if configured_slice is not None
            else self._default_max_slice_ms
        )
        engine_kwargs = {
            "num_streams": max_batch_size,
            "slow_devices": dev_index,
            "fast_devices": dev_index,
            "slow_rate_hz": slow_rate_hz,
            "fast_rate_hz": fast_rate_hz,
            "deadline_ms": deadline_ms,
            "max_slice_ms": max_slice_ms,
            "slow_batch_size": min(
                max_batch_size, int(self._duort_cfg.get("slow_batch_size", 8))
            ),
            "step_dt_ms": step_dt_ms,
            "compile_fast": bool(self._duort_cfg.get("compile_fast", True)),
            "auto_start": False,
            "rtc_inpaint": False,
        }
        self.log_info(
            f"Launching DuoRT engine: checkpoint={ckpt_source}, "
            f"num_streams={max_batch_size}, fast_precision={fast_precision}, "
            f"num_cameras={num_images}, chunk_size={action_horizon}, "
            f"num_steps={num_steps}, device={self._engine_device}."
        )
        if self.only_eval:
            dep = build_deployment_from_state_dict(
                "pi05",
                {},
                policy_state,
                slow_devices=dev_index,
                fast_devices=dev_index,
                fast_precision=fast_precision,
                **model_kwargs,
            )
            self._engine = Engine(deployment=dep, **engine_kwargs)
        else:
            self._rollout = RolloutEngine.from_state_dict(
                "pi05",
                {},
                policy_state,
                fast_precision=fast_precision,
                record_pooled_hidden=(self._value_head is not None),
                **engine_kwargs,
                **model_kwargs,
            )
            self._engine = self._rollout
            self._weight_target = _DuoRTWeightTarget(self._rollout, self._value_head)

        del policy_state, vh_state
        gc.collect()
        self._num_images = num_images
        self._model_action_horizon = int(action_horizon)
        self._model_action_dim = max_action_dim
        self._num_steps = num_steps
        self._max_batch_size = max_batch_size

    def _select_configured_state(self, states: Any) -> Any:
        indices = self._state_indices
        if not indices or states.shape[-1] == len(indices):
            return states
        if states.shape[-1] <= max(indices):
            raise ValueError(
                f"Cannot select state_indices={indices} from "
                f"state dim {states.shape[-1]}."
            )
        if torch.is_tensor(states):
            return states.index_select(
                -1, torch.as_tensor(indices, device=states.device)
            )
        return np.asarray(states)[..., indices]

    def _prepare_batch(
        self, env_obs: dict[str, Any]
    ) -> tuple[torch.Tensor, list[torch.Tensor], Observation]:
        assert self._engine_device is not None and self._input_transform_fn is not None
        dev = self._engine_device
        repacked = repack_env_obs(
            self._openpi_config_name,
            env_obs,
            select_state=self._select_configured_state,
        )
        transformed = apply_input_transform(self._input_transform_fn, repacked)
        image_keys = IMAGE_KEYS[: self._num_images]
        for key in image_keys:
            if not bool(transformed["image_mask"][key].all()):
                raise ValueError(
                    f"DuoRT cannot omit masked image tokens for input {key!r}."
                )
        active_set = set(image_keys)
        for key, mask_val in transformed["image_mask"].items():
            if key not in active_set and bool(mask_val.any()):
                raise ValueError(
                    f"OpenPI transform produced active camera {key!r} beyond "
                    f"num_images_in_input={self._num_images}."
                )
        token_mask = transformed.get("tokenized_prompt_mask")
        token_ids_cpu = transformed.get("tokenized_prompt")
        if token_mask is None or token_ids_cpu is None:
            raise RuntimeError("OpenPI preprocessing did not produce prompt tokens.")
        lang_lens = token_mask.sum(dim=-1, dtype=torch.int64)
        if not torch.equal(
            token_mask, torch.arange(token_mask.shape[-1])[None, :] < lang_lens[:, None]
        ):
            raise ValueError("DuoRT requires right-padded OpenPI prompt tokens.")

        prompts = [
            token_ids_cpu[i, : int(lang_lens[i].item())]
            for i in range(int(token_ids_cpu.shape[0]))
        ]
        obs = Observation.from_dict(
            tree_map(lambda x: x.to(dev) if torch.is_tensor(x) else x, transformed)
        )
        obs.state = obs.state.to(dtype=torch.float32)
        processed = preprocess_observation(obs, train=False)
        slow_obs = (
            torch.stack(
                [processed.images[key].permute(0, 3, 1, 2) for key in image_keys],
                dim=1,
            )
            .to(device=dev, dtype=torch.float32)
            .add_(1.0)
            .mul_(0.5)
            .clamp_(0.0, 1.0)
            .contiguous()
        )
        return slow_obs, prompts, processed

    def _build_sampling_plan(self, batch_size: int) -> _DuoRTSamplingPlan:
        assert self._engine_device is not None
        dev = self._engine_device
        openpi_cfg = self.model_cfg.get("openpi", {})
        noise_method = str(openpi_cfg.get("noise_method", "flow_ode"))
        noise_level = float(openpi_cfg.get("noise_level", 0.0))
        joint_logprob = bool(openpi_cfg.get("joint_logprob", False))
        ignore_last = bool(openpi_cfg.get("ignore_last", False))
        action_chunk = int(self.model_cfg.num_action_chunks)
        action_dim = int(self.model_cfg.action_dim)
        if not (1 <= action_chunk <= self._model_action_horizon):
            raise ValueError(
                f"Expected num_action_chunks in [1, {self._model_action_horizon}], "
                f"got {action_chunk}."
            )
        if not (1 <= action_dim <= self._model_action_dim):
            raise ValueError(
                f"Expected action_dim in [1, {self._model_action_dim}], "
                f"got {action_dim}."
            )

        num_steps = self._num_steps
        if num_steps < 1:
            raise ValueError(f"Expected model.num_steps >= 1, got {num_steps}.")
        if joint_logprob:
            denoise_inds = (
                torch.arange(num_steps, device=dev, dtype=torch.long)[None, :]
                .expand(batch_size, -1)
                .contiguous()
            )
        else:
            if ignore_last and num_steps < 2:
                raise ValueError(
                    f"openpi.ignore_last=True requires num_steps >= 2, got {num_steps}."
                )
            chosen = random.randint(0, num_steps - 2 if ignore_last else num_steps - 1)
            denoise_inds = torch.full(
                (batch_size, num_steps), chosen, device=dev, dtype=torch.long
            )

        if noise_method not in ("flow_ode", "flow_sde"):
            raise NotImplementedError(
                "Expected noise_method in ('flow_ode', 'flow_sde'), "
                f"got {noise_method!r}."
            )
        sigmas = torch.zeros((batch_size, num_steps), dtype=torch.float32, device=dev)
        if noise_method == "flow_sde" and noise_level > 0.0:
            k = torch.arange(num_steps, dtype=torch.float32, device=dev)
            schedule = noise_level * torch.sqrt(
                (float(num_steps) - k) / k.clamp(min=1.0)
            )
            step_mask = (
                torch.ones((batch_size, num_steps), dtype=torch.bool, device=dev)
                if joint_logprob
                else torch.arange(num_steps, device=dev)[None, :] == denoise_inds[:, :1]
            )
            sigmas = torch.where(step_mask, schedule[None, :], sigmas).contiguous()

        return _DuoRTSamplingPlan(
            sigmas=sigmas,
            denoise_inds=denoise_inds,
            joint_logprob=joint_logprob,
            action_chunk=action_chunk,
            action_dim=action_dim,
        )

    def _reduce_rollout_outputs(
        self,
        plan: _DuoRTSamplingPlan,
        chains: torch.Tensor,
        transition_logprobs: torch.Tensor,
        pooled_vlm: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        cropped = transition_logprobs[:, :, : plan.action_chunk, : plan.action_dim]
        if plan.joint_logprob:
            init_lp = torch.distributions.Normal(0.0, 1.0).log_prob(
                chains[:, 0, : plan.action_chunk, : plan.action_dim].float()
            )
            prev_logprobs = (
                torch.cat([init_lp.unsqueeze(1), cropped.float()], dim=1)
                .mean(dim=1)
                .contiguous()
            )
        else:
            batch_idx = torch.arange(chains.shape[0], device=cropped.device)
            selected = plan.denoise_inds[:, 0].to(device=cropped.device)
            prev_logprobs = cropped[batch_idx, selected].float().contiguous()

        if self._value_head is None or pooled_vlm is None:
            return prev_logprobs, None
        with torch.no_grad():
            prev_values = self._value_head(pooled_vlm.float()).float().contiguous()
        return prev_logprobs, prev_values

    def _build_openpi_forward_inputs(
        self,
        processed: Observation,
        chains: torch.Tensor,
        latent_actions: torch.Tensor,
        denoise_inds: torch.Tensor,
        actions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        assert self._engine_device is not None
        if (
            processed.state is None
            or processed.tokenized_prompt is None
            or processed.tokenized_prompt_mask is None
        ):
            raise RuntimeError(
                "OpenPI preprocessing did not produce state and prompt tokens."
            )
        dev = self._engine_device
        batch_size = int(processed.state.shape[0])
        state = processed.state.to(device=dev, dtype=torch.float32)
        if state.shape[-1] > self._model_action_dim:
            raise ValueError(
                f"Normalized state dim {state.shape[-1]} exceeds "
                f"model_action_dim={self._model_action_dim}."
            )
        state = torch.nn.functional.pad(
            state, (0, self._model_action_dim - state.shape[-1])
        )
        forward_inputs: dict[str, torch.Tensor] = {
            "chains": chains.to(device=dev),
            "denoise_inds": denoise_inds.to(device=dev),
            "obs_state": state,
            "tokenized_prompt": processed.tokenized_prompt.to(device=dev),
            "tokenized_prompt_mask": processed.tokenized_prompt_mask.to(device=dev),
            "action": actions.to(device=dev).reshape(batch_size, -1),
            "model_action": latent_actions.to(device=dev).reshape(batch_size, -1),
        }
        for key in IMAGE_KEYS:
            forward_inputs[f"obs_image__{key}"] = processed.images[key].to(device=dev)
            forward_inputs[f"obs_image_mask__{key}"] = processed.image_masks[key].to(
                device=dev
            )
        return {k: v.contiguous() for k, v in forward_inputs.items()}

    @Worker.timer("predict")
    def predict(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "eval",
        *,
        wait_slow: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Predict action chunks (and PPO replay tensors in ``mode='train'``)."""
        if mode not in ("train", "eval"):
            raise ValueError(f"Expected mode in ('train', 'eval'), got {mode!r}.")
        if mode == "train" and self.only_eval:
            raise RuntimeError("An evaluation-only DuoRT worker cannot run train mode.")
        if self._engine is None or self._input_transform_fn is None:
            raise RuntimeError("init_worker() must be called before DuoRT inference.")
        self._engine.resume()

        slow_obs, prompts, processed = self._prepare_batch(env_obs)
        batch_size = int(slow_obs.shape[0])
        cap = self._max_batch_size
        if cap <= 0:
            raise RuntimeError("DuoRT max_batch_size is not initialized.")
        if not wait_slow and batch_size > cap:
            raise ValueError(
                f"Async RTC requires max_batch_size >= batch_size ({batch_size}), "
                f"got {cap}."
            )

        plan: _DuoRTSamplingPlan | None = None
        chains: torch.Tensor | None = None
        transition_lps: torch.Tensor | None = None
        pooled_vlm: torch.Tensor | None = None
        if mode == "train":
            assert self._rollout is not None
            plan = self._build_sampling_plan(batch_size)
            traces = []
            pooled_chunks = []
            for off in range(0, batch_size, cap):
                end = min(off + cap, batch_size)
                sids = list(range(end - off))
                traces.append(
                    self._rollout.rollout_batch(
                        slow_obs[off:end],
                        sigmas=plan.sigmas[off:end],
                        prompts=prompts[off:end],
                        stream_ids=sids,
                        wait_slow=True,
                        cpu=False,
                    )
                )
                if self._value_head is not None:
                    pooled_chunks.append(
                        self._rollout.read_pooled_hidden(sids, cpu=False).clone()
                    )
            model_actions = torch.cat([t.latent_actions for t in traces], dim=0)
            chains = torch.cat([t.chains for t in traces], dim=0)
            transition_lps = torch.cat([t.transition_logprobs for t in traces], dim=0)
            if pooled_chunks:
                pooled_vlm = torch.cat(pooled_chunks, dim=0)
        else:
            eval_chunks = [
                self._engine.infer_batch(
                    slow_obs[off : min(off + cap, batch_size)],
                    prompts=prompts[off : min(off + cap, batch_size)],
                    stream_ids=list(range(min(cap, batch_size - off))),
                    wait_slow=wait_slow,
                    cpu=False,
                )
                for off in range(0, batch_size, cap)
            ]
            model_actions = torch.cat(eval_chunks, dim=0)

        assert self._output_transform_fn is not None
        actions = apply_output_transform(
            self._output_transform_fn,
            {"actions": model_actions, "state": processed.state},
        )["actions"]
        requested_chunks = int(self.model_cfg.num_action_chunks)
        if actions.shape[1] < requested_chunks:
            raise ValueError(
                f"DuoRT returned {actions.shape[1]} action chunks, "
                f"expected >= {requested_chunks}."
            )
        actions = actions[:, :requested_chunks].to(dtype=torch.float32).contiguous()

        if chains is None or transition_lps is None:
            result = {
                "prev_logprobs": None,
                "prev_values": None,
                "model_actions": model_actions,
                "forward_inputs": {
                    "action": actions.reshape(batch_size, -1),
                    "model_action": model_actions.reshape(batch_size, -1),
                },
                "expert_label_flag": False,
            }
        else:
            assert plan is not None
            prev_logprobs, prev_values = self._reduce_rollout_outputs(
                plan, chains, transition_lps, pooled_vlm
            )
            result = {
                "prev_logprobs": prev_logprobs,
                "prev_values": prev_values,
                "model_actions": model_actions,
                "forward_inputs": self._build_openpi_forward_inputs(
                    processed, chains, model_actions, plan.denoise_inds, actions
                ),
                "expert_label_flag": False,
            }
        return actions, result

    @staticmethod
    def _merge_policy_inputs(policy_inputs: list[PolicyInput]) -> PolicyInput:
        for item in policy_inputs:
            item.obs = decompress_obs(item.obs)
            for env_part in item.env_parts:
                if env_part is not None and env_part.next_obs is not None:
                    env_part.next_obs = decompress_obs(env_part.next_obs)
        return PolicyInput.merge(policy_inputs)

    async def _receive_policy_input(
        self, channel: Channel, stage_id: int
    ) -> PolicyInput:
        return await self.recv_from(
            group_name=self.cfg.env.group_name,
            channel=channel,
            tag="train_policy",
            route_key=stage_id,
            async_op=True,
            batch_size=self.train_batch_size,
            merge_fn=self._merge_policy_inputs,
            infer_batch_size_fn=lambda item: infer_obs_batch_size(item.obs),
        ).async_wait()

    def _publish_env_parts(
        self, policy_input: PolicyInput, actor_channel: Channel
    ) -> None:
        if not policy_input.env_parts:
            return
        if len(policy_input.env_parts) != len(policy_input.request_sizes):
            raise ValueError("Environment parts and request sizes must align.")
        needs_policy_obs = any(
            part is not None
            and (
                self.collect_raw_transition_obs
                or (part.requires_inference and part.next_obs is None)
            )
            for part in policy_input.env_parts
        )
        policy_observations = (
            split_batch_value(policy_input.obs, policy_input.request_sizes)
            if needs_policy_obs
            else [None] * len(policy_input.env_parts)
        )
        for env_part, policy_obs in zip(policy_input.env_parts, policy_observations):
            if env_part is None:
                continue
            next_obs = (
                env_part.next_obs if env_part.next_obs is not None else policy_obs
            )
            final_prev_values = None
            if env_part.requires_inference:
                if next_obs is None:
                    raise ValueError(
                        "Terminal inference requires a post-action observation."
                    )
                _, res = self.predict(next_obs, mode="train")
                if res.get("prev_values") is not None:
                    final_prev_values = res["prev_values"].cpu().contiguous()
            actor_channel.put(
                env_part.complete(
                    next_obs=(next_obs if self.collect_raw_transition_obs else None),
                    next_rlt_obs=None,
                    final_prev_values=final_prev_values,
                ),
                async_op=True,
            )

    @Worker.timer("generate_one_epoch")
    async def generate_one_epoch(
        self,
        input_channel: Channel,
        output_channel: Channel,
        actor_channel: Channel,
    ) -> None:
        """Serve one training rollout epoch."""
        for _ in range(self.n_train_chunk_steps):
            for stage_id in range(self.num_pipeline_stages):
                policy_input = await self._receive_policy_input(input_channel, stage_id)
                if policy_input.is_last:
                    raise ValueError("Received a final input in the policy stream.")
                transition_obs = (
                    policy_input.obs if self.collect_raw_transition_obs else {}
                )
                if policy_input.requires_inference:
                    actions, result = self.predict(policy_input.obs, mode="train")
                    self.send_to(
                        group_name=self.cfg.env.group_name,
                        channel=output_channel,
                        data=actions.detach().cpu().contiguous(),
                        tag="policy",
                        route_key=stage_id,
                        async_op=True,
                        batch_size=self.train_batch_size,
                        split_fn=split_batch_value,
                    )
                    keep_prev = self.collect_prev_infos
                    output = PolicyOutput(
                        prev_logprobs=result["prev_logprobs"] if keep_prev else None,
                        prev_values=result["prev_values"] if keep_prev else None,
                        intervene_flags=None,
                        forward_inputs=result["forward_inputs"],
                        versions=torch.full_like(
                            result["prev_logprobs"],
                            float(self.policy_step),
                            dtype=torch.float32,
                        )
                        if keep_prev
                        else None,
                    )
                    trajectory_part = PolicyPart(
                        sources=policy_input.sources, obs=transition_obs, output=output
                    )
                else:
                    trajectory_part = PolicyPart(
                        sources=policy_input.sources,
                        obs=transition_obs,
                        external_actions=policy_input.external_actions,
                    )
                actor_channel.put(trajectory_part, async_op=True)
                self._publish_env_parts(policy_input, actor_channel)

        for stage_id in range(self.num_pipeline_stages):
            policy_input = await self._receive_policy_input(input_channel, stage_id)
            if not policy_input.is_last:
                raise ValueError("Expected a final policy input at epoch end.")
            self._publish_env_parts(policy_input, actor_channel)

    @Worker.timer("rollout/generate")
    async def generate(
        self,
        input_channel: Channel,
        output_channel: Channel,
        actor_channel: Channel,
    ) -> None:
        """Serve ``env.train.rollout_epoch`` training rollout epochs."""
        if self._engine is None:
            raise RuntimeError("init_worker() must be called before DuoRT rollout.")
        self._engine.resume()
        try:
            for _ in tqdm(
                range(self.rollout_epoch),
                desc="Generating Rollout Epochs",
                disable=(self._rank != 0),
            ):
                await self.generate_one_epoch(
                    input_channel, output_channel, actor_channel
                )
        finally:
            self._engine.pause()

    @staticmethod
    def _merge_obs_batches(obs_batches: list[dict[str, Any]]) -> dict[str, Any]:
        if not obs_batches:
            return {}
        batches = [decompress_obs(b) for b in obs_batches]
        return {
            "obs": merge_batch_values([b["obs"] if "obs" in b else b for b in batches]),
            "eval_epoch_done": any(bool(b.get("eval_epoch_done")) for b in batches),
        }

    @Worker.timer("evaluate")
    async def evaluate(self, input_channel: Channel, output_channel: Channel) -> None:
        """Serve evaluation epochs with action-only inference."""
        if self._engine is None:
            raise RuntimeError("init_worker() must be called before DuoRT rollout.")
        self._engine.resume()
        try:
            for _ in tqdm(
                range(self.eval_rollout_epoch),
                desc="Evaluating Rollout Epochs",
                disable=(self._rank != 0),
            ):
                eval_epoch_done = False
                for _ in range(self.n_eval_chunk_steps):
                    for stage_id in range(self.num_pipeline_stages):
                        env_output = await self.recv_from(
                            group_name=self.cfg.env.group_name,
                            channel=input_channel,
                            tag="eval_rollout_results",
                            route_key=stage_id,
                            async_op=True,
                            batch_size=self.eval_batch_size,
                            merge_fn=self._merge_obs_batches,
                            infer_batch_size_fn=infer_obs_batch_size,
                        ).async_wait()
                        if env_output.get("eval_epoch_done"):
                            eval_epoch_done = True
                            break
                        actions, _ = self.predict(env_output["obs"], mode="eval")
                        self.send_to(
                            group_name=self.cfg.env.group_name,
                            channel=output_channel,
                            data=actions.detach().cpu().contiguous(),
                            tag="eval_rollout_results",
                            route_key=stage_id,
                            async_op=True,
                            batch_size=self.eval_batch_size,
                            split_fn=split_batch_value,
                        )
                    if eval_epoch_done:
                        break
        finally:
            self._engine.pause()

    @Worker.timer("sync_model_from_actor")
    async def sync_model_from_actor(self) -> int:
        """Receive actor weight buckets and apply them atomically in-place."""
        if self._rollout is None or self._weight_target is None:
            raise RuntimeError("init_worker() must be called before weight sync.")
        if self.weight_syncer is None:
            raise RuntimeError("DuoRT weight sync requires weight_syncer config.")
        if not isinstance(self.weight_syncer, BucketWeightSyncer):
            raise NotImplementedError(
                "Expected a BucketWeightSyncer for DuoRT, "
                f"got {type(self.weight_syncer).__name__}."
            )

        async def recv_func() -> Any:
            return await self.broadcast(
                None,
                groups=[
                    (self.actor_group_name, self.actor_weight_src_rank),
                    (self._group_name, self._weight_sync_rollout_ranks),
                ],
                src=(self.actor_group_name, self.actor_weight_src_rank),
                async_op=True,
                options=self._sync_weight_comm_options,
            ).async_wait()

        async def send_func(data: Any) -> None:
            if not self._weight_sync_is_sender:
                return
            for actor_rank in range(self.placement.get_world_size("actor")):
                await self.send(
                    data,
                    dst_group_name=self.actor_group_name,
                    dst_rank=actor_rank,
                    async_op=True,
                    options=self._sync_weight_comm_options,
                ).async_wait()

        if not self.weight_syncer.receiver_initialized():
            await self.weight_syncer.init_receiver(
                state_dict=None, recv=recv_func, send=send_func
            )

        self._weight_target.begin_update()
        try:
            applied_version = await self.weight_syncer.apply(
                self._weight_target, recv_func
            )
            loaded_count = self._weight_target.finish_update()
        except Exception:
            self._weight_target.abort_update()
            raise
        self.version = applied_version
        self.policy_step = self.weight_syncer.last_policy_step
        self.log_info(
            "DuoRT hot weight update applied: "
            f"version={self.version}, loaded={loaded_count}."
        )
        gc.collect()
        if self.torch_platform is not None:
            self.torch_platform.empty_cache()
        return int(self.version)

    def set_global_step(self, global_step: int) -> None:
        """Accept global step notification (no-op for DuoRT)."""
        del global_step
