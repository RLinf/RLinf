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

"""Environment-owned, transactional memory for native TTT inference."""

from collections.abc import Callable, Hashable, Sequence
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn

from rlinf.models.embodiment.base_policy import BasePolicy
from rlinf.models.embodiment.gr00t.simulation_io import (
    ACTION_CONVERSION_N1D7,
    OBS_CONVERSION,
)

from .ttt import FastState, FastWeightTTT, TTTMemory


def _snapshot(memory: TTTMemory) -> TTTMemory:
    return TTTMemory(
        tuple(
            FastState(*(x.detach().clone() for x in layer)) for layer in memory.layers
        ),
        memory.position.detach().clone(),
    )


def _identities(env_ids: Sequence[Hashable] | Tensor) -> tuple[Hashable, ...]:
    if isinstance(env_ids, Tensor):
        if env_ids.ndim != 1:
            raise ValueError("Expected one-dimensional environment IDs")
        env_ids = env_ids.tolist()
    if isinstance(env_ids, (str, bytes)):
        raise TypeError("Expected a sequence of environment IDs, not a string")
    ids = tuple(env_ids)
    if any(not isinstance(value, Hashable) for value in ids):
        raise TypeError("Environment IDs must be hashable")
    if len(set(ids)) != len(ids):
        raise ValueError("Environment IDs must be unique within a batch")
    return ids


def _validate_result(
    result: dict[str, Any], size: int, expected: Tensor, previous: TTTMemory | None
) -> TTTMemory:
    if not isinstance(result, dict):
        raise TypeError("Native prediction must return an actions/memory dictionary")
    actions = result.get("actions")
    if not isinstance(actions, Tensor) or actions.ndim < 2 or actions.shape[0] != size:
        raise ValueError("Predicted actions must have one row per environment")
    if not actions.is_floating_point() or not torch.isfinite(actions).all():
        raise ValueError("Predicted actions must be finite floating-point values")
    memory = result.get("memory")
    if not isinstance(memory, TTTMemory) or not memory.layers:
        raise TypeError("TTTRolloutState requires a nonempty TTTMemory candidate")
    position = memory.position
    if (
        not isinstance(position, Tensor)
        or position.shape != (size,)
        or position.dtype != torch.long
    ):
        raise ValueError(
            "TTTMemory position must be an int64 vector, one per environment"
        )
    if not torch.equal(position, expected.to(position.device)):
        raise ValueError("TTTMemory position must advance exactly once per prediction")
    if previous is not None and len(memory.layers) != len(previous.layers):
        raise ValueError("TTTMemory layer count changed during rollout")
    for index, layer in enumerate(memory.layers):
        if not isinstance(layer, FastState):
            raise TypeError("Each memory layer must be a FastState")
        for part, value in enumerate(layer):
            if (
                not isinstance(value, Tensor)
                or value.ndim != 4
                or value.shape[0] != size
                or value.numel() == 0
            ):
                raise ValueError("Fast memory must contain nonempty [B,H,D,D] tensors")
            if value.dtype != torch.float32:
                raise TypeError("Fast memory must retain FP32 precision")
            if not torch.isfinite(value).all():
                raise ValueError("Fast memory must contain only finite values")
            if value.device != position.device:
                raise ValueError("Fast memory and position must share a device")
            if (
                previous is not None
                and value.shape != previous.layers[index][part].shape
            ):
                raise ValueError("Fast memory tensor shape changed during rollout")
    return memory


class TTTRolloutState:
    """Carry detached native memory by stable environment ID.

    Calls accept the same active ID set in any row order. Call ``reset()`` before
    changing that set. Selective resets are deferred to the model, where learned
    initial weights are available inside the fast module. A failed prediction
    preserves the previous memory, ID order, and pending selective resets.

    Args:
        model: Policy exposing ``predict_with_memory`` and returning TTTMemory.
        mode: ``carry`` preserves history; ``reset`` starts every chunk fresh
            while retaining adaptation within that chunk.
    """

    def __init__(self, model: nn.Module, mode: str = "carry") -> None:
        if mode not in {"carry", "reset"}:
            raise ValueError("Native rollout mode must be 'carry' or 'reset'")
        self.model = model
        self._mode = mode
        self._memory: TTTMemory | None = None
        self._env_ids: tuple[Hashable, ...] | None = None
        self._pending_resets: set[Hashable] = set()

    def reset(self, env_ids: Sequence[Hashable] | Tensor | None = None) -> None:
        """Clear all history and IDs, or schedule named environments to restart.

        Args:
            env_ids: Active IDs to reset before their next successful prediction.
                ``None`` releases all history and permits a new active ID set.
        """
        if env_ids is None:
            self._memory = None
            self._env_ids = None
            self._pending_resets.clear()
            return
        ids = _identities(env_ids)
        active = set(self._env_ids or ())
        if any(env_id not in active for env_id in ids):
            raise ValueError("Cannot reset an environment outside the active ID set")
        self._pending_resets.update(ids)

    def predict(
        self,
        data: Any,
        env_ids: Sequence[Hashable] | Tensor,
        reset_mask: Tensor | None = None,
        policy_noise: Tensor | None = None,
        *,
        decode: Callable[[Tensor], Tensor] | None = None,
    ) -> dict[str, Any]:
        """Predict one chunk and atomically commit one validated memory candidate.

        Args:
            data: Native policy inputs, with rows matching ``env_ids``.
            env_ids: Unique stable IDs for this batch, including after reordering.
            reset_mask: Optional boolean vector in the current row order.
            policy_noise: Optional fixed model-space noise passed to the policy.
            decode: Convert controller actions before committing memory. A failed
                conversion leaves the previous memory and pending resets intact.

        Returns:
            Policy outputs with detached actions and caller-owned memory. TTT
            memory must be finite FP32 and advance exactly one anchor per row.
        """
        ids = _identities(env_ids)
        size = len(ids)
        if not size:
            raise ValueError("Native rollout requires at least one environment")
        if self._env_ids is not None and set(ids) != set(self._env_ids):
            raise ValueError("Active environment IDs changed; call reset() first")
        if reset_mask is not None and (
            not isinstance(reset_mask, Tensor)
            or reset_mask.dtype != torch.bool
            or reset_mask.shape != (size,)
        ):
            raise ValueError("reset_mask must be a boolean vector, one per environment")

        incoming = None
        device = torch.device("cpu")
        if self._memory is not None:
            device = self._memory.position.device
            old_rows = {env_id: index for index, env_id in enumerate(self._env_ids)}
            indices = torch.tensor([old_rows[env_id] for env_id in ids], device=device)
            # index_select copies tensors so a failing policy cannot edit our commit.
            incoming = self._memory.reorder(indices)
        reset = torch.tensor(
            [self._mode == "reset" or env_id in self._pending_resets for env_id in ids],
            dtype=torch.bool,
            device=device,
        )
        if reset_mask is not None:
            reset = reset | reset_mask.to(device)
        position = (
            torch.zeros(size, dtype=torch.long, device=device)
            if incoming is None
            else incoming.position.clone()
        )
        expected = torch.where(reset, 0, position) + 1
        with torch.no_grad():
            result = self.model.predict_with_memory(
                data,
                memory=incoming,
                policy_noise=policy_noise,
                reset_mask=reset if reset.any() else None,
            )
        candidate = _validate_result(result, size, expected, self._memory)
        actions = result["actions"].detach()
        if decode is not None:
            actions = decode(actions)
        owned = _snapshot(candidate)
        outputs = {
            **result,
            "actions": actions,
            "memory": candidate.detach(),
        }
        self._memory, self._env_ids = owned, ids
        self._pending_resets.clear()
        return outputs


def policy_seed(scene_seed: int, trial_id: int) -> int:
    """Choose independent policy noise for each repeat of a fixed scene."""
    if (
        type(scene_seed) is not int
        or type(trial_id) is not int
        or not 0 <= scene_seed < 1000000
        or not 0 <= trial_id < 10
    ):
        raise ValueError("Expected scene seed in [0,1000000) and trial in [0,10)")
    return scene_seed + 1000000 * trial_id


def validate_training_identity(metadata: dict, model_cfg: DictConfig) -> None:
    """Require matching native normalization, padded horizon and TTT algorithm."""
    if metadata["format"] != "rlinf_native_gr00t_sequence_v1":
        raise ValueError("Expected native GR00T sequence checkpoint")
    if metadata["processor"]["embodiment_id_mapping"].get("new_embodiment") != 10:
        raise ValueError("Expected new_embodiment slot 10")
    current = OmegaConf.to_container(model_cfg, resolve=True)
    saved = metadata["resolved_config"]["actor"]["model"]
    for key, default in (
        ("padding_aware_ttt", False),
        ("memory_action_horizon", None),
        ("mask_padded_action_dims", False),
    ):
        if current.get(key, default) != saved.get(key, default):
            raise ValueError(f"Evaluation/training identity mismatch: {key}")
    for key in (
        "model_path",
        "backbone_model_path",
        "dependency_path",
        "dependency_commit",
        "embodiment_tag",
        "action_dim",
        "valid_action_dim",
        "denoising_steps",
        "training_memory_source",
        "rl_head_config",
    ):
        if current.get(key) != saved.get(key):
            raise ValueError(f"Evaluation/training identity mismatch: {key}")
    # Execution cadence is an evaluation protocol, not a learned model field.
    chunks = current.get("num_action_chunks")
    supervised_horizon = metadata["resolved_config"]["data"]["robottt"][
        "action_horizon"
    ]
    if type(chunks) is not int or chunks not in (8, 16) or chunks > supervised_horizon:
        raise ValueError("Execution horizon must be 8 or 16 and within supervision")
    # Training provenance is distinct from inference's predicted-action writer.
    memory_source = current.get("training_memory_source")
    if current["rl_head_config"]["use_ttt"] and memory_source not in {
        "predicted_final",
        "supervised_noisy",
    }:
        raise ValueError(f"Unsupported TTT training memory source: {memory_source}")


def set_inference_precision(model: torch.nn.Module) -> None:
    """Keep the complete fast module FP32 while native parameters compute BF16."""

    fast_parameters = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, FastWeightTTT)
        for parameter in module.parameters()
    }
    for parameter in model.parameters():
        if id(parameter) in fast_parameters:
            if parameter.dtype != torch.float32:
                raise TypeError(
                    "TTT initial weights must be FP32 before precision setup"
                )
        else:
            parameter.data = parameter.data.to(torch.bfloat16)


class RoboTTTEvalPolicy(BasePolicy, nn.Module):
    """Load a native sequence checkpoint and carry one memory per environment."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.chunks = int(cfg.num_action_chunks)
        self.threshold = float(cfg.binary_action_threshold)
        self.env_ids: tuple[Hashable, ...] | None = None
        self.rollout: TTTRolloutState | None = None

    def load_inference_checkpoint(self, weights_path: str) -> None:
        """Restore a completed sequence checkpoint and its saved processor."""
        from gr00t.data.embodiment_tags import EmbodimentTag

        from rlinf.data.datasets.gr00t_n1d7 import build_processor
        from rlinf.workers.sft.fsdp_vla_sft_worker import SequenceCheckpoint

        from .ttt_dit import build_sequence_model

        weights_file = Path(weights_path).resolve()
        actor = weights_file.parent.parent
        if weights_file != actor / "model_state_dict" / "full_weights.pt":
            raise ValueError("Expected actor/model_state_dict/full_weights.pt")
        metadata = SequenceCheckpoint.validate(actor)
        validate_training_identity(metadata, self.cfg)
        self.processor, _, _ = build_processor(
            {
                "model": {"backbone_path": self.cfg.backbone_model_path},
                "data": metadata["resolved_config"]["data"]["robottt"],
            },
            str(actor / "processor_bundle.json"),
        )
        self.processor.eval()
        self.embodiment = EmbodimentTag.NEW_EMBODIMENT
        model = build_sequence_model(self.cfg, torch.float32)
        weights = torch.load(
            weights_file, map_location="cpu", weights_only=True, mmap=True
        )
        # load_state_dict would silently widen rounded fast weights to FP32.
        for path, module in model.named_modules():
            if isinstance(module, FastWeightTTT):
                for key, _ in module.named_parameters():
                    name = f"{path}.{key}"
                    if weights[name].dtype != torch.float32:
                        raise TypeError(f"Expected FP32 checkpoint tensor: {name}")
        for name, value in weights.items():
            if torch.is_floating_point(value) and not torch.isfinite(value).all():
                raise FloatingPointError(f"Nonfinite checkpoint tensor: {name}")
        model.load_state_dict(weights, strict=True)
        self.model = model.requires_grad_(False).eval()
        self.model.action_head.num_inference_timesteps = int(self.cfg.denoising_steps)
        if self.cfg.rl_head_config.use_ttt:
            self.rollout = TTTRolloutState(self.model, self.cfg.memory_mode)

    def prepare_for_inference(self, device: torch.device) -> None:
        """Move the unrounded FP32 model, then cast only the native parameters."""
        self.model.to(device)
        set_inference_precision(self.model)

    def start_episode(self, scene_seed: int, trial_id: int) -> None:
        """Initialize an independent single-slot trial on this rollout worker."""
        from rlinf.utils.utils import seed_everything

        seed_everything(policy_seed(scene_seed, trial_id))
        self.env_ids = ((scene_seed, trial_id),)
        if self.rollout is not None:
            self.rollout.reset()

    def default_forward(self, **kwargs):
        raise NotImplementedError("Sequence evaluation uses predict_action_batch")

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict,
        mode: str = "eval",
        *,
        env_ids: Sequence[Hashable] | None = None,
        policy_noise: Tensor | None = None,
        reset_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Decode an H40 prediction and commit at most one fast-weight update."""
        if mode != "eval":
            raise ValueError("Native sequence rollout requires eval mode")
        observations = OBS_CONVERSION["robocasa365"](env_obs)
        inputs = self.processor.process_observation(observations, self.embodiment)
        state = {k[6:]: v for k, v in observations.items() if k.startswith("state.")}

        def decode(predicted: Tensor) -> Tensor:
            if (
                predicted.shape != (len(env_obs["states"]), 40, 132)
                or not torch.isfinite(predicted).all()
            ):
                raise FloatingPointError(
                    "Expected finite [B,40,132] model-space predictions"
                )
            decoded = self.processor.decode_action(
                predicted.float().cpu().numpy(), self.embodiment, state=state
            )
            actions = ACTION_CONVERSION_N1D7["robocasa365"](
                decoded, self.chunks, self.threshold
            )
            return torch.from_numpy(actions)

        position = None
        if self.rollout is not None:
            ids = self.env_ids if env_ids is None else env_ids
            if ids is None or len(ids) != len(env_obs["states"]):
                raise ValueError("TTT inference requires one stable ID per observation")
            result = self.rollout.predict(
                inputs, ids, reset_mask, policy_noise, decode=decode
            )
            actions = result["actions"]
            position = result["memory"].position.cpu().tolist()
        elif self.cfg.rl_head_config.ttt.num_register_tokens:
            actions = decode(
                self.model.predict_with_memory(inputs, policy_noise=policy_noise)[
                    "actions"
                ]
            )
        else:
            if policy_noise is not None:
                raise ValueError(
                    "Baseline native get_action uses its seeded native RNG"
                )
            actions = decode(self.model.get_action(inputs)["action_pred"])
        return actions, {
            "prev_logprobs": None,
            "prev_values": None,
            "forward_inputs": {},
            "memory_position": position,
        }


def build_rollout_policy(
    cfg: DictConfig, torch_dtype: torch.dtype
) -> RoboTTTEvalPolicy:
    """Create the native eval policy. The rollout worker owns checkpoint loading."""
    if torch_dtype != torch.float32:
        raise ValueError("Native sequence evaluation requires FP32 checkpoint loading")
    return RoboTTTEvalPolicy(cfg)
