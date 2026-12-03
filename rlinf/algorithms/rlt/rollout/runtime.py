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

from typing import Any, Literal

import numpy as np
import torch
from omegaconf import OmegaConf

from rlinf.algorithms.rlt.config import is_gate_trace_enabled
from rlinf.algorithms.rlt.data.transition import (
    PREFIX_OBS_KEYS,
    RLT_TRANSITION_PREFIX,
)
from rlinf.algorithms.rlt.rollout.route import (
    RLTRouteContext,
    build_rlt_route,
)
from rlinf.data.schema.embodied_types import (
    ActionPayload,
    EnvPart,
    PolicyInput,
    TrajectoryKey,
    TrajectorySource,
    split_batch_value,
)
from rlinf.models.embodiment.prefix_features import (
    check_prefix_feature_dim,
    extract_prefix_obs,
)


class RLTRolloutRuntime:
    """Own the frozen feature model, routing, and terminal feature cache."""

    def __init__(
        self,
        cfg: Any,
        policy_model: Any,
        feature_model: Any,
        *,
        gate: Any = None,
        expert_model: Any = None,
    ) -> None:
        self.policy_model = policy_model
        self.feature_model = feature_model
        self.gate = gate
        self.expert_model = expert_model
        self.route = build_rlt_route(cfg)
        self.collect_gate_trace = is_gate_trace_enabled(cfg)
        self._terminal_features = {}
        self._intermediate_features = {}

    @classmethod
    def build(
        cls, cfg: Any, policy_model: Any, *, device: Any
    ) -> "RLTRolloutRuntime | None":
        """Build an optional runtime without changing non-Prefix model configs."""
        from rlinf.algorithms.expert import build_expert_model_config
        from rlinf.models import get_model

        feature_cfg = OmegaConf.select(
            cfg, "rollout.prefix_feature_model", default=None
        )
        gate_cfg = OmegaConf.select(cfg, "rollout.routing_gate", default=None)
        if feature_cfg is None:
            if gate_cfg is not None and gate_cfg.get("enable", False):
                raise ValueError(
                    "rollout.routing_gate requires rollout.prefix_feature_model."
                )
            return None
        model_cfg = (
            cfg.rollout.model if cfg.runner.get("only_eval", False) else cfg.actor.model
        )
        feature_model = get_model(feature_cfg)
        feature_model.eval()
        feature_model.requires_grad_(False)
        check_prefix_feature_dim(feature_model, model_cfg.z_dim)
        gate = None
        if gate_cfg is not None and gate_cfg.get("enable", False):
            from rlinf.algorithms.flex_rlt.gates.base import build_routing_gate

            gate = build_routing_gate(
                gate_cfg,
                device=device,
                num_action_chunks=model_cfg.num_action_chunks,
                env_decoupled_mode=cfg.runner.get("enable_decoupled_mode", False),
            )
        expert_model = None
        if cfg.rollout.get("expert_model", None):
            expert_cfg = build_expert_model_config(
                cfg, model_cfg, rlt_feature_model_config=feature_cfg
            )
            expert_model = get_model(expert_cfg)
            if cfg.runner.get("expert_ckpt_path", None):
                expert_model.load_state_dict(torch.load(cfg.runner.expert_ckpt_path))
            expert_model.eval()
        return cls(
            cfg, policy_model, feature_model, gate=gate, expert_model=expert_model
        )

    def reset(self, mode: Literal["train", "eval"]) -> None:
        """Clear only the requested mode's routing and cached terminal features."""
        if self.gate is not None:
            self.gate.reset(mode=mode)
        self._terminal_features.clear()
        self._intermediate_features.clear()

    def to(self, device: Any) -> None:
        """Move every runtime-owned model to ``device``."""
        self.feature_model.to(device)
        if self.expert_model is not None:
            self.expert_model.to(device)
        if self.gate is not None:
            self.gate.to(device)
        self._terminal_features.clear()
        self._intermediate_features.clear()

    def _features(self, obs: dict) -> dict:
        return extract_prefix_obs(self.feature_model, obs)

    def _extract_intermediate_features(
        self, intermediate_obs: list[dict[str, Any]]
    ) -> dict[str, torch.Tensor]:
        extracted = [self._features(obs) for obs in intermediate_obs]
        return {
            key: torch.stack([feat[key] for feat in extracted], dim=1)
            for key in PREFIX_OBS_KEYS
        }

    @torch.no_grad()
    def prepare_transitions(self, request: PolicyInput) -> None:
        """Cache post-action and intermediate features for completed env steps."""
        self._terminal_features.clear()
        self._intermediate_features.clear()
        if not request.env_parts:
            return
        observations = split_batch_value(request.obs, request.request_sizes)
        for part, obs in zip(request.env_parts, observations):
            if part is None:
                continue
            if part.requires_inference or request.is_last:
                self._terminal_features[id(part)] = self._features(
                    part.next_obs if part.next_obs is not None else obs
                )
            if part.intermediate_obs:
                self._intermediate_features[id(part)] = (
                    self._extract_intermediate_features(part.intermediate_obs)
                )

    def transition_obs(
        self, part: EnvPart, policy_obs: dict | None, current_features: dict | None
    ) -> dict:
        """Return post-action features for a completed environment step."""
        cached = self._terminal_features.pop(id(part), None)
        if cached is not None:
            return cached
        if current_features is not None:
            return current_features
        obs = part.next_obs if part.next_obs is not None else policy_obs
        if obs is None:
            raise ValueError("Prefix transition requires a post-action observation.")
        return self._features(obs)

    @torch.no_grad()
    def intermediate_transition_obs(
        self, part: EnvPart
    ) -> dict[str, torch.Tensor] | None:
        """Return stacked intermediate-step prefix features ``[B, K, ...]`` if present."""
        cached = self._intermediate_features.pop(id(part), None)
        if cached is not None:
            return cached
        if part.intermediate_obs:
            return self._extract_intermediate_features(part.intermediate_obs)
        return None

    @torch.no_grad()
    def predict(
        self,
        request: PolicyInput,
        *,
        mode: Literal["train", "eval"] = "train",
        version: int = 0,
        stage_id: int = 0,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Infer actions after resolving old-episode terminal features."""
        self.prepare_transitions(request)
        sources = request.sources
        if not sources:
            batch_size = next(
                value.shape[0]
                for value in request.obs.values()
                if isinstance(value, (torch.Tensor, np.ndarray))
            )
            sources = [
                TrajectorySource(
                    key=TrajectoryKey(
                        step_id=0,
                        epoch_id=0,
                        env_rank=-1,
                        stage_id=stage_id,
                        chunk_id=0,
                    ),
                    size=batch_size,
                )
            ]
        features = self._features(request.obs)
        actions, result = self.policy_model.predict_action_batch(
            env_obs=features, mode=mode, return_obs=True
        )
        if isinstance(actions, np.ndarray):
            actions = torch.from_numpy(actions)
        actor_switch = request.rlt_switch_flags
        expert_requested = request.intervene_flags
        if self.gate is not None:
            decision = self.gate.step(
                request.obs,
                mode=mode,
                stage_id=stage_id,
                sources=sources,
                reset_mask=request.dones,
                external_actor_switch=actor_switch,
                actor_routing_enabled=self.route.actor_routing_enabled(version),
                expert_routing_enabled=self.route.expert_routing_enabled(
                    version, mode=mode, expert_model=self.expert_model
                ),
            )
            if self.gate.controls_actor_routing:
                actor_switch = decision.actor_switch
            expert_requested = decision.expert_requested
            # ``rollout_infos`` feeds the env; ``trajectory_infos`` rides the
            # actor channel and is consumed only by the calibration trace writer.
            result["rollout_infos"] = decision.trajectory_infos
            if self.collect_gate_trace:
                result["trajectory_infos"] = decision.trajectory_infos
        output = self.route.route(
            RLTRouteContext(
                env_obs=request.obs,
                rlt_obs=features,
                student_actions=actions,
                result=result,
                mode=mode,
                rlt_switch_flags=actor_switch,
                intervene_requested=expert_requested,
                expert_model=self.expert_model,
                version=version,
            )
        )
        for key in PREFIX_OBS_KEYS:
            output.result["forward_inputs"][f"{RLT_TRANSITION_PREFIX}{key}"] = features[
                key
            ]
        return output.actions, output.result

    def action_payload(
        self, actions: torch.Tensor, diagnostics: dict | None
    ) -> ActionPayload:
        """Attach only environment-facing gate feedback to executable actions."""
        infos = {}
        if self.gate is not None:
            infos = {
                key: diagnostics[key]
                for key in self.gate.rollout_info_keys
                if diagnostics is not None and key in diagnostics
            }
        return ActionPayload(actions=actions, rollout_infos=infos)
