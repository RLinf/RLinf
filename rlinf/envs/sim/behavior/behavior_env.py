# Copyright 2025 The RLinf Authors.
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

import gc
import inspect
import json
import math
import os
import time
from typing import ClassVar

import gymnasium as gym
import ray
import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.envs.sim.behavior.instance_loader import (
    ActivityInstanceLoader,
    BatchedActivityInstanceLoader,
)
from rlinf.envs.sim.behavior.utils import (
    R1PRO_PROPRIO_KEYS,
    apply_env_wrapper,
    apply_runtime_renderer_settings,
    convert_uint8_rgb,
    setup_omni_cfg,
)
from rlinf.envs.utils import list_of_dict_to_dict_of_list, to_tensor
from rlinf.utils.logging import get_logger

__all__ = ["BehaviorEnv"]


def _preload_numba_llvmlite() -> None:
    # Isaac Sim's ``omni.isaac.core_archive`` ships an older numba in its
    # ``pip_prebundle`` and loads a few submodules during Kit startup,
    # which then mix with the venv's newer ``llvmlite`` and fail with
    # ``unknown attr 'nocapture'``. Preload the venv copies of just those
    # submodules so they win the ``sys.modules`` cache.
    import importlib

    for name in (
        "llvmlite",
        "numba",
        "numba.np.arrayobj",
        "numba.core.runtime.context",
    ):
        try:
            importlib.import_module(name)
        except Exception:
            pass


def _world_aabb(bounds):
    lo, hi = (value.tolist() for value in bounds)
    if len(lo) == len(hi) == 3 and all(
        math.isfinite(a) and math.isfinite(b) and a <= b
        for a, b in zip(lo, hi, strict=True)
    ):
        return {"min": lo, "max": hi}
    return None


@ray.remote(num_cpus=1)
class BehaviorProcess:
    def __init__(
        self,
        cfg: DictConfig,
        num_envs: int,
        pipeline_stage_num: int,
    ):
        _preload_numba_llvmlite()
        from omnigibson import envs

        self.batched = cfg.env_type == "behavior2026"
        if self.batched:
            required = {"env_indices", "get_obs", "render"}
            if not required.issubset(
                inspect.signature(envs.Environment.step).parameters
            ):
                raise RuntimeError(
                    "The 2026 BEHAVIOR evaluation requires the RLinf-adapted v3.9.4 simulator."
                )
        elif not hasattr(envs, "VectorEnvironment"):
            raise RuntimeError(
                "The legacy BEHAVIOR evaluation requires the RLinf v3.7.2 simulator."
            )

        self.logger = get_logger()
        self.pipeline_stage_num = pipeline_stage_num
        omni_cfg = setup_omni_cfg(cfg)
        loader = (
            BatchedActivityInstanceLoader if self.batched else ActivityInstanceLoader
        )
        self.instance_loader = loader.from_omni_cfg(omni_cfg)
        self.use_legacy_proprio = (
            self.batched and omni_cfg.robots[0].proprio_obs == R1PRO_PROPRIO_KEYS
        )

        # create env and apply env wrapper if enabled
        omni_cfg_dict = OmegaConf.to_container(
            omni_cfg,
            resolve=True,
            throw_on_missing=True,
        )
        if self.batched:
            omni_cfg_dict["env"]["num_envs"] = num_envs
            self._static_collision_boxes = {}
            self.env = envs.Environment(configs=omni_cfg_dict)
        else:
            # When pipeline stages > 1, each stage independently advances the
            # global physics per chunk step.  Divide physics_frequency so the
            # total physics rate stays at the configured value.
            if pipeline_stage_num > 1:
                omni_cfg_dict["env"]["physics_frequency"] = (
                    omni_cfg_dict["env"]["physics_frequency"] / pipeline_stage_num
                )
            self.env = envs.VectorEnvironment(num_envs, omni_cfg_dict)
        apply_runtime_renderer_settings()
        wrapper_name = OmegaConf.select(omni_cfg, "env.env_wrapper")
        self.env = apply_env_wrapper(self.env, wrapper_name, batched=self.batched)

        # Isaac Sim's `omni.kit.app` calls ``gc.disable()`` at startup.
        # OmniGibson has self-referential cycles and leaks memory when
        # cyclic GC is disabled. Since we do not need real-time performance,
        # enable cyclic GC here so that we do not encounter OOMs in long runs.
        gc.enable()

        self.skip_intermediate_renders = bool(
            OmegaConf.select(cfg, "skip_intermediate_renders", default=False)
        )

        # The batched wrapper delegates step via **kwargs. Inspect its SDK implementation.
        step_signature = inspect.signature(
            envs.Environment.step if self.batched else self.env.step
        )
        step_params = step_signature.parameters.values()
        step_supports_kwargs = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in step_params
        )
        self.step_supports_get_obs = (
            step_supports_kwargs or "get_obs" in step_signature.parameters
        )
        self.step_supports_render = (
            step_supports_kwargs or "render" in step_signature.parameters
        )
        self.step_supports_env_indices = "env_indices" in step_signature.parameters
        if self.skip_intermediate_renders and not self.step_supports_get_obs:
            self.logger.warning(
                "skip_intermediate_renders is True but OmniGibson env step does not "
                "support get_obs; this config will be ignored."
            )

        if self.pipeline_stage_num > 1 and not self.step_supports_env_indices:
            self.logger.warning(
                "pipeline_stage_num > 1 but OmniGibson env step does not support env_indices; "
                "this may cause inefficiency since every pipeline step will still "
                "advance every env with zeroed-out actions for inactive envs."
            )

    def get_activity_name(self):
        return self.instance_loader.activity_name

    def _static_collision_aabbs(self, obj, world_pose):
        """Return all per-mesh bounds for a rigid static assembly, if available."""
        signature = [v.tolist() for v in (*world_pose, obj.scale)]
        cached = self._static_collision_boxes.get(obj)
        if cached is None or cached[0] != signature:
            meshes = [
                mesh
                for link in obj.links.values()
                for mesh in link.collision_meshes.values()
            ]
            try:
                boxes = (
                    [_world_aabb(mesh.aabb) for mesh in meshes]
                    if len(meshes) > 1
                    else []
                )
            except (AttributeError, RuntimeError, ValueError):
                boxes = []
            cached = (signature, boxes if boxes and all(boxes) else None)
            self._static_collision_boxes[obj] = cached
        return cached[1]

    def get_scene_state(self, env_idx: int) -> tuple[list, dict]:
        """Read the observation, BDDL bindings, and geometry at the same scene step.

        Object and part poses use the base frame; bounding boxes use the world
        frame. Poses use metres and xyzw. OBB extents are full lengths.
        """
        from omnigibson.object_states import AABB, Open, ToggledOn
        from omnigibson.utils.transform_utils import relative_pose_transform

        scene = self.env.scenes[env_idx]
        task = self.env.task
        scope = task.object_scopes[env_idx]
        robot = task.get_agent(self.env, env_idx)
        base = robot.get_position_orientation()

        def base_pose(world_pose):
            pos, quat = relative_pose_transform(*world_pose, *base)
            return [round(x, 5) for x in (*pos.tolist(), *quat.tolist())]

        scoped_names = {getattr(entity, "name", None) for entity in scope.values()}
        objects = {}
        for obj in scene.objects:
            if obj is robot:
                continue
            try:
                world_pose = obj.get_position_orientation()
                relative_pose = base_pose(world_pose)
            except (RuntimeError, ValueError):
                if obj.name not in scoped_names:
                    raise
                continue
            if not all(math.isfinite(x) for x in relative_pose):
                continue
            entry = {"category": obj.category, "pose": relative_pose}
            parts = {
                name: {
                    "type": link.meta_link_type,
                    "pose": base_pose(link.get_position_orientation()),
                }
                for name, link in obj.links.items()
                if link.is_meta_link
            }
            states = getattr(obj, "states", {}) or {}
            if AABB in states:
                bounds = _world_aabb(states[AABB].get_value())
                if bounds is not None:
                    entry["aabb_world"] = bounds
                    if obj.fixed_base and obj.n_joints == 0:
                        components = self._static_collision_aabbs(obj, world_pose)
                        if components:
                            entry["collision_aabbs_world"] = components
            # Query the SDK's collision-mesh OBB only for movable task objects.
            if obj.name in scoped_names and not obj.fixed_base:
                try:
                    center, quat, extents, _ = obj.get_base_aligned_bbox()
                except (AttributeError, RuntimeError, ValueError):
                    pass  # Some non-rigid or collisionless objects have no OBB.
                else:
                    center, quat, extents = (
                        v.tolist() for v in (center, quat, extents)
                    )
                    if all(map(math.isfinite, (*center, *quat))) and all(
                        0 < length < math.inf for length in extents
                    ):
                        entry["obb_world"] = {
                            "center": center,
                            "extents": extents,
                            "orientation": quat,
                        }
            if Open in states:
                entry["open"] = bool(states[Open].get_value())
            if ToggledOn in states:
                switch = states[ToggledOn]
                entry["toggled_on"] = bool(switch.get_value())
                if switch.marker is not None:
                    parts["toggle_marker"] = {
                        "type": "toggle_region",
                        "pose": base_pose(switch.marker.get_position_orientation()),
                    }
            if parts:
                entry["parts"] = parts
            objects[obj.name] = entry

        task_objects = []
        for key in dict.fromkeys((*task.object_instance_to_category, *scope)):
            entity = scope.get(key)
            name = getattr(entity, "name", None)
            if entity is None:
                status = "unbound"
            elif entity is robot or name in objects:
                status = "bound"
            else:
                status = "unreadable"
            task_objects.append(
                {
                    "task_key": key,
                    "object_name": name,
                    "category": getattr(entity, "category", None),
                    "status": status,
                }
            )

        obs, _ = self.env.get_obs(env_indices=[env_idx])
        if self.use_legacy_proprio:
            self._restore_legacy_base_velocity(obs, [env_idx])
        return obs, {
            "base_pose_world": [*base[0].tolist(), *base[1].tolist()],
            "task_objects": task_objects,
            "objects": objects,
            "scene_step": int(self.env.episode_steps[env_idx]),
        }

    def _restore_legacy_base_velocity(self, observations, env_indices):
        # The batched SDK reports robot-frame velocity. Legacy RLinf observations end in raw base joint velocities.
        if env_indices is None:
            env_indices = range(self.env.num_envs)
        for obs, idx in zip(observations, env_indices, strict=True):
            robot = self.env.scenes[idx].robots[0]
            obs[robot.name]["proprio"][-3:] = robot.get_joint_velocities()[
                robot.base_control_idx
            ]

    def _call_step(self, actions, env_indices=None, get_obs=True, render=True):
        """Call ``self.env.step`` forwarding only the kwargs it supports."""
        kwargs = {}
        if self.step_supports_get_obs:
            kwargs["get_obs"] = get_obs
        if self.step_supports_render:
            kwargs["render"] = render
        if env_indices is not None:
            kwargs["env_indices"] = env_indices
        return self.env.step(actions, **kwargs)

    def _call_reset(self, reset_indices=None, get_obs=True):
        """Call ``self.env.reset`` through one normalized code path."""
        kwargs = {"get_obs": get_obs}
        if reset_indices is not None:
            kwargs["env_indices"] = reset_indices
        return self.env.reset(**kwargs)

    def _step_shard(
        self,
        actions: torch.Tensor,
        env_indices: list[int],
        need_obs: bool,
    ):
        """Step one shard for a single chunk timestep.

        ``actions`` is the zero-padded ``[num_shard, action_dim]`` action
        tensor (inactive rows already carry zero actions). ``env_indices``
        is the ascending list of local rows that should advance.

        Returns outputs only for ``env_indices``, in that same order.
        """
        if self.step_supports_env_indices:
            raw_obs, rewards, terminates, truncates, infos = self._call_step(
                actions[env_indices]
                if self.batched
                else [actions[i] for i in env_indices],
                env_indices=env_indices,
                get_obs=need_obs,
                render=need_obs,
            )
        else:
            raw_obs, rewards, terminates, truncates, infos = self._call_step(
                actions,
                get_obs=need_obs,
                render=need_obs,
            )
            if need_obs:
                raw_obs = [raw_obs[i] for i in env_indices]
            rewards = [rewards[i] for i in env_indices]
            terminates = [terminates[i] for i in env_indices]
            truncates = [truncates[i] for i in env_indices]
            infos = [infos[i] for i in env_indices]

        if need_obs and self.use_legacy_proprio:
            self._restore_legacy_base_velocity(raw_obs, env_indices)
        return (
            list(raw_obs) if need_obs else None,
            to_tensor(rewards),
            to_tensor(terminates),
            to_tensor(truncates),
            list(infos),
        )

    def chunk_step(self, actions, env_indices):
        """Step a full chunk for one shard.

        Args:
            actions: Zero-padded ``[num_shard, chunk, action_dim]`` action
                matrix for this VectorEnvironment.
            env_indices: Ascending local rows that should advance every
                chunk step.
        """
        _, chunk_size, _ = actions.shape

        results: list[tuple] = []
        for t in range(chunk_size):
            is_last = t == chunk_size - 1
            need_obs = not self.skip_intermediate_renders or is_last
            results.append(
                self._step_shard(actions[:, t], env_indices, need_obs=need_obs)
            )
        return tuple(zip(*results))

    def reset(
        self, reset_indices=None, get_obs=True, *, instance_ids: list[int] | None = None
    ):
        self.instance_loader.prepare_reset(
            self.env, reset_indices, instance_ids=instance_ids
        )
        result = self._call_reset(
            reset_indices=reset_indices,
            get_obs=get_obs,
        )
        if not get_obs:
            return None, None

        raw_obs, infos = result
        if self.use_legacy_proprio:
            self._restore_legacy_base_velocity(raw_obs, reset_indices)
        if self.batched:
            infos = [{"obs_info": info} for info in infos["obs_info"]]
        return list(raw_obs), list(infos)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


class BehaviorProcessPool:
    """Singleton OmniGibson subprocess pool manager.

    Use :meth:`acquire_shared` to obtain the singleton pool; use :meth:`release_shared` when done.
    """

    _shared_pool: ClassVar["BehaviorProcessPool | None"] = None
    _shared_refcount: ClassVar[int] = 0
    _pipeline_next_idx: ClassVar[int] = 0

    @classmethod
    def acquire_shared(
        cls,
        cfg: DictConfig,
        worker_info,
        pipeline_stage_num: int,
        num_envs: int,
    ) -> tuple["BehaviorProcessPool", int]:
        """Attach to the shared pool and return ``(pool, pool_offset)``."""
        if cls._shared_pool is None:  # pool init
            total_envs = int(OmegaConf.select(cfg, "total_num_envs", default=None))
            total_envs_per_worker = total_envs // worker_info.group_world_size
            num_env_subprocess = int(
                OmegaConf.select(cfg, "num_env_subprocess", default=1)
            )
            cls._shared_pool = cls(
                cfg,
                total_envs_per_worker,
                num_env_subprocess,
                pipeline_stage_num,
            )

        idx = cls._pipeline_next_idx
        global_offset = idx * num_envs
        pool = cls._shared_pool

        if global_offset + num_envs > pool.total_num_envs:
            raise ValueError(
                f"BehaviorEnv slice [{global_offset}, {global_offset + num_envs}) "
                f"exceeds pool total_num_envs={pool.total_num_envs}."
            )
        cls._pipeline_next_idx += 1
        cls._shared_refcount += 1
        return pool, global_offset

    @classmethod
    def release_shared(cls) -> None:
        """Drop refcount; tear down the shared pool when the last env releases."""
        if cls._shared_pool is None:
            return
        cls._shared_refcount -= 1
        if cls._shared_refcount <= 0:
            cls._shared_pool.close()
            cls._shared_pool = None
            cls._pipeline_next_idx = 0

    def __init__(
        self,
        cfg: DictConfig,
        total_num_envs: int,
        num_env_subprocess: int,
        pipeline_stage_num: int,
    ):
        if total_num_envs % num_env_subprocess != 0:
            raise ValueError(
                f"total_num_envs({total_num_envs}) must be divisible by num_env_subprocess({num_env_subprocess})"
            )

        self.logger = get_logger()
        self.cfg = cfg
        self.total_num_envs = total_num_envs
        self.num_env_subprocess = num_env_subprocess
        self.num_env_shard = total_num_envs // num_env_subprocess
        if (
            cfg.env_type == "behavior2026"
            and self.num_env_shard > 1
            and OmegaConf.select(cfg, "omni_config.task.online_object_sampling")
        ):
            raise ValueError(
                "Online object sampling requires one scene per simulator process."
            )
        self.skip_intermediate_renders = bool(
            OmegaConf.select(cfg, "skip_intermediate_renders", default=False)
        )

        # Create subprocess actors with a retry/backoff loop. Actor startup
        # can fail (e.g. simulator plugin errors); retry a few times to handle
        # transient failures. Configurable via `behavior.init_retry_*` keys.
        max_attempts = int(
            OmegaConf.select(cfg, "behavior.init_retry_count", default=3)
        )
        retry_delay = float(
            OmegaConf.select(cfg, "behavior.init_retry_delay", default=5.0)
        )
        backoff = float(
            OmegaConf.select(cfg, "behavior.init_retry_backoff", default=2.0)
        )

        for attempt in range(1, max_attempts + 1):
            try:
                self.env_processes = [
                    BehaviorProcess.remote(
                        self.cfg,
                        self.num_env_shard,
                        pipeline_stage_num,
                    )
                    for _ in range(self.num_env_subprocess)
                ]

                # Wait for all instances to initialize and fetch their activity name
                activity_names_refs = [
                    proc.get_activity_name.remote() for proc in self.env_processes
                ]
                activity_names = ray.get(activity_names_refs)
                break
            except Exception as e:  # noqa: BLE001 - we want to catch any Ray/OmniGibson init error
                # Best-effort cleanup of any partially-created actors
                for proc in getattr(self, "env_processes", []):
                    try:
                        ray.kill(proc)
                    except Exception:
                        pass
                self.env_processes = []

                if attempt >= max_attempts:
                    self.logger.error(
                        "Failed to start BehaviorProcess actors after %d attempts: %s",
                        attempt,
                        e,
                    )
                    raise

                self.logger.warning(
                    "BehaviorProcess creation failed (attempt %d/%d): %s; retrying in %.1fs",
                    attempt,
                    max_attempts,
                    e,
                    retry_delay,
                )
                time.sleep(retry_delay)
                retry_delay *= backoff

        if len(set(activity_names)) != 1:
            raise RuntimeError(
                f"Behavior env subprocesses reported different activity_name: "
                f"{activity_names}"
            )
        self.activity_name = activity_names[0]

    def _slice_plan(
        self, global_start: int, num_envs: int
    ) -> list[tuple[int, list[int], list[int]]]:
        """Build the per-subprocess plan for a contiguous global slice.

        Returns entries of ``(subproc_idx, slice_positions, local_rows)``.
        ``slice_positions`` are indices inside the caller's slice and
        ``local_rows`` are the matching rows owned by that subprocess.
        """
        slice_positions_by_proc = [[] for _ in range(self.num_env_subprocess)]
        local_rows_by_proc = [[] for _ in range(self.num_env_subprocess)]
        for pos in range(num_envs):
            global_idx = global_start + pos
            sp = global_idx % self.num_env_subprocess
            slice_positions_by_proc[sp].append(pos)
            local_rows_by_proc[sp].append(global_idx // self.num_env_subprocess)

        return [
            (sp, slice_positions_by_proc[sp], local_rows_by_proc[sp])
            for sp in range(self.num_env_subprocess)
            if slice_positions_by_proc[sp]
        ]

    def env_reset_slice(
        self, global_start: int, num_envs: int, *, instance_ids: list[int] | None = None
    ):
        """Reset a slice, optionally with one cached instance ID per row."""
        if instance_ids is not None and len(instance_ids) != num_envs:
            raise ValueError("Expected one BEHAVIOR instance ID per environment.")
        if num_envs == 0:
            return [], []
        plan = self._slice_plan(global_start, num_envs)
        refs = [
            self.env_processes[sp].reset.remote(
                local_rows,
                instance_ids=(
                    None
                    if instance_ids is None
                    else [instance_ids[p] for p in positions]
                ),
            )
            for sp, positions, local_rows in plan
        ]

        shard_results = ray.get(refs)
        all_raw_obs: list = [None] * num_envs
        all_infos: list = [None] * num_envs
        for (raw_obs, infos), (_sp, positions, _local_rows) in zip(shard_results, plan):
            for pos, obs, info in zip(positions, raw_obs, infos):
                all_raw_obs[pos] = obs
                all_infos[pos] = info
        return all_raw_obs, all_infos

    def env_chunk_step_slice(
        self,
        global_start: int,
        slice_num_envs: int,
        chunk_actions: torch.Tensor,
    ):
        """Run chunk_step on shards; pool handles all sharding/merging.
        ``chunk_actions`` must be ``[slice_num_envs, chunk, action_dim]``.
        """
        chunk_size = chunk_actions.shape[1]
        action_dim = chunk_actions.shape[-1]
        plan = self._slice_plan(global_start, slice_num_envs)

        refs = []
        for sp, positions, local_rows in plan:
            actions_j = torch.zeros(
                self.num_env_shard,
                chunk_size,
                action_dim,
                dtype=chunk_actions.dtype,
            )
            actions_j[local_rows] = chunk_actions[positions]
            refs.append(self.env_processes[sp].chunk_step.remote(actions_j, local_rows))

        shard_results = ray.get(refs)
        return self._merge_shards(shard_results, plan, slice_num_envs, chunk_size)

    def _merge_shards(
        self,
        shard_results: list,
        plan: list[tuple[int, list[int], list[int]]],
        slice_num_envs: int,
        chunk_size: int,
    ):
        """Gather per-subprocess shard outputs into ``[chunk][slice]`` order."""
        merged_obs: list = []
        merged_rewards: list = []
        merged_terms: list = []
        merged_trunc: list = []
        merged_infos: list = []
        for t in range(chunk_size):
            is_last = t == chunk_size - 1
            need_obs = not self.skip_intermediate_renders or is_last
            obs_t: list | None = [None] * slice_num_envs if need_obs else None
            reward_t = torch.zeros(slice_num_envs, dtype=torch.float32)
            term_t = torch.zeros(slice_num_envs, dtype=torch.bool)
            trunc_t = torch.zeros(slice_num_envs, dtype=torch.bool)
            info_t: list = [{} for _ in range(slice_num_envs)]
            for (obs_per_t, rewards_per_t, terms_per_t, truncs_per_t, infos_per_t), (
                _sp,
                positions,
                _local_rows,
            ) in zip(shard_results, plan):
                obs_at_t = obs_per_t[t]
                rewards_at_t = rewards_per_t[t]
                terms_at_t = terms_per_t[t]
                truncs_at_t = truncs_per_t[t]
                infos_at_t = infos_per_t[t]
                for i, pos in enumerate(positions):
                    if need_obs:
                        obs_t[pos] = obs_at_t[i]
                    reward_t[pos] = float(rewards_at_t[i])
                    term_t[pos] = bool(terms_at_t[i])
                    trunc_t[pos] = bool(truncs_at_t[i])
                    info_t[pos] = infos_at_t[i]
            merged_obs.append(obs_t)
            merged_rewards.append(reward_t)
            merged_terms.append(term_t)
            merged_trunc.append(trunc_t)
            merged_infos.append(info_t)
        return merged_obs, merged_rewards, merged_terms, merged_trunc, merged_infos

    def close(self) -> None:
        refs = [proc.close.remote() for proc in self.env_processes]
        ray.get(refs)

        # Kill the procs to free up resources immediately
        for proc in self.env_processes:
            ray.kill(proc)

        self.env_processes = []


class BehaviorEnv(gym.Env):
    def __init__(
        self,
        cfg,
        num_envs,
        seed_offset,
        total_num_processes,
        worker_info,
        record_metrics=True,
    ):
        self.cfg = cfg
        self.reward_coef = cfg.get("reward_coef", 1)

        self.num_envs = num_envs
        self.ignore_terminations = cfg.ignore_terminations
        self.seed_offset = seed_offset
        self.seed = self.cfg.seed + seed_offset
        self.total_num_processes = total_num_processes
        self.worker_info = worker_info
        self.record_metrics = record_metrics
        self._is_start = True
        self.enable_offload = cfg.get("enable_offload", False)
        self.enable_init_offload = cfg.get("enable_init_offload", True)
        self.pool = None
        self.pool_offset = None
        self.task_description = None
        if total_num_processes % worker_info.group_world_size != 0:
            raise ValueError(
                f"total_num_processes ({total_num_processes}) must be divisible by "
                f"worker_info.group_world_size ({worker_info.group_world_size}) to infer pipeline_stage_num."
            )
        self.pipeline_stage_num = total_num_processes // worker_info.group_world_size

        self.auto_reset = cfg.auto_reset
        self.batched = cfg.env_type == "behavior2026"
        self._fixed_eval = self.batched and not self.auto_reset
        self._steps_since_reset = 0
        self.max_episode_steps = torch.tensor(cfg.max_episode_steps)
        self.use_fixed_reset_state_ids = cfg.use_fixed_reset_state_ids
        if self.record_metrics:
            self._init_metrics()
        if not (self.enable_offload and not self.enable_init_offload):
            self._ensure_pool()
            self._init_env()

    def _ensure_pool(self):
        if self.pool is None:
            self.pool, self.pool_offset = BehaviorProcessPool.acquire_shared(
                self.cfg,
                self.worker_info,
                self.pipeline_stage_num,
                self.num_envs,
            )

    def _load_tasks_cfg(self, activity_name: str):
        # Read task description

        task_description_path = os.path.join(
            os.path.dirname(__file__), "behavior_task.jsonl"
        )
        with open(task_description_path, "r") as f:
            text = f.read()
            task_description = [json.loads(x) for x in text.strip().split("\n") if x]
        task_description_map = {
            task_description[i]["task_name"]: task_description[i]["task"]
            for i in range(len(task_description))
        }
        self.task_description = task_description_map[activity_name]

    def _init_env(self):
        self._ensure_pool()
        self._load_tasks_cfg(self.pool.activity_name)

    def env_reset(self, *, instance_ids: list[int] | None = None):
        self._ensure_pool()
        return self.pool.env_reset_slice(
            self.pool_offset, self.num_envs, instance_ids=instance_ids
        )

    def get_scene_state(self, index: int = 0) -> tuple[dict, dict]:
        """Read one row of this environment's slice without stepping or resetting."""
        if not self.batched:
            raise ValueError("Scene queries require env_type=behavior2026.")
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        self._ensure_pool()
        [(shard, _, rows)] = self.pool._slice_plan(self.pool_offset + index, 1)
        actor = self.pool.env_processes[shard]
        obs, scene = ray.get(actor.get_scene_state.remote(rows[0]))
        return self._wrap_obs(obs), scene

    def env_chunk_step(self, chunk_actions: torch.Tensor):
        self._ensure_pool()
        return self.pool.env_chunk_step_slice(
            self.pool_offset,
            self.num_envs,
            chunk_actions,
        )

    def _extract_obs_image(self, raw_obs):
        state = None
        for sensor_data in raw_obs.values():
            assert isinstance(sensor_data, dict)
            for k, v in sensor_data.items():
                if "left_realsense_link:Camera:0" in k:
                    left_camera = v
                elif "right_realsense_link:Camera:0" in k:
                    right_camera = v
                elif "zed_link:Camera:0" in k:
                    head_camera = v
                elif "proprio" in k:
                    state = v
        assert state is not None, (
            "state is not found in the observation which is required for the behavior training."
        )

        obs = {
            "main_images": convert_uint8_rgb(head_camera["rgb"]),
            "wrist_images": torch.stack(
                [convert_uint8_rgb(cam["rgb"]) for cam in (left_camera, right_camera)]
            ),  # [N_IMG, H, W, C]
            "state": state,
        }
        cameras = (head_camera, left_camera, right_camera)
        if self.batched and all("depth_linear" in cam for cam in cameras):
            # Tiled cameras may include a trailing channel; RLinf uses one H x W depth map per view.
            depths = [
                cam["depth_linear"].reshape(cam["rgb"].shape[:2]) for cam in cameras
            ]
            obs["main_depths"] = depths[0]
            obs["extra_view_depths"] = torch.stack(depths[1:])
        return obs

    def _wrap_obs(self, obs_list):
        extracted_obs_list = []
        for obs in obs_list:
            extracted_obs = self._extract_obs_image(obs)
            extracted_obs_list.append(extracted_obs)

        obs = {
            "main_images": torch.stack(
                [obs["main_images"] for obs in extracted_obs_list], axis=0
            ),  # [N_ENV, H, W, C]
            "wrist_images": torch.stack(
                [obs["wrist_images"] for obs in extracted_obs_list], axis=0
            ),  # [N_ENV, N_IMG, H, W, C]
            "task_descriptions": [self.task_description] * len(extracted_obs_list),
            "states": torch.stack(
                [obs["state"] for obs in extracted_obs_list], axis=0
            ),  # [N_ENV, STATE_DIM]
        }
        if "main_depths" in extracted_obs_list[0]:
            obs["main_depths"] = torch.stack(
                [item["main_depths"] for item in extracted_obs_list], axis=0
            )
            obs["extra_view_depths"] = torch.stack(
                [item["extra_view_depths"] for item in extracted_obs_list], axis=0
            )
        return obs

    def _calc_step_reward(self, reward):
        return self.reward_coef * reward

    def reset(self, *, instance_ids: list[int] | None = None):
        """Reset the slice, optionally selecting one cached instance per row."""
        if self.enable_offload and self.pool is None:
            self._init_env()
        raw_obs, infos = self.env_reset(instance_ids=instance_ids)
        self._steps_since_reset = 0
        obs = self._wrap_obs(raw_obs)
        rewards = torch.zeros(self.num_envs, dtype=bool)
        self._reset_metrics()
        infos = self._record_metrics(rewards, infos)
        return obs, infos

    def chunk_step(self, chunk_actions):
        # chunk_actions: [num_envs, chunk_step, action_dim].
        chunk_actions = torch.as_tensor(chunk_actions).detach().cpu()
        if self._fixed_eval:
            remaining = self.cfg.max_episode_steps - self._steps_since_reset
            if remaining <= 0:
                raise RuntimeError(
                    "Reset the BEHAVIOR environment before starting another episode."
                )
            chunk_actions = chunk_actions[:, :remaining]
        (
            raw_obs_list,
            raw_rewards_list,
            raw_terminations_list,
            raw_truncations_list,
            raw_infos_list,
        ) = self.env_chunk_step(chunk_actions)
        if self._fixed_eval:
            self._steps_since_reset += chunk_actions.shape[1]

        obs_list = []
        infos_list = []
        scaled_rewards_list = []
        info_done_flags = []
        for raw_obs, raw_rewards, step_infos in zip(
            raw_obs_list,
            raw_rewards_list,
            raw_infos_list,
        ):
            if raw_obs is None:
                obs_list.append(None)
            else:
                obs_list.append(self._wrap_obs(raw_obs))
            step_rewards = self._calc_step_reward(raw_rewards)
            infos_list.append(self._record_metrics(step_rewards, step_infos))
            scaled_rewards_list.append(step_rewards)
            if not self.batched:
                # `raw_infos_list[i]` is a list of per-env info dicts for chunk step i.
                step_done = [
                    self._extract_info_done(info) if isinstance(info, dict) else False
                    for info in step_infos
                ]
                info_done_flags.append(torch.tensor(step_done, dtype=torch.bool))

        chunk_rewards = torch.stack(
            scaled_rewards_list, dim=1
        )  # [num_envs, chunk_steps]
        raw_terminations = torch.stack(
            raw_terminations_list, dim=1
        )  # [num_envs, chunk_steps]
        raw_truncations = torch.stack(
            raw_truncations_list, dim=1
        )  # [num_envs, chunk_steps]

        past_terminations = raw_terminations.any(dim=1)
        past_truncations = raw_truncations.any(dim=1)

        # Some OmniGibson builds may report episode completion primarily via
        # `info["done"]` while leaving `terminations`/`truncations` booleans
        # as all-False for the whole chunk. RLinf's evaluation metrics gate on
        # `terminations|truncations`, so we fall back to info-done here.
        reported_dones = (
            past_terminations
            if self.batched
            else torch.stack(info_done_flags, dim=1).any(dim=1)
        )
        if self.ignore_terminations:
            past_truncations |= reported_dones
            past_terminations = torch.zeros_like(past_terminations)
        elif not self.batched:
            past_terminations |= reported_dones
        past_dones = torch.logical_or(past_terminations, past_truncations)

        if past_dones.any() and self.auto_reset:
            obs_list[-1], infos_list[-1] = self._handle_auto_reset(
                past_dones, obs_list[-1], infos_list[-1]
            )

        chunk_terminations = torch.zeros_like(raw_terminations)
        chunk_terminations[:, -1] = past_terminations

        chunk_truncations = torch.zeros_like(raw_truncations)
        chunk_truncations[:, -1] = past_truncations
        return (
            obs_list,
            chunk_rewards,
            chunk_terminations,
            chunk_truncations,
            infos_list,
        )

    @property
    def device(self):
        return "cuda"

    @property
    def elapsed_steps(self):
        return self.max_episode_steps

    @property
    def is_start(self):
        return self._is_start

    @is_start.setter
    def is_start(self, value):
        self._is_start = value

    def _init_metrics(self):
        self.success_once = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.returns = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float32
        )

    def _reset_metrics(self, env_idx=None):
        if not self.record_metrics:
            return
        if env_idx is not None:
            mask = torch.zeros(self.num_envs, dtype=bool, device=self.device)
            mask[env_idx] = True
        else:
            mask = torch.ones(self.num_envs, dtype=bool, device=self.device)
        self.success_once[mask] = False
        self.returns[mask] = 0

    def _record_metrics(self, rewards, infos):
        info_lists = []
        for env_idx, (reward, info) in enumerate(zip(rewards, infos)):
            done_dict = info.get("done", {})
            episode_info = {
                "success": done_dict.get("success", False),
                "episode_length": info.get("episode_length", 0),
            }
            self.returns[env_idx] += reward
            self.success_once[env_idx] = self.success_once[env_idx] | done_dict.get(
                "success", False
            )
            episode_info["success_once"] = self.success_once[env_idx].clone()

            episode_info["return"] = self.returns[env_idx].clone()
            episode_info["episode_len"] = self.elapsed_steps.clone()
            episode_info["reward"] = (
                episode_info["return"] / episode_info["episode_len"]
            )
            if self.ignore_terminations:
                episode_info["success_at_end"] = (
                    episode_info["success"] if self.batched else info["success"]
                )

            info_lists.append(episode_info)

        infos = {"episode": to_tensor(list_of_dict_to_dict_of_list(info_lists))}
        return infos

    @staticmethod
    def _extract_info_done(info: dict) -> bool:
        tc = info["done"]["termination_conditions"]
        return any(v["done"] for v in tc.values())

    def _handle_auto_reset(self, dones, extracted_obs, infos):
        final_obs = extracted_obs.copy()
        env_idx = torch.arange(0, self.num_envs, device=self.device)[dones]
        options = {"env_idx": env_idx}
        final_info = infos.copy()
        if self.use_fixed_reset_state_ids:
            options.update(episode_id=self.reset_state_ids[env_idx])
        extracted_obs, infos = self.reset()
        # gymnasium calls it final observation but it really is just o_{t+1} or the true next observation
        infos["final_observation"] = final_obs
        infos["final_info"] = final_info
        infos["_final_info"] = dones
        infos["_final_observation"] = dones
        infos["_elapsed_steps"] = dones
        return extracted_obs, infos

    def update_reset_state_ids(self):
        # use for multi task training
        pass

    def offload(self):
        self.close()

    def close(self):
        if self.pool:
            BehaviorProcessPool.release_shared()
            self.pool = None
            self.pool_offset = None
