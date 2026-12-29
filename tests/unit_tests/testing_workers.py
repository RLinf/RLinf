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

"""Test-support worker classes used by scaling and channel integration tests."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import os
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from omegaconf import DictConfig, OmegaConf

from rlinf.scheduler import Channel, Cluster, NodePlacementStrategy, Worker


class AutoRecoveryExitOnceWorker(Worker):
    """Worker that exits once on rank 0, then succeeds after recovery."""

    def run_once_then_recover(self, failure_marker_path: str):
        """Crash rank 0 once, then return normally on the recovered retry."""
        marker = Path(failure_marker_path)
        if self._rank == 0 and not marker.exists():
            marker.write_text("rank-0-failed-once\n", encoding="utf-8")
            os._exit(1)

        return {
            "rank": self._rank,
            "world_size": self._world_size,
            "pid": os.getpid(),
            "status": "recovered" if self._rank == 0 else "healthy",
        }

    def report_alive(self):
        """Return a lightweight liveness payload for follow-up calls."""
        return {
            "rank": self._rank,
            "world_size": self._world_size,
            "pid": os.getpid(),
            "status": "alive",
        }


class AutoRecoveryExitNTimesWorker(Worker):
    """Worker that exits on rank 0 until a configured failure count is reached."""

    def fail_n_times_then_recover(self, failure_state_dir: str, fail_count: int):
        """Crash rank 0 until it has failed ``fail_count`` times."""
        state_dir = Path(failure_state_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        counter_file = state_dir / "rank0_failures.txt"
        current_failures = 0
        if counter_file.exists():
            current_failures = int(
                counter_file.read_text(encoding="utf-8").strip() or "0"
            )

        if self._rank == 0 and current_failures < fail_count:
            counter_file.write_text(str(current_failures + 1), encoding="utf-8")
            os._exit(1)

        return {
            "rank": self._rank,
            "world_size": self._world_size,
            "pid": os.getpid(),
            "failures_seen": current_failures,
            "status": "recovered" if self._rank == 0 else "healthy",
        }


class AutoRecoveryOrderedWorker(Worker):
    """Worker that records call order and can fail once before recovery."""

    def fail_once_then_record(self, state_dir: str, label: str, delay_s: float = 0.0):
        """Fail rank 0 once, otherwise append the label to a shared order log."""
        state_path = Path(state_dir)
        state_path.mkdir(parents=True, exist_ok=True)
        fail_file = state_path / "rank0_failed_once.txt"
        order_file = state_path / "order.log"
        if self._rank == 0 and not fail_file.exists():
            fail_file.write_text("1\n", encoding="utf-8")
            os._exit(1)

        if delay_s > 0:
            time.sleep(delay_s)
        with order_file.open("a", encoding="utf-8") as handle:
            handle.write(f"{label}:rank{self._rank}\n")
        return {
            "rank": self._rank,
            "label": label,
            "pid": os.getpid(),
        }


class MultiFuncPartialFailureWorker(Worker):
    """Group worker whose several functions crash a fixed number of times on a
    subset of ranks before succeeding.

    Mirrors ``bench_recovery.py``'s ``multi-func`` mode for tests: dispatch the
    distinct functions fire-and-forget so many calls are inflight on one group at
    once, with only ``fail_ranks`` crashing. Per-(function, rank) crash counts
    persist in ``state_dir`` so they survive the actor relaunch each crash
    triggers. Every call's every rank must recover and succeed.
    """

    FLAKY_FUNCS = ("flaky_a", "flaky_b", "flaky_c")

    def _flaky(
        self,
        func_name: str,
        state_dir: str,
        fail_ranks: list[int],
        fail_count: int,
    ) -> dict[str, Any]:
        if self._rank not in fail_ranks:
            return {
                "func": func_name,
                "rank": self._rank,
                "failures_seen": 0,
                "status": "healthy",
            }

        state_path = Path(state_dir)
        state_path.mkdir(parents=True, exist_ok=True)
        counter_file = state_path / f"{func_name}_rank{self._rank}.txt"
        current = (
            int(counter_file.read_text(encoding="utf-8").strip() or "0")
            if counter_file.exists()
            else 0
        )
        if current < fail_count:
            counter_file.write_text(str(current + 1), encoding="utf-8")
            os._exit(1)

        return {
            "func": func_name,
            "rank": self._rank,
            "failures_seen": current,
            "status": "recovered",
        }

    def flaky_a(self, state_dir: str, fail_ranks: list[int], fail_count: int):
        return self._flaky("flaky_a", state_dir, fail_ranks, fail_count)

    def flaky_b(self, state_dir: str, fail_ranks: list[int], fail_count: int):
        return self._flaky("flaky_b", state_dir, fail_ranks, fail_count)

    def flaky_c(self, state_dir: str, fail_ranks: list[int], fail_count: int):
        return self._flaky("flaky_c", state_dir, fail_ranks, fail_count)


class SlowWorker(Worker):
    """Worker that sleeps for a configurable duration."""

    def slow_task(self, duration: float):
        time.sleep(duration)
        return {"rank": self._rank, "status": "done"}


class FlakeyCollectiveSender(Worker):
    """Sender that crashes ``fails_needed`` times per message before sending.

    Per-message crash count is tracked via a filesystem counter so the state
    survives the actor exiting.  Used by tests that exercise collective
    recovery across multiple rapid sender incarnations.
    """

    def send_message(
        self,
        dst_group_name: str,
        dst_rank: int,
        msg_idx: int,
        state_dir: str,
        fails_needed: int,
    ):
        counter_file = Path(state_dir) / f"msg_{msg_idx}_failures.txt"
        current = (
            int(counter_file.read_text(encoding="utf-8").strip() or "0")
            if counter_file.exists()
            else 0
        )
        if current < fails_needed:
            counter_file.write_text(str(current + 1), encoding="utf-8")
            os._exit(1)

        self.send(
            {
                "msg_idx": msg_idx,
                "crashes_survived": current,
                "from_rank": self._rank,
                "pid": os.getpid(),
            },
            dst_group_name,
            dst_rank,
        )
        return {
            "rank": self._rank,
            "msg_idx": msg_idx,
            "crashes_survived": current,
            "pid": os.getpid(),
        }


class CollectiveReceiver(Worker):
    """Receiver paired with ``FlakeyCollectiveSender``.  Blocks on ``recv``."""

    def recv_message(self, src_group_name: str, src_rank: int):
        payload = self.recv(src_group_name, src_rank)
        return {"rank": self._rank, "received": payload}


# ---------------------------------------------------------------------------
# Channel recovery test workers
# ---------------------------------------------------------------------------


class LoopPutWorker(Worker):
    """Puts items in a tight loop for a fixed duration."""

    def put_loop(
        self,
        channel: Channel,
        duration_s: float = 8.0,
        interval_s: float = 0.2,
    ) -> dict:
        start = time.monotonic()
        count = 0
        failures = []
        while time.monotonic() - start < duration_s:
            try:
                channel.put({"seq": count, "rank": self._rank})
                count += 1
            except Exception as exc:
                failures.append(repr(exc))
                self.log_error(f"channel put failed: {exc}")
                break
            time.sleep(interval_s)
        return {
            "rank": self._rank,
            "count": count,
            "failures": failures,
            "elapsed_s": round(time.monotonic() - start, 2),
        }

    def put_batch(self, channel: Channel, n: int, tag: str = "") -> int:
        for i in range(n):
            channel.put(f"{tag}{i}")
        return n


class LoopGetWorker(Worker):
    """Gets exactly n items from a channel, retrying until timeout."""

    def get_batch(self, channel: Channel, n: int, timeout_s: float = 15.0) -> list[Any]:
        items: list[Any] = []
        deadline = time.monotonic() + timeout_s
        while len(items) < n and time.monotonic() < deadline:
            try:
                items.append(channel.get_nowait())
            except asyncio.QueueEmpty:
                time.sleep(0.05)
            except Exception:
                time.sleep(0.1)
        return items


class CrashOncePutWorker(Worker):
    """Puts n items, crashes on first invocation, then puts n more on restart."""

    def put_crash_recover(self, channel: Channel, n: int, marker_path: str) -> dict:
        marker = Path(marker_path)
        if not marker.exists():
            for i in range(n):
                channel.put(f"pre_{i}")
            marker.write_text("crashed", encoding="utf-8")
            os._exit(1)
        for i in range(n):
            channel.put(f"post_{i}")
        return {"rank": self._rank, "status": "recovered"}


class WorkerReinitGuard(Worker):
    """Cooperative MRO guard allowing a reused Ray probe actor to re-run
    its subclass ``__init__`` without re-running :meth:`Worker.__init__`.
    """

    _probe_worker_ready: bool = False
    _probe_base_keys: frozenset[str] | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if self._probe_worker_ready:
            return
        super().__init__(*args, **kwargs)
        self._probe_worker_ready = True
        self._after_worker_init()

    def _after_worker_init(self) -> None:
        """Hook run once right after :meth:`Worker.__init__` on probe actors."""
        return None

    def _reset_probe_attrs(self) -> None:
        """Drop scenario-added attributes while preserving post-launch ``Worker`` state."""
        if self._probe_base_keys is None:
            self._probe_base_keys = frozenset(self.__dict__.keys()) | {
                "_probe_base_keys"
            }
            return
        keep = self._probe_base_keys
        for attr in list(self.__dict__.keys()):
            if attr not in keep:
                delattr(self, attr)


class CpuTorchPlatform:
    """Minimal CPU-only ``torch_platform`` substitute for CPU Ray probe actors."""

    @staticmethod
    def current_device() -> str:
        return "cpu"

    @staticmethod
    def empty_cache() -> None:
        return None

    @staticmethod
    def synchronize() -> None:
        return None

    @staticmethod
    def ipc_collect() -> None:
        return None

    @staticmethod
    def is_available() -> bool:
        return False

    @staticmethod
    def set_device(device: Any) -> None:
        del device

    @staticmethod
    def device_count() -> int:
        return 0


def make_cpu_placement_cfg(
    overrides: dict[str, Any] | DictConfig | None = None,
    *,
    min_num_envs: int = 1,
) -> DictConfig:
    """Build a minimal config whose ``component_placement`` resolves on CPU-only clusters.

    Preserves ``env.train`` / ``env.eval`` absence when the caller omits them,
    and fills only required default sub-keys when a partial block is supplied.
    """
    base = OmegaConf.create(
        {
            "cluster": {
                "num_nodes": 1,
                "component_placement": {
                    "actor,env,rollout": {
                        "node_group": "node",
                        "placement": "0",
                    }
                },
            },
            "runner": {"only_eval": False, "val_check_interval": -1},
            "actor": {"group_name": "ActorGroup", "model": {"num_action_chunks": 1}},
            "rollout": {
                "group_name": "RolloutGroup",
                "pipeline_stage_num": 1,
                "model": {"num_action_chunks": 1},
            },
            "env": {"group_name": "EnvGroup"},
            "algorithm": {"rollout_epoch": 1},
            "weight_syncer": {
                "type": "bucket",
                "bucket": {
                    "bucket_size": 1 << 20,
                    "bucket_dtype": None,
                    "bucket_device": "cpu",
                },
            },
        }
    )
    if overrides is None:
        return base
    user_cfg = (
        OmegaConf.create(OmegaConf.to_container(overrides, resolve=False))
        if OmegaConf.is_config(overrides)
        else OmegaConf.create(overrides)
    )
    cfg = OmegaConf.merge(base, user_cfg)
    if (
        OmegaConf.select(user_cfg, "env.eval", default=None) is not None
        and OmegaConf.select(user_cfg, "runner.val_check_interval", default=None)
        is None
        and not cfg.runner.get("only_eval", False)
    ):
        cfg.runner.val_check_interval = 1
    for split in ("train", "eval"):
        split_cfg = cfg.env.get(split, None)
        if split_cfg is not None and split_cfg.get("envs", None) is None:
            if split_cfg.get("total_num_envs", None) is None:
                split_cfg.total_num_envs = max(
                    int(min_num_envs), int(cfg.rollout.pipeline_stage_num)
                )
            if split_cfg.get("max_steps_per_rollout_epoch", None) is None:
                split_cfg.max_steps_per_rollout_epoch = 1
            if split_cfg.get("rollout_epoch", None) is None:
                split_cfg.rollout_epoch = 1
            if split_cfg.get("auto_reset", None) is None:
                split_cfg.auto_reset = True
            if split_cfg.get("ignore_terminations", None) is None:
                split_cfg.ignore_terminations = False
    return cfg


class _StaticWorldSizePlacement:
    """Minimal placement stub for CPU probe actors testing multi-rank layouts."""

    def __init__(self, *, env_world_size: int = 1, rollout_world_size: int = 1) -> None:
        self._sizes = {
            "env": int(env_world_size),
            "rollout": int(rollout_world_size),
            "actor": 1,
        }

    def get_world_size(self, component: str) -> int:
        return self._sizes.get(component, 1)


class SingleActorProbePool:
    """Keep at most one live CPU Ray probe actor per test module.

    Reuses the active actor while consecutive tests target the same probe
    class, and shuts down the previous actor before launching a new class so
    peak memory stays bounded on small-RAM CI and weak-CPU runners.
    """

    def __init__(self, cluster: Cluster) -> None:
        self._cluster = cluster
        self._active_key: Any = None
        self._active_wg: Any = None

    def get(
        self, probe_cls: type, *init_args: Any, key: Any = None, **init_kwargs: Any
    ):
        resolved_key = probe_cls if key is None else key
        if self._active_wg is not None and self._active_key == resolved_key:
            return self._active_wg
        self.close()
        wg = probe_cls.create_group(*init_args, **init_kwargs).launch(
            cluster=self._cluster,
            name=f"probe_{probe_cls.__name__.lower()}_{uuid.uuid4().hex[:8]}",
            placement_strategy=NodePlacementStrategy([0]),
            disable_distributed_log=True,
            failover=False,
        )
        self._active_key = resolved_key
        self._active_wg = wg
        return wg

    def run(
        self,
        probe_cls: type,
        init_args: tuple[Any, ...],
        *call_args: Any,
        **call_kwargs: Any,
    ) -> Any:
        """Run ``run_scenario`` on the pooled actor and re-raise errors cleanly."""
        wg = self.get(probe_cls, *init_args)
        status, payload = wg.run_scenario(*call_args, **call_kwargs).wait()[0]
        if status == "err":
            raise payload
        return payload

    def close(self) -> None:
        if self._active_wg is not None:
            wg = self._active_wg
            self._active_wg = None
            self._active_key = None
            wg.shutdown()


@functools.lru_cache(maxsize=1)
def make_probe_data_collector_cls():
    """Return a reusable real Ray ``DataCollector`` probe class."""
    from examples.embodiment.collect_real_data import DataCollector

    class _ProbeDataCollector(DataCollector, WorkerReinitGuard):
        _probe_env: Any = None
        _probe_replay_buffer: Any = None

        def _build_env(self, cfg):
            if self._probe_env is not None:
                self._preexisting_success = 0
                return self._probe_env
            return super()._build_env(cfg)

        def _build_replay_buffer(self, cfg):
            if self._probe_replay_buffer is not None:
                return self._probe_replay_buffer
            if self._probe_env is not None:
                return None
            return super()._build_replay_buffer(cfg)

        def __init__(self, cfg):
            from types import SimpleNamespace

            if self._probe_env is None:
                self._probe_env = SimpleNamespace(
                    action_space=SimpleNamespace(shape=(1,)),
                    close=lambda: None,
                )
            super().__init__(cfg)

        async def run_scenario(self, cfg, fn, *, env=None, replay_buffer=None):
            from types import SimpleNamespace

            orig_log_info = self.log_info
            self._reset_probe_attrs()
            self._probe_env = (
                env
                if env is not None
                else SimpleNamespace(
                    action_space=SimpleNamespace(shape=(1,)),
                    close=lambda: None,
                )
            )
            self._probe_replay_buffer = replay_buffer
            DataCollector.__init__(self, cfg)
            try:
                res = fn(self)
                if inspect.isawaitable(res):
                    return await res
                return res
            finally:
                self._reset_probe_attrs()
                self.log_info = orig_log_info
                self._probe_env = None
                self._probe_replay_buffer = None

    return _ProbeDataCollector


@functools.lru_cache(maxsize=1)
def make_probe_env_worker_cls():
    """Return a reusable real Ray ``EnvWorker`` probe class."""
    from rlinf.workers.env.env_worker import EnvWorker

    class _ProbeEnvWorker(EnvWorker, WorkerReinitGuard):
        def _after_worker_init(self) -> None:
            self.torch_platform = CpuTorchPlatform()
            self.torch_device_type = "cpu"

        async def run_scenario(
            self,
            cfg: DictConfig | None,
            fn,
            *,
            rank: int = 0,
            world_size: int = 1,
            cluster_node_rank: int = 0,
            group_name: str = "EnvGroup",
        ):
            orig_rank = self._rank
            orig_ws = self._world_size
            orig_node_rank = self._cluster_node_rank
            orig_group = self._group_name
            orig_log_info = self.log_info
            orig_log_warn = self.log_warning
            orig_log_err = self.log_error
            full_cfg = make_cpu_placement_cfg(cfg, min_num_envs=world_size)
            self._reset_probe_attrs()
            self._rank = int(rank)
            self._world_size = int(world_size)
            self._cluster_node_rank = int(cluster_node_rank)
            self._group_name = str(group_name)
            self.torch_platform = CpuTorchPlatform()
            self.torch_device_type = "cpu"
            try:
                EnvWorker.__init__(self, full_cfg)
                res = fn(self)
                if inspect.isawaitable(res):
                    res = await res
                return ("ok", res)
            except BaseException as exc:
                return ("err", exc)
            finally:
                try:
                    self._close_env_clients()
                except Exception:
                    pass
                self._reset_probe_attrs()
                self._rank = orig_rank
                self._world_size = orig_ws
                self._cluster_node_rank = orig_node_rank
                self._group_name = orig_group
                self.log_info = orig_log_info
                self.log_warning = orig_log_warn
                self.log_error = orig_log_err

    return _ProbeEnvWorker


@functools.lru_cache(maxsize=1)
def make_probe_async_env_worker_cls():
    """Return a reusable real Ray ``AsyncEnvWorker`` probe class."""
    from rlinf.workers.env.async_env_worker import AsyncEnvWorker

    class _ProbeAsyncEnvWorker(AsyncEnvWorker, WorkerReinitGuard):
        def _after_worker_init(self) -> None:
            self.torch_platform = CpuTorchPlatform()
            self.torch_device_type = "cpu"

        async def run_scenario(
            self,
            cfg: DictConfig | None,
            fn,
            *,
            rank: int = 0,
            world_size: int = 1,
            cluster_node_rank: int = 0,
        ):
            orig_rank = self._rank
            orig_ws = self._world_size
            orig_node_rank = self._cluster_node_rank
            orig_log_info = self.log_info
            full_cfg = make_cpu_placement_cfg(cfg, min_num_envs=world_size)
            self._reset_probe_attrs()
            self._rank = int(rank)
            self._world_size = int(world_size)
            self._cluster_node_rank = int(cluster_node_rank)
            self.torch_platform = CpuTorchPlatform()
            self.torch_device_type = "cpu"
            try:
                AsyncEnvWorker.__init__(self, full_cfg)
                res = fn(self)
                if inspect.isawaitable(res):
                    res = await res
                return ("ok", res)
            except BaseException as exc:
                return ("err", exc)
            finally:
                try:
                    self._close_env_clients()
                except Exception:
                    pass
                self._reset_probe_attrs()
                self._rank = orig_rank
                self._world_size = orig_ws
                self._cluster_node_rank = orig_node_rank
                self.log_info = orig_log_info

    return _ProbeAsyncEnvWorker


@functools.lru_cache(maxsize=1)
def make_probe_rollout_worker_cls():
    """Return a reusable real Ray ``MultiStepRolloutWorker`` probe class."""
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

    class _ProbeRolloutWorker(MultiStepRolloutWorker, WorkerReinitGuard):
        def _after_worker_init(self) -> None:
            self.torch_platform = CpuTorchPlatform()
            self.torch_device_type = "cpu"

        async def run_scenario(
            self,
            cfg: DictConfig | None,
            fn,
            *,
            rank: int = 0,
            world_size: int = 1,
            env_world_size: int = 1,
            rollout_world_size: int | None = None,
        ):
            orig_rank = self._rank
            orig_ws = self._world_size
            orig_log_info = self.log_info
            orig_platform = self.torch_platform
            orig_device_type = self.torch_device_type
            r_ws = world_size if rollout_world_size is None else rollout_world_size
            full_cfg = make_cpu_placement_cfg(
                cfg, min_num_envs=max(world_size, env_world_size)
            )
            self._reset_probe_attrs()
            self._rank = int(rank)
            self._world_size = int(world_size)
            self.torch_platform = CpuTorchPlatform()
            self.torch_device_type = "cpu"
            placement = _StaticWorldSizePlacement(
                env_world_size=env_world_size, rollout_world_size=r_ws
            )
            try:
                MultiStepRolloutWorker.__init__(self, full_cfg, placement=placement)
                res = fn(self)
                if inspect.isawaitable(res):
                    res = await res
                return ("ok", res)
            except BaseException as exc:
                return ("err", exc)
            finally:
                self._reset_probe_attrs()
                self._rank = orig_rank
                self._world_size = orig_ws
                self.log_info = orig_log_info
                self.torch_platform = orig_platform
                self.torch_device_type = orig_device_type

    return _ProbeRolloutWorker


@functools.lru_cache(maxsize=1)
def make_probe_async_rollout_worker_cls():
    """Return a reusable real Ray ``AsyncMultiStepRolloutWorker`` probe class."""
    from rlinf.workers.rollout.hf.async_huggingface_worker import (
        AsyncMultiStepRolloutWorker,
    )

    class _ProbeAsyncRolloutWorker(AsyncMultiStepRolloutWorker, WorkerReinitGuard):
        def _after_worker_init(self) -> None:
            self.torch_platform = CpuTorchPlatform()
            self.torch_device_type = "cpu"

        async def run_scenario(
            self,
            cfg: DictConfig | None,
            fn,
            *,
            rank: int = 0,
            world_size: int = 1,
            env_world_size: int = 1,
            rollout_world_size: int | None = None,
        ):
            orig_rank = self._rank
            orig_ws = self._world_size
            orig_log_info = self.log_info
            orig_platform = self.torch_platform
            orig_device_type = self.torch_device_type
            r_ws = world_size if rollout_world_size is None else rollout_world_size
            full_cfg = make_cpu_placement_cfg(
                cfg, min_num_envs=max(world_size, env_world_size)
            )
            self._reset_probe_attrs()
            self._rank = int(rank)
            self._world_size = int(world_size)
            self.torch_platform = CpuTorchPlatform()
            self.torch_device_type = "cpu"
            placement = _StaticWorldSizePlacement(
                env_world_size=env_world_size, rollout_world_size=r_ws
            )
            try:
                AsyncMultiStepRolloutWorker.__init__(
                    self, full_cfg, placement=placement
                )
                res = fn(self)
                if inspect.isawaitable(res):
                    res = await res
                return ("ok", res)
            except BaseException as exc:
                return ("err", exc)
            finally:
                self._reset_probe_attrs()
                self._rank = orig_rank
                self._world_size = orig_ws
                self.log_info = orig_log_info
                self.torch_platform = orig_platform
                self.torch_device_type = orig_device_type

    return _ProbeAsyncRolloutWorker


def make_fsdp_model_manager_cfg(
    overrides: dict[str, Any] | DictConfig | None = None,
) -> DictConfig:
    """Build a minimal valid ``actor`` config for ``FSDPModelManager``."""
    base = OmegaConf.create(
        {
            "model": {"precision": "fp32"},
            "fsdp_config": {
                "strategy": "fsdp",
                "sharding_strategy": "full_shard",
                "amp_autocast": {"enabled": False},
                "mixed_precision": {
                    "param_dtype": "fp32",
                    "reduce_dtype": "fp32",
                    "buffer_dtype": "fp32",
                },
                "cpu_offload": False,
                "offload_pin_memory": False,
                "use_orig_params": False,
                "backward_prefetch": "backward_pre",
                "forward_prefetch": False,
                "limit_all_gathers": True,
                "enable_gradient_accumulation": False,
                "grad_scaler": {"enabled": False},
            },
        }
    )
    if overrides is None:
        return base
    user_cfg = (
        OmegaConf.create(OmegaConf.to_container(overrides, resolve=False))
        if OmegaConf.is_config(overrides)
        else OmegaConf.create(overrides)
    )
    return OmegaConf.merge(base, user_cfg)


def make_fsdp_actor_cfg(
    overrides: dict[str, Any] | DictConfig | None = None,
    *,
    multi_agent: bool = False,
) -> DictConfig:
    """Build a minimal valid config for ``FSDPActor`` or ``MAFSDPActor``."""
    base = OmegaConf.create(
        {
            "runner": {"task_type": "reasoning"},
            "data": {"max_prompt_length": 6, "rollout_batch_size": 1},
            "rollout": {"group_name": "RolloutGroup"},
            "algorithm": {
                "calculate_entropy": False,
                "entropy_bonus": 0.0,
                "kl_beta": 0.0,
                "kl_penalty_type": "low_var_kl",
                "group_size": 1,
                "loss_agg_func": "token-mean",
                "n_minibatches": 1,
                "sampling_params": {"temperature": 1.0},
            },
            "actor": OmegaConf.merge(
                make_fsdp_model_manager_cfg(),
                OmegaConf.create(
                    {
                        "micro_batch_size": 1,
                        "model": {"encoder_seq_length": 12},
                    }
                ),
            ),
        }
    )
    if multi_agent:
        base.agentloop = OmegaConf.create({"is_dynamic_rollout_batch": True})
    if overrides is None:
        return base
    user_cfg = (
        OmegaConf.create(OmegaConf.to_container(overrides, resolve=False))
        if OmegaConf.is_config(overrides)
        else OmegaConf.create(overrides)
    )
    return OmegaConf.merge(base, user_cfg)


@contextlib.contextmanager
def local_cpu_fsdp_env(*, rank: int = 0, world_size: int = 1):
    """Provide a real 1-rank (or existing multi-rank) CPU gloo PG for FSDP init."""
    import torch.distributed as dist

    orig_local_rank = os.environ.get("LOCAL_RANK")
    orig_device_type = Worker.torch_device_type
    orig_platform = Worker.torch_platform
    created_pg = False
    os.environ["LOCAL_RANK"] = str(rank)
    Worker.torch_device_type = "cpu"
    Worker.torch_platform = CpuTorchPlatform()
    if not dist.is_initialized():
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
        created_pg = True
    try:
        effective_ws = dist.get_world_size()
        effective_rank = dist.get_rank()
        yield effective_ws, effective_rank
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()
        Worker.torch_device_type = orig_device_type
        Worker.torch_platform = orig_platform
        if orig_local_rank is None:
            os.environ.pop("LOCAL_RANK", None)
        else:
            os.environ["LOCAL_RANK"] = orig_local_rank


def build_local_fsdp_model_manager(
    cfg: dict[str, Any] | DictConfig | None = None,
    *,
    device: Any = None,
    strategy: Any = None,
    logger: Any = None,
):
    """Construct a real ``FSDPModelManager`` on a local CPU gloo process group."""
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    full_cfg = make_fsdp_model_manager_cfg(cfg)
    with local_cpu_fsdp_env() as (ws, rk):
        mgr = FSDPModelManager(full_cfg, ws, rk)
    if device is not None:
        mgr.device = device
    if strategy is not None:
        mgr._strategy = strategy
    if logger is not None:
        mgr._logger = logger
    return mgr


def _set_local_worker_attrs(actor: Any, *, rank: int, world_size: int) -> None:
    from rlinf.scheduler.hardware import AcceleratorType

    actor._rank = rank
    actor._world_size = world_size
    actor._timer_metrics = {}
    actor._stacklevel = 1
    actor._has_initialized = True
    actor._accelerator_type = AcceleratorType.NO_ACCEL
    actor.accelerator_type = AcceleratorType.NO_ACCEL
    actor.torch_device_type = "cpu"
    actor.torch_platform = CpuTorchPlatform()


def _build_local_fsdp_actor_impl(
    actor_cls: type,
    cfg: dict[str, Any] | DictConfig | None = None,
    placement: Any = None,
    cfg_fsdp: dict[str, Any] | DictConfig | None = None,
    *,
    multi_agent: bool = False,
    rank: int = 0,
    world_size: int = 1,
    logger: Any = None,
):
    from rlinf.utils.placement import PlacementMode

    full_cfg = make_fsdp_actor_cfg(cfg, multi_agent=multi_agent)
    if placement is None:
        placement = SimpleNamespace(
            is_disaggregated=False,
            has_dedicated_actor_inference=False,
            placement_mode=PlacementMode.COLLOCATED,
        )

    with local_cpu_fsdp_env(rank=rank, world_size=world_size) as (ws, rk):

        def _local_worker_init(self) -> None:
            _set_local_worker_attrs(self, rank=rk, world_size=ws)

        with patch.object(Worker, "__init__", _local_worker_init):
            actor = actor_cls(full_cfg, placement, cfg_fsdp)

    actor.torch_device_type = "cpu"
    actor.torch_platform = CpuTorchPlatform()
    actor.device = "cpu"
    if logger is not None:
        actor._logger = logger
    return actor


def init_local_fsdp_actor(
    actor: Any,
    cfg: dict[str, Any] | DictConfig | None = None,
    placement: Any = None,
    cfg_fsdp: dict[str, Any] | DictConfig | None = None,
    *,
    rank: int = 0,
    world_size: int = 1,
    logger: Any = None,
) -> None:
    """Initialize an ``FSDPActor`` subclass instance on a local CPU gloo PG."""
    from rlinf.utils.placement import PlacementMode
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

    full_cfg = make_fsdp_actor_cfg(cfg, multi_agent=False)
    if placement is None:
        placement = SimpleNamespace(
            is_disaggregated=False,
            has_dedicated_actor_inference=False,
            placement_mode=PlacementMode.COLLOCATED,
        )
    with local_cpu_fsdp_env(rank=rank, world_size=world_size) as (ws, rk):

        def _local_worker_init(self) -> None:
            _set_local_worker_attrs(self, rank=rk, world_size=ws)

        with patch.object(Worker, "__init__", _local_worker_init):
            FSDPActor.__init__(actor, full_cfg, placement, cfg_fsdp)
    if logger is not None:
        actor._logger = logger


def build_local_fsdp_actor(
    cfg: dict[str, Any] | DictConfig | None = None,
    placement: Any = None,
    cfg_fsdp: dict[str, Any] | DictConfig | None = None,
    *,
    rank: int = 0,
    world_size: int = 1,
    logger: Any = None,
):
    """Construct a real ``FSDPActor`` on a local CPU gloo process group (no Ray)."""
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

    return _build_local_fsdp_actor_impl(
        FSDPActor,
        cfg,
        placement,
        cfg_fsdp,
        multi_agent=False,
        rank=rank,
        world_size=world_size,
        logger=logger,
    )


def build_local_ma_fsdp_actor(
    cfg: dict[str, Any] | DictConfig | None = None,
    placement: Any = None,
    cfg_fsdp: dict[str, Any] | DictConfig | None = None,
    *,
    rank: int = 0,
    world_size: int = 1,
    logger: Any = None,
):
    """Construct a real ``MAFSDPActor`` on a local CPU gloo process group (no Ray)."""
    from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

    return _build_local_fsdp_actor_impl(
        MAFSDPActor,
        cfg,
        placement,
        cfg_fsdp,
        multi_agent=True,
        rank=rank,
        world_size=world_size,
        logger=logger,
    )


def make_cpu_vla_sft_cfg(
    overrides: dict[str, Any] | DictConfig | None = None,
) -> DictConfig:
    """Build a minimal valid config for a CPU Ray ``FSDPVlaSftWorker`` probe."""
    base = OmegaConf.create(
        {
            "cluster": {
                "num_nodes": 1,
                "component_placement": {
                    "actor": {"node_group": "node", "placement": "0"}
                },
            },
            "runner": {"logger": {"log_path": "/tmp/rlinf_vla_sft_probe"}},
            "actor": OmegaConf.merge(
                make_fsdp_model_manager_cfg(),
                OmegaConf.create(
                    {
                        "global_batch_size": 1,
                        "micro_batch_size": 1,
                        "seed": 0,
                        "model": {"model_type": "openpi"},
                    }
                ),
            ),
            "data": {"train_data_paths": "/tmp/probe_train", "num_workers": 0},
        }
    )
    if overrides is None:
        return base
    user_cfg = (
        OmegaConf.create(OmegaConf.to_container(overrides, resolve=False))
        if OmegaConf.is_config(overrides)
        else OmegaConf.create(overrides)
    )
    return OmegaConf.merge(base, user_cfg)


@functools.lru_cache(maxsize=1)
def make_probe_vla_sft_worker_cls():
    """Return a reusable real Ray ``FSDPVlaSftWorker`` probe class."""
    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

    class _ProbeFSDPVlaSftWorker(FSDPVlaSftWorker):
        _probe_base_keys: frozenset[str] | None = None
        _probe_build_dataloader: Any = None

        def build_dataloader(self, data_paths: Any, eval_dataset: bool = False):
            if self._probe_build_dataloader is not None:
                return self._probe_build_dataloader(self, data_paths, eval_dataset)
            return super().build_dataloader(data_paths, eval_dataset=eval_dataset)

        def __init__(self, cfg: DictConfig):
            import torch.distributed as dist

            os.environ["LOCAL_RANK"] = "0"
            Worker.torch_device_type = "cpu"
            Worker.torch_platform = CpuTorchPlatform()
            if not dist.is_initialized():
                dist.init_process_group(
                    "gloo", store=dist.HashStore(), rank=0, world_size=1
                )
            self._probe_build_dataloader = lambda _self, _p, _e: ([], None)
            try:
                FSDPVlaSftWorker.__init__(self, cfg)
            finally:
                self._probe_build_dataloader = None
                self.torch_device_type = "cpu"
                self.torch_platform = CpuTorchPlatform()

        def _reset_probe_attrs(self) -> None:
            if self._probe_base_keys is None:
                self._probe_base_keys = frozenset(self.__dict__.keys()) | {
                    "_probe_base_keys",
                    "_probe_build_dataloader",
                }
                return
            keep = self._probe_base_keys
            for attr in list(self.__dict__.keys()):
                if attr not in keep:
                    delattr(self, attr)

        async def run_scenario(
            self,
            cfg: DictConfig | None,
            fn,
            *,
            stub_dataloader: bool = True,
        ):
            import torch.distributed as dist

            self._reset_probe_attrs()
            os.environ["LOCAL_RANK"] = "0"
            Worker.torch_device_type = "cpu"
            Worker.torch_platform = CpuTorchPlatform()
            self.torch_device_type = "cpu"
            self.torch_platform = CpuTorchPlatform()
            if not dist.is_initialized():
                dist.init_process_group(
                    "gloo", store=dist.HashStore(), rank=0, world_size=1
                )
            full_cfg = make_cpu_vla_sft_cfg(cfg)
            self._probe_build_dataloader = (
                (lambda _self, _p, _e: ([], None)) if stub_dataloader else None
            )
            try:
                with patch.object(Worker, "__init__", lambda _self: None):
                    FSDPVlaSftWorker.__init__(self, full_cfg)
                self.torch_device_type = "cpu"
                self.torch_platform = CpuTorchPlatform()
                res = fn(self)
                if inspect.isawaitable(res):
                    res = await res
                return ("ok", res)
            except BaseException as exc:
                return ("err", exc)
            finally:
                self._probe_build_dataloader = None
                self._reset_probe_attrs()

    return _ProbeFSDPVlaSftWorker


class _LocalManagerProxy:
    """Thin adapter letting local ``ConnectionManager`` / ``WorkerManager``
    instances accept ``_manager_call_timeout`` kwargs from ``ClusterRendezvous``.
    """

    def __init__(self, target: Any) -> None:
        self._target = target

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._target, name)
        if not callable(attr):
            return attr

        def _wrapped(*args: Any, _manager_call_timeout: Any = None, **kwargs: Any):
            del _manager_call_timeout
            return attr(*args, **kwargs)

        return _wrapped


def make_local_rendezvous(
    *,
    cur_worker_address: Any,
    conn_manager: Any,
    worker_manager: Any,
    logger: Any = None,
):
    """Build a real ``ClusterRendezvous`` backed by local managers (no Ray)."""
    from unittest.mock import NonCallableMock

    from rlinf.scheduler.connection.rendezvous import ClusterRendezvous
    from rlinf.scheduler.manager.connection_manager import ConnectionManager
    from rlinf.utils.logging import get_logger

    cm = (
        conn_manager
        if isinstance(conn_manager, NonCallableMock)
        else _LocalManagerProxy(conn_manager)
    )
    wm = (
        worker_manager
        if isinstance(worker_manager, NonCallableMock)
        else _LocalManagerProxy(worker_manager)
    )
    cur_worker = SimpleNamespace(
        worker_address=cur_worker_address,
        manager_proxy=wm,
        _logger=logger if logger is not None else get_logger(),
    )
    with patch.object(ConnectionManager, "get_proxy", return_value=cm):
        return ClusterRendezvous(cur_worker)


def make_idle_func_result(
    worker_group: Any,
    results: dict[int, Any],
    func_name: str,
    cls_name: str,
    target_ranks: list[int],
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
    *,
    max_restarts: int = 0,
    max_func_retries: int = 0,
    failover: bool = False,
    dispatched_workers: dict[int, Any] | None = None,
    on_error: Any = None,
):
    """Build a real ``WorkerGroupFuncResult`` whose wait thread exits immediately."""
    from rlinf.scheduler.worker.worker_group import WorkerGroupFuncResult

    class _IdleWaitResult(WorkerGroupFuncResult):
        def _wait_for_results(self) -> None:
            return None

    res = _IdleWaitResult(
        worker_group=worker_group,
        results=results,
        func_name=func_name,
        cls_name=cls_name,
        target_ranks=target_ranks,
        args=args,
        kwargs={} if kwargs is None else kwargs,
        max_restarts=max_restarts,
        max_func_retries=max_func_retries,
        failover=failover,
        dispatched_workers=dispatched_workers,
        on_error=on_error,
    )
    res._wait_thread.join(timeout=5.0)
    return res


def build_local_realworld_env(
    cfg: dict[str, Any] | DictConfig | None = None,
    *,
    num_envs: int = 1,
    env_fns: Any = None,
    worker_info: Any = None,
    task_descriptions: list[str] | None = None,
):
    """Construct a real ``RealWorldEnv`` without hardware setup side effects."""
    import numpy as np

    from rlinf.envs.real.env import NoAutoResetSyncVectorEnv, RealWorldEnv

    base = OmegaConf.create(
        {
            "video_cfg": None,
            "seed": 0,
            "use_fixed_reset_state_ids": False,
            "auto_reset": True,
            "ignore_terminations": False,
            "group_size": 1,
            "main_image_key": None,
        }
    )
    if cfg is None:
        full_cfg = base
    else:
        user_cfg = (
            OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
            if OmegaConf.is_config(cfg)
            else OmegaConf.create(cfg)
        )
        full_cfg = OmegaConf.merge(base, user_cfg)

    class _LocalRealWorldEnv(RealWorldEnv):
        def _ensure_realworld_setup(self) -> None:
            return None

        def _create_env(self, env_idx: int):
            if env_fns is not None:
                return env_fns[env_idx]()
            return super()._create_env(env_idx)

        def _init_env(self) -> None:
            if env_fns is not None:
                self.env = NoAutoResetSyncVectorEnv(list(env_fns[:1]))
                if task_descriptions is not None:
                    self.task_descriptions = list(task_descriptions)
                else:
                    try:
                        self.task_descriptions = list(
                            self.env.call("get_wrapper_attr", "task_description")
                        )
                    except AttributeError:
                        self.task_descriptions = [""] * len(self.env.envs)
                return
            super()._init_env()

    env = _LocalRealWorldEnv(
        full_cfg,
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=worker_info,
    )
    if num_envs > 1:
        assert env_fns is not None and len(env_fns) == num_envs
        env.env.close()
        env.num_envs = num_envs
        env.num_group = num_envs // env.group_size
        env.env = NoAutoResetSyncVectorEnv(list(env_fns))
        if task_descriptions is not None:
            env.task_descriptions = list(task_descriptions)
        else:
            env.task_descriptions = [""] * num_envs
        env._elapsed_steps = np.zeros(num_envs, dtype=np.int32)
        env._init_metrics()
        env._init_reset_state_ids()
    return env


class _NoOpThread:
    """Thread double used by local builders to prevent background polling loops."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def start(self) -> None:
        return None

    def join(self, timeout: float | None = None) -> None:
        del timeout

    def is_alive(self) -> bool:
        return False


def build_local_node_manager(
    nodes: list[Any],
    node_groups: list[Any],
    cluster_cfg: Any = None,
    requested_num_nodes: int = 0,
):
    """Construct a real ``NodeManager`` locally without Ray or background threads."""
    import rlinf.scheduler.manager.node_manager as node_manager_mod
    from rlinf.scheduler.manager.node_manager import NodeManager

    with (
        patch.object(Cluster, "get_alive_nodes", staticmethod(lambda: [])),
        patch.object(node_manager_mod.threading, "Thread", _NoOpThread),
        patch.object(node_manager_mod.atexit, "register", lambda *a, **kw: None),
    ):
        return NodeManager(nodes, node_groups, cluster_cfg, requested_num_nodes)


def build_local_cluster(
    nodes: list[Any],
    node_groups: list[Any],
    cluster_cfg: Any = None,
    *,
    node_manager: Any = None,
):
    """Construct a real ``Cluster`` view locally without touching the global singleton."""
    import ray as ray_mod

    from rlinf.scheduler.manager.node_manager import NodeManager

    nm = (
        node_manager
        if node_manager is not None
        else build_local_node_manager(nodes, node_groups, cluster_cfg, len(nodes))
    )
    had_instance = hasattr(Cluster, "_instance")
    saved_instance = getattr(Cluster, "_instance", None)
    if had_instance:
        delattr(Cluster, "_instance")

    try:
        with (
            patch.object(ray_mod, "is_initialized", lambda: True),
            patch.object(
                NodeManager,
                "get_proxy",
                classmethod(lambda _cls, no_wait=False: nm),
            ),
        ):
            cluster = Cluster()
    finally:
        if had_instance:
            Cluster._instance = saved_instance
        elif hasattr(Cluster, "_instance"):
            delattr(Cluster, "_instance")
    return cluster


@contextlib.contextmanager
def local_worker_env(
    *,
    group_name: str = "TestWorker",
    rank: int = 0,
    world_size: int = 1,
    collective_config: Any = None,
    node_ip: str = "127.0.0.1",
    cpu_torch: bool = False,
    num_accelerators: int = 0,
):
    """Run any ``Worker`` or ``Worker`` subclass constructor locally without Ray.

    Fakes only external cluster/Ray/thread/signal boundaries so ``Worker.__init__``
    and every subclass ``__init__`` run their full initialization contract.
    """
    import sys

    import ray as ray_mod

    import rlinf.scheduler.worker.worker as worker_mod
    from rlinf.scheduler.cluster.node import NodeGroupInfo, NodeInfo
    from rlinf.scheduler.hardware import (
        Accelerator,
        AcceleratorType,
        AcceleratorUtil,
        HardwareInfo,
        HardwareResource,
    )
    from rlinf.scheduler.manager import (
        CommandManager,
        ConnectionManager,
        DeviceLockManager,
        WorkerInfo,
        WorkerManager,
    )
    from rlinf.scheduler.worker.worker import WorkerAddress

    prev_current_worker = Worker.current_worker
    prev_pid = Worker.PID
    prev_accel_type = Worker.accelerator_type
    prev_device_type = Worker.torch_device_type
    prev_platform = Worker.torch_platform
    prev_namespace = Cluster.NAMESPACE
    prev_env = {
        key: os.environ.get(key)
        for key in (
            "CLUSTER_NAMESPACE",
            "CLUSTER_NODE_RANK",
            "WORKER_NAME",
            "RANK",
            "WORLD_SIZE",
            "ISOLATE_ACCELERATOR",
            "ACCELERATOR_TYPE",
            "ACCELERATOR_MODEL",
            "LOCAL_ACCELERATOR_RANK",
            "NODE_LOCAL_RANK",
            "NODE_LOCAL_WORLD_SIZE",
            "NODE_GROUP_LABEL",
            "LOCAL_HARDWARE_RANKS",
            "MASTER_ADDR",
            "MASTER_PORT",
        )
    }

    hardware_resources = (
        [
            HardwareResource(
                type=Accelerator.HW_TYPE,
                infos=[
                    HardwareInfo(
                        type=Accelerator.HW_TYPE,
                        model=f"{AcceleratorType.NV_GPU.value}:CPU_TEST",
                    )
                    for _ in range(num_accelerators)
                ],
            )
        ]
        if num_accelerators > 0
        else []
    )
    local_node = NodeInfo(
        node_labels=[],
        node_rank=0,
        ray_id="local-test-node",
        node_ip=node_ip,
        num_cpus=max(1, num_accelerators),
        python_interpreter_path=sys.executable,
        hardware_resources=hardware_resources,
        default_env_vars={},
        env_vars={},
        alive=True,
    )
    local_group = NodeGroupInfo(
        label=NodeGroupInfo.DEFAULT_GROUP_LABEL,
        nodes=[local_node],
        hardware_type=Accelerator.HW_TYPE if num_accelerators > 0 else None,
    )
    local_cluster_cfg = SimpleNamespace(collective=collective_config)
    local_cluster = build_local_cluster(
        [local_node], [local_group], cluster_cfg=local_cluster_cfg
    )
    raw_wm = WorkerManager(start_liveness_thread=False)
    if rank != 0:
        master_addr = WorkerAddress(group_name, 0)
        raw_wm.register_worker(
            master_addr,
            WorkerInfo(
                address=master_addr,
                actor_name=master_addr.get_name(),
                rank=0,
                group_world_size=world_size,
                cluster_node_rank=0,
                accelerator_type=AcceleratorType.NO_ACCEL,
                accelerator_model="",
                accelerator_rank=-1,
                node_ip=node_ip,
                node_port=29500,
                available_accelerators=[],
                hardware_infos=[],
            ),
        )
    local_wm = _LocalManagerProxy(raw_wm)
    local_cm = _LocalManagerProxy(ConnectionManager())

    had_cluster_instance = hasattr(Cluster, "_instance")
    saved_cluster_instance = getattr(Cluster, "_instance", None)

    os.environ["CLUSTER_NAMESPACE"] = prev_namespace
    os.environ["CLUSTER_NODE_RANK"] = "0"
    os.environ["WORKER_NAME"] = f"{group_name}:{rank}"
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["ISOLATE_ACCELERATOR"] = "1"
    os.environ["ACCELERATOR_TYPE"] = str(AcceleratorType.NO_ACCEL.value)
    os.environ["ACCELERATOR_MODEL"] = ""
    os.environ["LOCAL_ACCELERATOR_RANK"] = "-1"
    os.environ["NODE_LOCAL_RANK"] = "0"
    os.environ["NODE_LOCAL_WORLD_SIZE"] = "1"
    os.environ.pop("NODE_GROUP_LABEL", None)
    os.environ.pop("LOCAL_HARDWARE_RANKS", None)

    try:
        Cluster._instance = local_cluster
        cpu_patches = (
            [
                patch.object(
                    AcceleratorUtil,
                    "get_device_type",
                    classmethod(lambda _cls, _acc: "cpu"),
                ),
                patch.object(
                    AcceleratorUtil,
                    "get_torch_platform",
                    classmethod(lambda _cls, _acc: CpuTorchPlatform()),
                ),
            ]
            if cpu_torch
            else []
        )
        with contextlib.ExitStack() as stack:
            for p in cpu_patches:
                stack.enter_context(p)
            stack.enter_context(patch.object(ray_mod, "is_initialized", lambda: True))
            stack.enter_context(
                patch.object(ray_mod, "get_actor", lambda *a, **kw: object())
            )
            stack.enter_context(
                patch.object(ray_mod.util, "get_node_ip_address", lambda: node_ip)
            )
            stack.enter_context(
                patch.object(worker_mod.signal, "signal", lambda *a, **kw: None)
            )
            stack.enter_context(
                patch.object(worker_mod.threading, "Thread", _NoOpThread)
            )
            stack.enter_context(
                patch.object(
                    DeviceLockManager,
                    "get_proxy",
                    classmethod(lambda _cls, no_wait=False: None),
                )
            )
            stack.enter_context(
                patch.object(
                    WorkerManager,
                    "get_proxy",
                    classmethod(lambda _cls, no_wait=False: local_wm),
                )
            )
            stack.enter_context(
                patch.object(
                    ConnectionManager,
                    "get_proxy",
                    classmethod(lambda _cls, no_wait=False: local_cm),
                )
            )
            stack.enter_context(
                patch.object(
                    CommandManager,
                    "get_proxy",
                    classmethod(
                        lambda _cls, no_wait=False: SimpleNamespace(
                            register_worker=lambda *a, **kw: None,
                        )
                    ),
                )
            )
            yield local_wm, local_cm
    finally:
        if had_cluster_instance:
            Cluster._instance = saved_cluster_instance
        elif hasattr(Cluster, "_instance"):
            delattr(Cluster, "_instance")
        Worker.current_worker = prev_current_worker
        Worker.PID = prev_pid
        Worker.accelerator_type = prev_accel_type
        Worker.torch_device_type = prev_device_type
        Worker.torch_platform = prev_platform
        Cluster.NAMESPACE = prev_namespace
        for key, value in prev_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def build_local_worker(
    worker_cls: type = Worker,
    *,
    group_name: str = "TestWorker",
    rank: int = 0,
    world_size: int = 1,
    worker_manager: Any = None,
    rendezvous: Any = None,
    collective_config: Any = None,
    node_ip: str = "127.0.0.1",
    unique_id: str | None = None,
    generation: int = 0,
    logger: Any = None,
):
    """Construct a real ``Worker`` locally via ``Worker.__init__`` without Ray."""
    from rlinf.scheduler.worker.worker import WorkerAddress

    with local_worker_env(
        group_name=group_name,
        rank=rank,
        world_size=world_size,
        collective_config=collective_config,
        node_ip=node_ip,
    ):
        worker = worker_cls(
            parent_address=WorkerAddress(group_name, []),
            world_size=world_size,
            rank=rank,
        )

    worker._port_lock.close()
    worker.torch_device_type = "cpu"
    worker.torch_platform = CpuTorchPlatform()
    worker._worker_manager = worker_manager
    if rendezvous is not None:
        worker._rendezvous = rendezvous
    if unique_id is not None:
        worker._unique_id = unique_id
    if generation:
        worker._generation = generation
    if logger is not None:
        worker._logger = logger
    return worker


def build_local_sft_runner(
    cfg: Any,
    *,
    actor: Any,
    metric_logger: Any = None,
):
    """Construct a real ``SFTRunner`` locally without initializing external loggers."""
    import rlinf.runners.sft_runner as sft_runner_mod
    from rlinf.runners.sft_runner import SFTRunner

    with patch.object(sft_runner_mod, "MetricLogger", lambda _cfg: metric_logger):
        return SFTRunner(cfg=cfg, actor=actor)


def build_local_async_agent_runner(
    cfg: dict[str, Any] | DictConfig | None = None,
    *,
    placement: Any = None,
    train_dataset: Any = None,
    val_dataset: Any = None,
    rollout: Any = None,
    actor: Any = None,
    agent_loop: Any = None,
    rollout_buffer: Any = None,
    metric_logger: Any = None,
    **kwargs: Any,
):
    """Construct a real ``AsyncAgentRunner`` locally without creating Ray channels."""
    import rlinf.runners.reasoning_runner as reasoning_runner_mod
    from rlinf.runners.async_agent_runner import AsyncAgentRunner

    base_cfg = OmegaConf.create(
        {
            "cluster": {},
            "runner": {
                "output_dir": "/tmp/rlinf_async_agent_test",
                "experiment_name": "test_async_agent",
                "max_epochs": 1,
                "max_steps": 1,
                "val_check_interval": -1,
                "save_interval": -1,
                "max_ckpt_to_keep": None,
            },
            "data": {
                "rollout_batch_size": 1,
                "val_rollout_batch_size": None,
                "num_workers": 0,
                "shuffle": False,
            },
            "algorithm": {
                "kl_beta": 0.0,
                "recompute_logprobs": False,
                "n_minibatches": 1,
                "group_size": 1,
            },
            "rollout": {
                "pause_mode": "sync",
            },
        }
    )
    full_cfg = OmegaConf.merge(base_cfg, cfg) if cfg is not None else base_cfg
    if placement is None:
        placement = SimpleNamespace(
            is_disaggregated=True,
            is_pipeline=False,
            rollout_num_model_instances=1,
            rollout_nnodes_per_model_instance=1,
        )
    if train_dataset is None:
        train_dataset = [{"prompt": [1]}]
    if agent_loop is None:
        agent_loop = SimpleNamespace(_workers=[None])

    with (
        patch.object(Channel, "create", staticmethod(lambda *a, **kw: None)),
        patch.object(reasoning_runner_mod, "MetricLogger", lambda _cfg: metric_logger),
    ):
        return AsyncAgentRunner(
            cfg=full_cfg,
            placement=placement,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            rollout=rollout,
            inference=None,
            actor=actor,
            reward=None,
            agent_loop=agent_loop,
            rollout_buffer=rollout_buffer,
            **kwargs,
        )


def build_local_hf_rollout_worker(
    cfg: dict[str, Any] | DictConfig | None = None,
    *,
    worker_cls: type | None = None,
    placement: Any = None,
    rank: int = 0,
    world_size: int = 1,
):
    """Construct a real ``MultiStepRolloutWorker`` (or subclass) locally without Ray."""
    import torch

    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

    cls = worker_cls or MultiStepRolloutWorker
    full_cfg = make_cpu_placement_cfg(cfg, min_num_envs=world_size)
    if placement is None:
        placement = SimpleNamespace(get_world_size=lambda _role: world_size)

    with local_worker_env(
        group_name="RolloutGroup", rank=rank, world_size=world_size, cpu_torch=True
    ):
        worker = cls(full_cfg, placement=placement)
    worker._port_lock.close()
    worker.torch_device_type = "cpu"
    worker.torch_platform = CpuTorchPlatform()
    worker.device = torch.device("cpu")
    return worker


def build_local_embodied_fsdp_actor(
    actor_cls: type | None = None,
    cfg: dict[str, Any] | DictConfig | None = None,
    *,
    rank: int = 0,
    world_size: int = 1,
    logger: Any = None,
):
    """Construct a real ``EmbodiedFSDPActor`` (or subclass) locally on CPU without Ray."""
    import torch
    import torch.distributed as dist

    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
    from rlinf.workers.actor.fsdp_prefix_off_policy_worker import (
        PrefixOffPolicyRuntime,
    )

    cls = actor_cls or EmbodiedFSDPActor
    user_cfg = (
        OmegaConf.create(
            OmegaConf.to_container(cfg, resolve=False)
            if OmegaConf.is_config(cfg)
            else cfg
        )
        if cfg is not None
        else OmegaConf.create({})
    )
    user_actor = user_cfg.get("actor", {}) or {}
    actor_mbs = int(user_actor.get("micro_batch_size", 1))
    pg_world_size = dist.get_world_size() if dist.is_initialized() else 1
    pg_rank = dist.get_rank() if dist.is_initialized() else 0
    default_gbs = int(
        user_actor.get("global_batch_size", actor_mbs * max(world_size, pg_world_size))
    )
    if default_gbs % (actor_mbs * pg_world_size) != 0:
        default_gbs = actor_mbs * pg_world_size

    is_prefix = issubclass(cls, PrefixOffPolicyRuntime)
    model_defaults: dict[str, Any] = {
        "model_type": "openpi",
        "action_dim": 1,
        "num_action_chunks": 1,
    }
    if is_prefix:
        model_defaults["actor_head"] = {"name": "fixed_std_mlp"}
        model_defaults["critic_head"] = {"name": "multi_q_mlp", "num_q_heads": 2}
    actor_defaults = make_fsdp_model_manager_cfg(
        {
            "seed": 0,
            "micro_batch_size": actor_mbs,
            "global_batch_size": default_gbs,
            "enable_offload": False,
            "fsdp_config": {"amp_autocast": {"enabled": False, "precision": "bf16"}},
            "model": model_defaults,
        }
    )
    slot_spec = "0" if pg_world_size == 1 else f"0-{pg_world_size - 1}"
    default_algo: dict[str, Any] = {
        "loss_type": "prefix_off_policy" if is_prefix else "actor_critic",
        "adv_type": "gae",
        "reward_type": "action_level",
        "group_size": 1,
        "update_epoch": 1,
    }
    if is_prefix:
        default_algo["name"] = "ac"
        default_algo["entropy_tuning"] = {"alpha_type": "fixed_alpha"}
    user_env = user_cfg.get("env", None)
    user_train_env = user_env.get("train", None) if user_env is not None else None
    user_multi_envs = (
        user_train_env.get("envs", None) if user_train_env is not None else None
    )
    env_slot_spec = (
        f"0:0-{len(user_multi_envs) - 1}"
        if user_multi_envs and len(user_multi_envs) > 1
        else "0"
    )
    base_dict: dict[str, Any] = {
        "cluster": {
            "num_nodes": 1,
            "component_placement": {
                "actor": slot_spec,
                "env": env_slot_spec,
                "rollout": "0",
            },
        },
        "runner": {"task_type": "embodied"},
        "actor": OmegaConf.to_container(actor_defaults, resolve=False),
        "rollout": {
            "group_name": "RolloutGroup",
            "rollout_backend": "huggingface",
            "pipeline_stage_num": 1,
            "model": {"model_type": "openpi"},
        },
        "env": {"group_name": "EnvGroup"},
        "algorithm": default_algo,
        "weight_syncer": {
            "type": "bucket",
            "bucket": {
                "bucket_size": 16 * 1024 * 1024,
                "bucket_dtype": None,
                "bucket_device": "cpu",
            },
        },
    }
    if user_train_env is None:
        base_dict["env"]["train"] = {
            "env_type": "maniskill",
            "total_num_envs": 1,
            "rollout_epoch": 1,
            "max_steps_per_rollout_epoch": 1,
            "max_episode_steps": 1,
            "auto_reset": False,
            "ignore_terminations": False,
        }
    full_cfg = OmegaConf.merge(OmegaConf.create(base_dict), user_cfg)

    with contextlib.ExitStack() as stack:
        if not dist.is_initialized():
            stack.enter_context(local_cpu_fsdp_env(rank=0, world_size=1))
        stack.enter_context(
            local_worker_env(
                group_name="ActorGroup",
                rank=pg_rank,
                world_size=pg_world_size,
                cpu_torch=True,
                num_accelerators=max(1, pg_world_size),
            )
        )
        actor = cls(full_cfg)

    actor._port_lock.close()
    actor.device = torch.device("cpu")
    actor.torch_device_type = "cpu"
    actor.torch_platform = CpuTorchPlatform()
    if world_size != pg_world_size or rank != pg_rank:
        actor._rank = rank
        actor._world_size = world_size
        actor._actor_world_size = world_size
    if logger is not None:
        actor._logger = logger
    return actor


def build_local_embodied_runner(
    runner_cls: type,
    cfg: Any,
    *,
    actor: Any = None,
    rollout: Any = None,
    env: Any = None,
    reward: Any = None,
    critic: Any = None,
    session_server: Any = None,
    session_router: Any = None,
    metric_logger: Any = None,
    logger: Any = None,
):
    """Construct a real embodied runner locally without creating Ray channels or log threads."""
    import rlinf.runners.embodied_eval_runner as eval_runner_mod
    import rlinf.runners.embodied_runner as runner_mod
    import rlinf.runners.offline_runner as offline_runner_mod

    params = inspect.signature(runner_cls.__init__).parameters
    kwargs: dict[str, Any] = {}
    candidates = {
        "actor": actor,
        "rollout": rollout,
        "env": env,
        "reward": reward,
        "critic": critic,
        "session_server": session_server,
        "session_router": session_router,
    }
    for name, value in candidates.items():
        if name in params:
            kwargs[name] = value

    class _NoOpThread:
        def __init__(self, *args: Any, **kw: Any) -> None:
            del args, kw

        def start(self) -> None:
            return None

        def join(self, timeout: float | None = None) -> None:
            del timeout

    with (
        patch.object(Channel, "create", staticmethod(lambda *a, **kw: None)),
        patch.object(runner_mod, "MetricLogger", lambda _cfg: metric_logger),
        patch.object(eval_runner_mod, "MetricLogger", lambda _cfg: metric_logger),
        patch.object(offline_runner_mod, "MetricLogger", lambda _cfg: metric_logger),
        patch.object(runner_mod.threading, "Thread", _NoOpThread),
    ):
        runner = runner_cls(cfg, **kwargs)

    if hasattr(runner, "log_thread"):
        runner.log_thread = None
        runner._log_stopped = True
    if logger is not None:
        runner.logger = logger
    return runner


def reinit_probe_worker(worker_cls: type, worker: Any, *args: Any, **kwargs: Any):
    """Re-run ``worker_cls.__init__`` on a live probe actor without re-running ``Worker.__init__``."""
    with patch.object(Worker, "__init__", lambda _self: None):
        worker_cls.__init__(worker, *args, **kwargs)
