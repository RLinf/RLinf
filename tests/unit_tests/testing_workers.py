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
import functools
import inspect
import os
import time
import uuid
from pathlib import Path
from typing import Any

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
