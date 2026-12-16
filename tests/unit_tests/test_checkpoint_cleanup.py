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

import fcntl
import os
import shutil
import threading
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch import nn

from rlinf.utils.runner_utils import (
    CheckpointManager,
    cleanup_old_checkpoints,
    is_temporary_checkpoint,
)


def _make_step_dir(ckpt_root: Path, step: int) -> Path:
    step_dir = ckpt_root / f"global_step_{step}"
    (step_dir / "actor").mkdir(parents=True, exist_ok=True)
    (step_dir / "actor" / "weights.bin").write_bytes(b"ckpt")
    return step_dir


@pytest.mark.parametrize("limit", [None, 0, -1])
def test_cleanup_disabled_when_none_or_non_positive(tmp_path: Path, limit):
    for step in (2, 4, 6):
        _make_step_dir(tmp_path, step)

    deleted = cleanup_old_checkpoints(str(tmp_path), limit)
    assert deleted == []
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "global_step_2",
        "global_step_4",
        "global_step_6",
    ]


def test_cleanup_keeps_latest_by_numeric_step_order(tmp_path: Path):
    # Ensure numeric sorting (10 > 2, 100 > 20), not lexicographic order.
    for step in (2, 10, 20, 100):
        _make_step_dir(tmp_path, step)

    deleted = cleanup_old_checkpoints(str(tmp_path), max_ckpt_to_keep=2)
    assert sorted(os.path.basename(p) for p in deleted) == [
        "global_step_10",
        "global_step_2",
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "global_step_100",
        "global_step_20",
    ]


def test_cleanup_ignores_non_step_entries(tmp_path: Path):
    for step in (2, 4, 6):
        _make_step_dir(tmp_path, step)
    best_dir = tmp_path / "best_model"
    best_dir.mkdir()
    (best_dir / "actor.pt").write_bytes(b"best")
    note_file = tmp_path / "global_step_1"
    note_file.write_text("not a directory")
    other_dir = tmp_path / "global_step_abc"
    other_dir.mkdir()

    deleted = cleanup_old_checkpoints(str(tmp_path), max_ckpt_to_keep=1)
    assert sorted(os.path.basename(p) for p in deleted) == [
        "global_step_2",
        "global_step_4",
    ]
    assert best_dir.is_dir()
    assert note_file.is_file()
    assert other_dir.is_dir()
    assert (tmp_path / "global_step_6").is_dir()


def test_cleanup_preserves_protected_keep_steps(tmp_path: Path):
    for step in (2, 4, 6, 8):
        _make_step_dir(tmp_path, step)

    # Protect step 4 (e.g., resumed from step 2 and just saved step 4).
    deleted = cleanup_old_checkpoints(str(tmp_path), max_ckpt_to_keep=2, keep_steps={4})
    assert sorted(os.path.basename(p) for p in deleted) == [
        "global_step_2",
        "global_step_6",
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "global_step_4",
        "global_step_8",
    ]


def test_cleanup_missing_directory_is_noop(tmp_path: Path):
    missing = tmp_path / "does_not_exist"
    assert cleanup_old_checkpoints(str(missing), max_ckpt_to_keep=2) == []


def test_sft_runner_save_checkpoint_preserves_best_model_and_prunes(tmp_path: Path):
    from rlinf.runners.sft_runner import SFTRunner

    runner = SFTRunner.__new__(SFTRunner)
    runner.early_stop = None
    runner._checkpoint_manager = CheckpointManager(max_ckpt_to_keep=2)
    runner.cfg = OmegaConf.create(
        {
            "runner": {
                "logger": {
                    "log_path": str(tmp_path),
                    "experiment_name": "sft_exp",
                },
                "max_ckpt_to_keep": 2,
            }
        }
    )

    def _fake_actor_save(path: str, step: int, is_temporary: bool = False):
        os.makedirs(path, exist_ok=True)
        Path(path, f"step_{step}.pt").write_bytes(b"ok")
        handle = MagicMock()
        handle.wait.return_value = [False]
        return handle

    runner.actor = MagicMock()
    runner.actor.save_checkpoint.side_effect = _fake_actor_save

    ckpt_root = tmp_path / "sft_exp" / "checkpoints"
    runner.global_step = 10
    runner._save_checkpoint(is_best=True)

    for step in (10, 20, 30):
        runner.global_step = step
        runner._save_checkpoint(is_best=False)

    assert sorted(p.name for p in ckpt_root.iterdir()) == [
        "best_model",
        "global_step_20",
        "global_step_30",
    ]


@pytest.mark.parametrize("bad_value", [True, False, "2", 2.5])
def test_validate_cfg_rejects_invalid_max_ckpt_to_keep(bad_value):
    pytest.importorskip("scipy")
    from rlinf.config import validate_cfg

    cfg = OmegaConf.create(
        {
            "runner": {"max_ckpt_to_keep": bad_value},
            "cluster": {},
        }
    )
    with pytest.raises(ValueError, match="runner.max_ckpt_to_keep"):
        validate_cfg(cfg)


def test_async_agent_runner_save_checkpoint_prunes_only_after_success(tmp_path: Path):
    pytest.importorskip("pandas")
    from rlinf.runners.async_agent_runner import AsyncAgentRunner

    runner = AsyncAgentRunner.__new__(AsyncAgentRunner)
    runner.critic = None
    runner._checkpoint_manager = CheckpointManager(max_ckpt_to_keep=2)
    runner.cfg = OmegaConf.create(
        {
            "runner": {
                "output_dir": str(tmp_path),
                "experiment_name": "exp",
                "max_ckpt_to_keep": 2,
            }
        }
    )

    def _fake_actor_save(path: str, step: int, is_temporary: bool = False):
        os.makedirs(path, exist_ok=True)
        handle = MagicMock()
        handle.wait.return_value = [False]
        return handle

    def _fake_buffer_save(path: str):
        os.makedirs(path, exist_ok=True)
        Path(path, "data.pt").write_bytes(b"ok")
        handle = MagicMock()
        handle.wait.return_value = None
        return handle

    runner.actor = MagicMock()
    runner.actor.save_checkpoint.side_effect = _fake_actor_save
    runner.rollout_buffer = MagicMock()
    runner.rollout_buffer.save_checkpoint.side_effect = _fake_buffer_save

    ckpt_root = tmp_path / "exp" / "checkpoints"
    for step in (2, 4, 6):
        runner.global_steps = step
        runner._save_checkpoint()

    assert sorted(p.name for p in ckpt_root.iterdir()) == [
        "global_step_4",
        "global_step_6",
    ]

    # If saving fails before completion, existing checkpoints must stay intact.
    def _failing_buffer_save(path: str):
        handle = MagicMock()
        handle.wait.side_effect = RuntimeError("disk full")
        return handle

    runner.rollout_buffer.save_checkpoint.side_effect = _failing_buffer_save
    runner.global_steps = 8
    with pytest.raises(RuntimeError, match="disk full"):
        runner._save_checkpoint()

    assert (ckpt_root / "global_step_4").is_dir()
    assert (ckpt_root / "global_step_6").is_dir()


def test_reasoning_runner_saves_cursor_before_async_commit_and_pruning(tmp_path: Path):
    pytest.importorskip("pandas")
    from rlinf.runners.reasoning_runner import ReasoningRunner

    runner = ReasoningRunner.__new__(ReasoningRunner)
    runner.critic = None
    runner._checkpoint_manager = CheckpointManager(max_ckpt_to_keep=1)
    runner.cfg = OmegaConf.create(
        {
            "runner": {
                "output_dir": str(tmp_path),
                "experiment_name": "exp",
                "max_ckpt_to_keep": 1,
            },
        }
    )

    class _FakeDataloader:
        def state_dict(self):
            return {"step": runner.global_steps}

    runner.train_dataloader = _FakeDataloader()

    ckpt_root = tmp_path / "exp" / "checkpoints"
    old_ckpt = ckpt_root / "global_step_2"
    (old_ckpt / "actor").mkdir(parents=True)
    (old_ckpt / "data").mkdir(parents=True)
    (old_ckpt / "data" / "data.pt").write_bytes(b"old")

    poll_state = {"results": [False, True]}

    def _fake_actor_save(path: str, step: int, is_temporary: bool = False):
        os.makedirs(path, exist_ok=True)
        handle = MagicMock()
        handle.wait.return_value = [True, True]
        return handle

    def _fake_poll():
        handle = MagicMock()
        handle.wait.return_value = list(poll_state["results"])
        return handle

    runner.actor = MagicMock()
    runner.actor.save_checkpoint.side_effect = _fake_actor_save
    runner.actor.poll_checkpoint.side_effect = _fake_poll

    runner.global_steps = 4
    runner._save_checkpoint()

    step4 = ckpt_root / "global_step_4"
    data_path = step4 / "data" / "data.pt"
    assert torch.load(data_path, weights_only=True) == {"step": 4}
    assert (step4 / ".in_progress").is_file()
    assert not runner._is_complete_checkpoint(str(step4))
    assert old_ckpt.is_dir()

    # Steps without a save must still poll all outstanding writes.
    runner.global_steps = 5
    runner._maybe_save_checkpoint(save_model=False)
    assert not (ckpt_root / "global_step_5").exists()
    assert not runner._is_complete_checkpoint(str(step4))
    assert old_ckpt.is_dir()

    # Commit the original cursor even though training has advanced.
    poll_state["results"] = [True, True]
    runner.global_steps = 6
    runner._maybe_save_checkpoint(save_model=False)
    assert not (ckpt_root / "global_step_6").exists()
    assert torch.load(data_path, weights_only=True) == {"step": 4}
    assert not (step4 / ".in_progress").exists()
    assert runner._is_complete_checkpoint(str(step4))
    assert not old_ckpt.exists()


@pytest.mark.parametrize(
    "collocated, async_workers",
    [
        (True, ()),
        (True, ("actor",)),
        (False, ("critic",)),
        (True, ("actor", "critic")),
    ],
)
def test_reasoning_checkpoint_hands_off_actor_devices(
    tmp_path, collocated, async_workers
):
    pytest.importorskip("pandas")
    from rlinf.runners.reasoning_runner import ReasoningRunner

    events = []
    finished = []

    class RemoteWorker:
        def __init__(self, name):
            self.name = name

        def save_checkpoint(self, path, step, is_temporary):
            assert Path(path).name == self.name
            events.append(f"save {self.name}")

            def wait():
                events.append(f"captured {self.name}")
                return [self.name in async_workers]

            return SimpleNamespace(wait=wait)

        def offload_weight_and_optimizer(self):
            return SimpleNamespace(wait=lambda: events.append(f"offloaded {self.name}"))

        def wait_checkpoint(self):
            return SimpleNamespace(wait=lambda: finished.append(self.name))

    runner = ReasoningRunner.__new__(ReasoningRunner)
    runner.cfg = OmegaConf.create(
        {"runner": {"output_dir": str(tmp_path), "experiment_name": "exp"}}
    )
    runner._checkpoint_manager = CheckpointManager()
    runner.component_placement = SimpleNamespace(is_collocated=collocated)
    runner.actor, runner.critic = RemoteWorker("actor"), RemoteWorker("critic")
    runner.train_dataloader = SimpleNamespace(state_dict=lambda: {"step": 4})
    runner.global_steps = 4
    runner._save_checkpoint()

    expected = ["save actor", "captured actor"]
    if collocated:
        expected.append("offloaded actor")
    expected.extend(["save critic", "captured critic"])
    assert events == expected
    assert not finished
    path = tmp_path / "exp" / "checkpoints" / "global_step_4"
    assert runner._is_complete_checkpoint(str(path)) == (not async_workers)
    runner._checkpoint_manager.wait()
    assert sorted(finished) == sorted(async_workers)
    assert runner._is_complete_checkpoint(str(path))


def test_async_agent_runner_async_save_finalizes_previous_before_next(tmp_path: Path):
    pytest.importorskip("pandas")
    from rlinf.runners.async_agent_runner import AsyncAgentRunner

    runner = AsyncAgentRunner.__new__(AsyncAgentRunner)
    runner.critic = None
    runner._checkpoint_manager = CheckpointManager(max_ckpt_to_keep=1)
    runner.cfg = OmegaConf.create(
        {
            "runner": {
                "output_dir": str(tmp_path),
                "experiment_name": "exp",
                "max_ckpt_to_keep": 1,
            },
        }
    )

    def _fake_actor_save(path: str, step: int, is_temporary: bool = False):
        os.makedirs(path, exist_ok=True)
        handle = MagicMock()
        handle.wait.return_value = [True]
        return handle

    def _fake_wait():
        handle = MagicMock()
        handle.wait.return_value = [None]
        return handle

    def _fake_buffer_save(path: str):
        os.makedirs(path, exist_ok=True)
        Path(path, "data.pt").write_bytes(b"ok")
        handle = MagicMock()
        handle.wait.return_value = None
        return handle

    runner.actor = MagicMock()
    runner.actor.save_checkpoint.side_effect = _fake_actor_save
    runner.actor.wait_checkpoint.side_effect = _fake_wait
    runner.actor.close_checkpoint.side_effect = _fake_wait
    runner.rollout_buffer = MagicMock()
    runner.rollout_buffer.save_checkpoint.side_effect = _fake_buffer_save

    ckpt_root = tmp_path / "exp" / "checkpoints"

    runner.global_steps = 2
    runner._save_checkpoint()
    step2 = ckpt_root / "global_step_2"
    assert (step2 / "data" / "data.pt").is_file()
    assert not runner._is_complete_checkpoint(str(step2))

    # Starting step 4 finalizes step 2 first and leaves step 4 pending.
    runner.global_steps = 4
    runner._save_checkpoint()
    step4 = ckpt_root / "global_step_4"
    assert runner._is_complete_checkpoint(str(step2))
    assert (step4 / "data" / "data.pt").is_file()
    assert not runner._is_complete_checkpoint(str(step4))

    # Finalizing on exit publishes step 4 and prunes step 2.
    runner._checkpoint_manager.close()
    assert sorted(p.name for p in ckpt_root.iterdir()) == ["global_step_4"]
    assert runner._is_complete_checkpoint(str(step4))


@pytest.mark.parametrize("results", [None, [], [True, None], False])
def test_incomplete_worker_submission_cannot_publish(tmp_path, results):
    manager = CheckpointManager()
    path = tmp_path / "global_step_1"
    with pytest.raises(RuntimeError, match="Expected"):
        with manager.begin_save(str(path), step=1) as checkpoint:
            if results is not None:
                worker = MagicMock()
                worker.save_checkpoint.return_value.wait.return_value = results
                checkpoint.save_worker(worker, "actor")
    manager.close()
    assert (path / ".in_progress").exists()


def test_checkpoint_manager_close_terminates_worker_after_poll_completed(
    tmp_path: Path,
):
    manager = CheckpointManager(max_ckpt_to_keep=2)
    worker = MagicMock()
    poll_handle = MagicMock()
    poll_handle.wait.return_value = [True]
    worker.poll_checkpoint.return_value = poll_handle

    worker.save_checkpoint.return_value.wait.return_value = [True]
    path = tmp_path / "global_step_1"
    with manager.begin_save(str(path), step=1) as checkpoint:
        checkpoint.save_worker(worker, "actor")
    assert (path / ".in_progress").is_file()
    assert manager.has_pending
    assert manager.poll() is True
    assert not (path / ".in_progress").exists()
    assert not manager.has_pending

    # Even after poll() cleared _pending, close() must still terminate the worker queue.
    manager.close()
    worker.close_checkpoint.assert_called_once_with()

    # Repeated close() is a no-op.
    manager.close()
    worker.close_checkpoint.assert_called_once()


def test_validate_megatron_cfg_async_save_and_dist_ckpt_defaults(monkeypatch):
    mcore = pytest.importorskip("megatron.core")
    from rlinf.config import validate_megatron_cfg

    def _base_cfg(**megatron_overrides):
        megatron_cfg = {
            "use_hf_ckpt": True,
            **megatron_overrides,
        }
        return OmegaConf.create(
            {
                "model": {
                    "precision": "bf16",
                    "activation": "swiglu",
                    "normalization": "rmsnorm",
                    "moe_token_dispatcher_type": "alltoall",
                },
                "optim": {"lr": 1e-5},
                "lr_sched": {"lr_decay_style": "constant"},
                "megatron": megatron_cfg,
            }
        )

    sync_cfg = validate_megatron_cfg(_base_cfg())
    assert sync_cfg.megatron.use_dist_ckpt is False
    assert sync_cfg.megatron.ckpt_format == "torch"
    assert sync_cfg.megatron.async_strategy == "mcore"
    assert sync_cfg.megatron.non_persistent_ckpt_type is None
    assert sync_cfg.megatron.ckpt_fully_parallel_save_process_group == "dp"
    assert sync_cfg.megatron.dist_ckpt_strictness == "assume_ok_unexpected"
    assert sync_cfg.megatron.save_hf_ckpt is True

    for async_save in (False, True):
        dist_cfg = validate_megatron_cfg(
            _base_cfg(use_dist_ckpt=True, async_save=async_save)
        )
        assert dist_cfg.megatron.ckpt_format == "torch_dist"
        assert dist_cfg.megatron.save_hf_ckpt is True
        assert dist_cfg.megatron.async_strategy == "mcore"

        with pytest.raises(AssertionError, match="async_strategy.*mcore.*nvrx"):
            validate_megatron_cfg(
                _base_cfg(
                    use_dist_ckpt=True,
                    ckpt_format="torch_dist",
                    async_save=async_save,
                    async_strategy="nvrx",
                )
            )

        for ckpt_format in ("torch", "torch_dcp", "fsdp_dtensor"):
            with pytest.raises(
                AssertionError, match="megatron.ckpt_format='torch_dist'"
            ):
                validate_megatron_cfg(
                    _base_cfg(
                        use_dist_ckpt=True,
                        ckpt_format=ckpt_format,
                        async_save=async_save,
                    )
                )

    no_hf_cfg = validate_megatron_cfg(
        _base_cfg(
            use_dist_ckpt=True,
            ckpt_format="torch_dist",
            async_save=True,
            save_hf_ckpt=False,
        )
    )
    assert no_hf_cfg.megatron.save_hf_ckpt is False

    with pytest.raises(AssertionError, match="megatron.async_save requires"):
        validate_megatron_cfg(_base_cfg(async_save=True))

    with pytest.raises(AssertionError, match="megatron.ckpt_format='torch'"):
        validate_megatron_cfg(_base_cfg(ckpt_format="torch_dist"))

    with pytest.raises(AssertionError, match="megatron.async_strategy"):
        validate_megatron_cfg(_base_cfg(async_strategy="invalid"))

    with pytest.raises(AssertionError, match="non_persistent_ckpt_type.*local"):
        validate_megatron_cfg(_base_cfg(non_persistent_ckpt_type="local"))

    global_cfg = validate_megatron_cfg(_base_cfg(non_persistent_ckpt_type="global"))
    assert global_cfg.megatron.non_persistent_ckpt_type == "global"

    parallel = {
        "use_dist_ckpt": True,
        "ckpt_fully_parallel_save": True,
        "ckpt_fully_parallel_save_process_group": "ep_dp",
    }
    monkeypatch.setattr(mcore, "__version__", "0.13.0")
    with pytest.raises(AssertionError, match="ep_dp.*0.17"):
        validate_megatron_cfg(_base_cfg(**parallel))
    validate_megatron_cfg(_base_cfg(use_dist_ckpt=True, ckpt_fully_parallel_save=True))
    monkeypatch.setattr(mcore, "__version__", "0.18.3")
    validate_megatron_cfg(_base_cfg(**parallel))


def test_megatron_preprocess_common_state_dict_converts_dictconfig():
    pytest.importorskip("megatron.training")
    from megatron.training.training import preprocess_common_state_dict

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        _preprocess_common_state_dict,
    )

    common = {
        "args": OmegaConf.create(
            {"use_distributed_optimizer": True, "rank": 0, "local_rank": 0}
        ),
        "optimizer": {"optimizer": {}, "param_state": {}},
    }
    processed = _preprocess_common_state_dict(common)
    assert processed["args"]["use_distributed_optimizer"] is True
    assert "rank" not in processed["args"]
    # Megatron versions differ in how they normalize empty optimizer state.
    native = preprocess_common_state_dict(
        {**common, "args": SimpleNamespace(**common["args"])}
    )
    assert processed == native


@pytest.mark.parametrize("bad_value", [1, "false"])
def test_validate_cfg_rejects_invalid_enable_per_step_save(bad_value):
    pytest.importorskip("scipy")
    from rlinf.config import validate_cfg

    cfg = OmegaConf.create(
        {
            "runner": {"enable_per_step_save": bad_value},
            "cluster": {},
        }
    )
    with pytest.raises(ValueError, match="runner.enable_per_step_save"):
        validate_cfg(cfg)


def test_per_step_temporary_save_replaces_old_temp_and_preserves_permanent(
    tmp_path: Path,
):
    pytest.importorskip("pandas")
    from rlinf.runners.reasoning_runner import ReasoningRunner

    runner = ReasoningRunner.__new__(ReasoningRunner)
    runner.critic = None
    runner._checkpoint_manager = CheckpointManager(max_ckpt_to_keep=1)
    runner.cfg = OmegaConf.create(
        {
            "runner": {
                "output_dir": str(tmp_path),
                "experiment_name": "exp",
                "max_ckpt_to_keep": 1,
                "enable_per_step_save": True,
            }
        }
    )

    class _FakeDataloader:
        def state_dict(self):
            return {"step": runner.global_steps}

    runner.train_dataloader = _FakeDataloader()

    recorded_flags: list[tuple[int, bool]] = []

    def _fake_actor_save(path: str, step: int, is_temporary: bool = False):
        os.makedirs(path, exist_ok=True)
        recorded_flags.append((step, is_temporary))
        handle = MagicMock()
        handle.wait.return_value = [False]
        return handle

    runner.actor = MagicMock()
    runner.actor.save_checkpoint.side_effect = _fake_actor_save

    ckpt_root = tmp_path / "exp" / "checkpoints"

    # Steps 1, 2: temporary; step 3: permanent; steps 4, 5: temporary; step 6: permanent
    expected_dirs = {
        1: ["global_step_1"],
        2: ["global_step_2"],
        3: ["global_step_3"],
        4: ["global_step_3", "global_step_4"],
        5: ["global_step_3", "global_step_5"],
        6: ["global_step_6"],
    }
    for step in range(1, 7):
        runner.global_steps = step
        runner._maybe_save_checkpoint(save_model=(step % 3 == 0))
        assert sorted(p.name for p in ckpt_root.iterdir()) == expected_dirs[step]

    assert recorded_flags == [
        (1, True),
        (2, True),
        (3, False),
        (4, True),
        (5, True),
        (6, False),
    ]
    assert not is_temporary_checkpoint(str(ckpt_root / "global_step_6"))


def test_async_per_step_save_deletes_previous_temp_only_after_new_completes(
    tmp_path: Path,
):
    pytest.importorskip("pandas")
    from rlinf.runners.reasoning_runner import ReasoningRunner

    runner = ReasoningRunner.__new__(ReasoningRunner)
    runner.critic = None
    runner._checkpoint_manager = CheckpointManager(max_ckpt_to_keep=2)
    runner.cfg = OmegaConf.create(
        {
            "runner": {
                "output_dir": str(tmp_path),
                "experiment_name": "exp",
                "max_ckpt_to_keep": 2,
                "enable_per_step_save": True,
            },
        }
    )

    class _FakeDataloader:
        def state_dict(self):
            return {"step": runner.global_steps}

    runner.train_dataloader = _FakeDataloader()

    poll_ready = {"ready": True}

    def _fake_actor_save(path: str, step: int, is_temporary: bool = False):
        os.makedirs(path, exist_ok=True)
        handle = MagicMock()
        handle.wait.return_value = [True]
        return handle

    def _fake_poll():
        handle = MagicMock()
        handle.wait.return_value = [poll_ready["ready"]]
        return handle

    def _fake_wait():
        handle = MagicMock()
        handle.wait.return_value = [None]
        return handle

    runner.actor = MagicMock()
    runner.actor.save_checkpoint.side_effect = _fake_actor_save
    runner.actor.poll_checkpoint.side_effect = _fake_poll
    runner.actor.wait_checkpoint.side_effect = _fake_wait
    runner.actor.close_checkpoint.side_effect = _fake_wait

    ckpt_root = tmp_path / "exp" / "checkpoints"

    # Step 1 temporary completes.
    runner.global_steps = 1
    runner._maybe_save_checkpoint(save_model=False)
    runner._checkpoint_manager.poll()
    assert sorted(p.name for p in ckpt_root.iterdir()) == ["global_step_1"]
    assert runner._is_complete_checkpoint(str(ckpt_root / "global_step_1"))
    assert is_temporary_checkpoint(str(ckpt_root / "global_step_1"))

    # Step 2 temporary starts asynchronously; step 1 must remain until step 2 finishes.
    poll_ready["ready"] = False
    runner.global_steps = 2
    runner._maybe_save_checkpoint(save_model=False)
    runner._checkpoint_manager.poll()
    assert sorted(p.name for p in ckpt_root.iterdir()) == [
        "global_step_1",
        "global_step_2",
    ]
    assert not runner._is_complete_checkpoint(str(ckpt_root / "global_step_2"))

    # Once step 2 finishes, step 1 temporary is removed.
    poll_ready["ready"] = True
    runner._checkpoint_manager.poll()
    assert sorted(p.name for p in ckpt_root.glob("global_step_*")) == ["global_step_2"]
    assert runner._is_complete_checkpoint(str(ckpt_root / "global_step_2"))

    # Step 3 permanent starts asynchronously; step 2 stays until step 3 finishes.
    poll_ready["ready"] = False
    runner.global_steps = 3
    runner._maybe_save_checkpoint(save_model=True)
    runner._checkpoint_manager.poll()
    assert sorted(p.name for p in ckpt_root.glob("global_step_*")) == [
        "global_step_2",
        "global_step_3",
    ]

    # Step 3 finishes -> step 2 temporary is removed, step 3 permanent remains.
    poll_ready["ready"] = True
    runner._checkpoint_manager.poll()
    runner._checkpoint_manager.close()
    assert sorted(p.name for p in ckpt_root.iterdir()) == ["global_step_3"]
    assert runner._is_complete_checkpoint(str(ckpt_root / "global_step_3"))
    assert not is_temporary_checkpoint(str(ckpt_root / "global_step_3"))


@pytest.mark.parametrize("temporary, finish", [(True, "abort"), (False, "close")])
def test_async_cleanup_isolates_reused_step_and_drains(
    tmp_path: Path, monkeypatch, temporary: bool, finish: str
):
    from rlinf.utils.runner_utils import mark_temporary_checkpoint

    manager = CheckpointManager(max_ckpt_to_keep=1)
    old = _make_step_dir(tmp_path, 1)
    mark_temporary_checkpoint(str(old), temporary)
    current = tmp_path / "global_step_2"
    worker = MagicMock()
    worker.save_checkpoint.return_value.wait.return_value = [True]
    worker.poll_checkpoint.return_value.wait.return_value = [True]
    started, release, removed = threading.Event(), threading.Event(), threading.Event()
    original = shutil.rmtree

    def slow_delete(path):
        started.set()
        if release.wait(timeout=10):
            original(path)
            removed.set()

    monkeypatch.setattr(shutil, "rmtree", slow_delete)
    try:
        with manager.begin_save(str(current), step=2, is_temporary=temporary) as save:
            save.save_worker(worker, "actor")
        assert old.exists() and not started.is_set()
        assert manager.poll()
        assert started.wait(timeout=5)
        assert not old.exists()
        assert not (current / ".in_progress").exists()
        with manager.begin_save(str(old), step=1, prune=False) as save:
            save.save_worker(worker, "actor")
            (old / "actor" / "weights.bin").write_bytes(b"new")
        assert not removed.is_set()
    finally:
        release.set()
        getattr(manager, finish)()

    assert removed.is_set()
    assert (old / "actor" / "weights.bin").read_bytes() == b"new"
    assert (old / ".in_progress").exists() == (finish == "abort")
    assert sorted(tmp_path.iterdir()) == [old, current]
    manager.close()


@pytest.mark.parametrize("failure", ["rename", "start"])
def test_async_cleanup_failure_preserves_published_checkpoint(
    tmp_path: Path, monkeypatch, failure: str
):
    manager = CheckpointManager(max_ckpt_to_keep=1)
    worker = MagicMock()
    worker.save_checkpoint.return_value.wait.return_value = [True]
    old = _make_step_dir(tmp_path, 1)
    current = tmp_path / "global_step_2"
    with manager.begin_save(str(current), step=2) as save:
        save.save_worker(worker, "actor")

    def fail(*args):
        if failure == "rename":
            raise OSError("rename denied")
        raise RuntimeError("thread limit reached")

    with monkeypatch.context() as patch:
        if failure == "rename":
            patch.setattr(os, "rename", fail)
        else:
            patch.setattr(threading.Thread, "start", fail)
        manager.close()

    assert current.is_dir() and not (current / ".in_progress").exists()
    assert old.exists() == (failure == "rename")
    assert not list(tmp_path.glob(".deleting-*"))


def test_checkpoint_recovers_only_unlocked_retired_steps(tmp_path):
    abandoned = tmp_path / (".deleting-global_step_1-" + "a" * 32)
    busy = tmp_path / (".deleting-global_step_2-" + "b" * 32)
    other = tmp_path / ".deleting-global_step_3-backup"
    for path in (abandoned, busy, other):
        path.mkdir()
    worker = MagicMock()
    worker.save_checkpoint.return_value.wait.return_value = [False]
    fd = os.open(busy, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        manager = CheckpointManager()
        with manager.begin_save(str(tmp_path / "global_step_4"), 4) as save:
            save.save_worker(worker, "actor")
        manager.close()
        assert not abandoned.exists()
        assert busy.exists() and other.exists()
    finally:
        os.close(fd)


def test_megatron_save_checkpoint_skips_hf_export_when_temporary(
    tmp_path: Path, monkeypatch
):
    pytest.importorskip("megatron.training")
    from rlinf.hybrid_engines.megatron import megatron_model_manager as mmm_mod
    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronModelManager,
        _CpuOffloadStaging,
    )

    mgr = MegatronModelManager.__new__(MegatronModelManager)
    mgr.is_running = True
    mgr._checkpoint_task = mmm_mod.MegatronCheckpointTask()
    mgr.is_weight_offloaded = False
    mgr.is_grad_offloaded = False
    mgr.is_optimizer_offloaded = False
    mgr._cpu_staging = _CpuOffloadStaging()
    mgr.mbridge = True
    mgr.model = []
    mgr.optimizer = None
    mgr.lr_scheduler = None
    mgr.checkpoint_context = {}
    mgr.bridge = MagicMock()
    mgr._cfg = OmegaConf.create(
        {
            "megatron": {
                "load": str(tmp_path / "hf_src"),
                "save_hf_ckpt": True,
            }
        }
    )

    fake_args = OmegaConf.create(
        {"save": None, "use_dist_ckpt": True, "async_save": False}
    )
    mg_calls = []

    monkeypatch.setattr(mmm_mod, "get_args", lambda: fake_args)
    monkeypatch.setattr(
        mmm_mod, "save_checkpoint", lambda **kwargs: mg_calls.append(kwargs)
    )
    monkeypatch.setattr(mmm_mod.torch.distributed, "get_rank", lambda: 0)

    # Temporary save skips mbridge HF export and returns False (synchronous).
    assert (
        mgr.save_checkpoint(str(tmp_path / "temp_ckpt"), step=1, is_temporary=True)
        is False
    )
    assert mgr.bridge.save_hf_pretrained.call_count == 0
    assert len(mg_calls) == 1

    # Permanent save runs mbridge HF export.
    assert (
        mgr.save_checkpoint(str(tmp_path / "perm_ckpt"), step=2, is_temporary=False)
        is False
    )
    assert mgr.bridge.save_hf_pretrained.call_count == 1
    assert len(mg_calls) == 2


def test_megatron_collocated_save_preserves_gpu_residency_and_skips_duplicate_d2h(
    tmp_path: Path, monkeypatch
):
    pytest.importorskip("megatron.training")
    from rlinf.hybrid_engines.megatron import megatron_model_manager as mmm_mod
    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronModelManager,
        _CpuOffloadStaging,
    )

    module = torch.nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        module.weight.fill_(1.5)

    mgr = MegatronModelManager.__new__(MegatronModelManager)
    mgr.is_running = True
    mgr._checkpoint_task = mmm_mod.MegatronCheckpointTask()
    mgr.is_weight_offloaded = False
    mgr.is_grad_offloaded = False
    mgr.is_optimizer_offloaded = False
    mgr._cpu_staging = _CpuOffloadStaging()
    mgr.mbridge = False
    mgr.model = [module]
    mgr.optimizer = MagicMock()
    mgr.optimizer.step.return_value = (True, 0.1, 0)
    mgr.optimizer.param_groups = [{"lr": 1e-4}]
    mgr.optimizer.shard_fp32_groups = None
    mgr.optimizer.shard_fp32_from_float16_groups = None
    mgr.optimizer.optimizer = MagicMock(state={})
    mgr.lr_scheduler = MagicMock()
    mgr.checkpoint_context = {}
    mgr._cfg = OmegaConf.create({"megatron": {"save_hf_ckpt": False}})
    mgr._should_use_cpu_offload_buffer = lambda: (True, True)
    mgr._has_cpu_resident_optimizer = lambda: False

    buffer_alloc_or_reuse_calls = 0
    orig_get_pinned = _CpuOffloadStaging.get_pinned_buffer

    def _spy_get_pinned(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal buffer_alloc_or_reuse_calls
        buffer_alloc_or_reuse_calls += 1
        return orig_get_pinned(tensor)

    monkeypatch.setattr(
        _CpuOffloadStaging, "get_pinned_buffer", staticmethod(_spy_get_pinned)
    )

    finalize_calls = []

    def _spy_finalize(blocking: bool = True, terminate: bool = False) -> None:
        finalize_calls.append((blocking, terminate))

    monkeypatch.setattr(mmm_mod, "maybe_finalize_async_save", _spy_finalize)
    monkeypatch.setattr(mmm_mod, "is_empty_async_queue", lambda: finalize_calls[-1][0])

    seen_param_values = []

    def _fake_megatron_save(**_kwargs):
        seen_param_values.append(module.weight.data.clone())

    fake_args = OmegaConf.create(
        {"save": None, "use_dist_ckpt": True, "async_save": True}
    )
    monkeypatch.setattr(mmm_mod, "get_args", lambda: fake_args)
    monkeypatch.setattr(mmm_mod, "save_checkpoint", _fake_megatron_save)
    monkeypatch.setattr(mmm_mod, "clear_memory", lambda: None)

    # 1. save_checkpoint syncs once to CPU buffers without releasing residency.
    is_async = mgr.save_checkpoint(str(tmp_path / "step1"), step=1, is_temporary=True)
    assert is_async is True
    assert buffer_alloc_or_reuse_calls == 1
    assert hasattr(module.weight, "cpu_data")
    assert torch.equal(module.weight.cpu_data, torch.full((2, 4), 1.5))
    assert torch.equal(seen_param_values[0], torch.full((2, 4), 1.5))
    assert mgr.is_weight_offloaded is False
    assert mgr.is_optimizer_offloaded is False
    assert mgr._cpu_staging.weight_synced is True
    assert mgr._cpu_staging.optimizer_synced is True
    assert mgr._checkpoint_task.pending is True

    # 2. Subsequent offload skips both buffer copy and async finalization wait.
    mgr.offload_megatron_optimizer()
    mgr.offload_model_weights_and_grad(offload_grad=True, offload_weight=True)
    assert buffer_alloc_or_reuse_calls == 1
    assert finalize_calls == []
    assert mgr.is_weight_offloaded is True
    assert mgr.is_optimizer_offloaded is True
    assert mgr._checkpoint_task.pending is True

    assert not mgr.poll_checkpoint()
    assert finalize_calls == [(False, False)]

    # 3. Next training step invalidates synced flags after optimizer_step;
    #    the following offload waits for the prior async save and syncs updated weights.
    mgr.is_weight_offloaded = False
    mgr.is_optimizer_offloaded = False
    with torch.no_grad():
        module.weight.fill_(3.0)
    mgr.optimizer_step(increment=1)
    assert mgr._cpu_staging.weight_synced is False
    assert mgr._cpu_staging.optimizer_synced is False

    mgr.offload_model_weights_and_grad(offload_grad=False, offload_weight=True)
    assert finalize_calls == [(False, False), (True, False)]
    assert mgr.poll_checkpoint()
    assert mgr.close_checkpoint() is None
    assert finalize_calls[-1] == (True, True)
    assert buffer_alloc_or_reuse_calls == 2
    assert torch.equal(module.weight.cpu_data, torch.full((2, 4), 3.0))


@pytest.mark.parametrize("offloaded", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_megatron_checkpoint_stages_fused_adam_scales(
    tmp_path, monkeypatch, offloaded, fail
):
    from rlinf.scheduler import Worker

    if Worker.torch_device_type != "cuda" or not Worker.torch_platform.is_available():
        pytest.skip("Requires CUDA for Transformer Engine FusedAdam")
    pytest.importorskip("megatron.training")
    te = pytest.importorskip("transformer_engine.pytorch.optimizers")
    from rlinf.hybrid_engines.megatron import megatron_model_manager as backend

    module = nn.Linear(4, 2, bias=False, device="cuda", dtype=torch.bfloat16)
    param = module.weight
    adam = te.FusedAdam(
        [param],
        master_weights=True,
        master_weight_dtype=torch.float16,
        exp_avg_dtype=torch.float16,
        exp_avg_sq_dtype=torch.float16,
    )
    param.grad = torch.ones_like(param)
    adam.step()
    original_states = adam.state[param].copy()
    original_scales = adam._scales[param].copy()
    expected = {
        name: adam.get_unscaled_state(param, name).cpu() for name in original_states
    }
    mgr = backend.MegatronModelManager.__new__(backend.MegatronModelManager)
    mgr.is_running = True
    mgr._checkpoint_task = backend.MegatronCheckpointTask()
    mgr._cpu_staging = backend._CpuOffloadStaging()
    mgr.is_weight_offloaded = mgr.is_optimizer_offloaded = mgr.mbridge = False
    mgr.is_grad_offloaded = True
    mgr.model = [module]
    mgr.optimizer = SimpleNamespace(optimizer=adam)
    mgr.lr_scheduler = None
    mgr.checkpoint_context = {}
    mgr._should_use_cpu_offload_buffer = lambda: (False, True)
    if offloaded:
        mgr.offload_megatron_optimizer()
        for name, scale in original_scales.items():
            assert adam._scales[param][name] is scale
            torch.testing.assert_close(scale.cpu_data, scale.cpu())

    path = tmp_path / "optimizer.pt"

    def save(**kwargs):
        assert mgr.is_optimizer_offloaded is offloaded
        state = adam.state_dict()
        torch.testing.assert_close(state["state"][0], expected)
        for name, scale in original_scales.items():
            assert adam._scales[param][name] is scale.cpu_data
            assert scale.cpu_data.is_pinned()
        if fail:
            raise OSError("disk full")
        torch.save(state, path)

    args = SimpleNamespace(use_dist_ckpt=True, async_save=False)
    monkeypatch.setattr(backend, "get_args", lambda: args)
    monkeypatch.setattr(backend, "save_checkpoint", save)
    if fail:
        with pytest.raises(OSError, match="disk full"):
            mgr.save_checkpoint(str(tmp_path), step=1)
    else:
        mgr.save_checkpoint(str(tmp_path), step=1)
        torch.testing.assert_close(
            torch.load(path, weights_only=True)["state"][0], expected
        )

    for name, scale in original_scales.items():
        assert adam._scales[param][name] is scale
        assert adam.state[param][name] is original_states[name]
    assert mgr.is_optimizer_offloaded is offloaded
    mgr.onload_megatron_optimizer()
    for name in expected:
        torch.testing.assert_close(
            adam.get_unscaled_state(param, name).cpu(), expected[name]
        )
    adam.step()
    assert torch.isfinite(param).all()
    assert not torch.equal(
        adam.get_unscaled_state(param, "exp_avg").cpu(), expected["exp_avg"]
    )


def _check_megatron_partial_abort(tmp_path, device, mesh):
    from megatron.core.dist_checkpointing.strategies.async_utils import AsyncRequest
    from megatron.training import async_utils

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronCheckpointTask,
    )

    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    task = MegatronCheckpointTask()
    with pytest.MonkeyPatch.context() as patch:
        args = SimpleNamespace(async_strategy="mcore", async_save=True)
        patch.setattr(async_utils, "get_args", lambda: args)
        if dist.get_rank() == 1:
            async_utils.schedule_async_save(AsyncRequest(None, (), [tracker.touch]))
            task.pending = True
        task.abort()
        task.abort()
        assert not task.pending and async_utils.is_empty_async_queue()
    dist.barrier()
    assert not tracker.exists()


def test_megatron_abort_discards_unpublished_request(tmp_path):
    pytest.importorskip("megatron.training")
    _run_two_ranks(tmp_path, _check_megatron_partial_abort)


@pytest.mark.parametrize("async_save", [False, True])
@pytest.mark.parametrize("offloaded", [False, True])
def test_megatron_save_preserves_ddp_backward_hooks(
    tmp_path, monkeypatch, async_save, offloaded
):
    from rlinf.scheduler import Worker

    if Worker.torch_device_type != "cuda" or not Worker.torch_platform.is_available():
        pytest.skip("Requires CUDA for Megatron DDP")
    pytest.importorskip("megatron.training")
    from megatron.core import parallel_state
    from megatron.core.dist_checkpointing.serialization import load_plain_tensors
    from megatron.core.dist_checkpointing.strategies.filesystem_async import (
        FileSystemWriterAsync,
    )
    from megatron.core.distributed import (
        DistributedDataParallel,
        DistributedDataParallelConfig,
    )
    from megatron.core.transformer.module import MegatronModule
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.training import global_vars
    from megatron.training.arguments import parse_args

    from rlinf.hybrid_engines.megatron import megatron_model_manager as backend

    class Linear(MegatronModule):
        def __init__(self):
            super().__init__(
                TransformerConfig(num_layers=1, hidden_size=4, num_attention_heads=1)
            )
            self.linear = nn.Linear(4, 2, device="cuda", dtype=torch.bfloat16)

        def forward(self, x):
            return self.linear(x)

    monkeypatch.setattr("sys.argv", ["rlinf"])
    args = parse_args(ignore_unknown_args=True)
    args.use_dist_ckpt = True
    args.ckpt_format = "torch_dist"
    args.ckpt_fully_parallel_save_process_group = "dp"
    args.ckpt_fully_parallel_save = offloaded
    args.ckpt_assume_constant_structure = async_save and offloaded
    args.async_save = async_save
    args.async_strategy = "mcore"
    args.no_save_rng = True
    args.use_distributed_optimizer = True
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)

    dist.init_process_group(
        "nccl", init_method=(tmp_path / "group").as_uri(), rank=0, world_size=1
    )
    try:
        parallel_state.initialize_model_parallel()
        module = Linear()
        model = DistributedDataParallel(
            module.config,
            DistributedDataParallelConfig(
                use_distributed_optimizer=True, overlap_grad_reduce=True
            ),
            module,
        )
        mgr = backend.MegatronModelManager.__new__(backend.MegatronModelManager)
        mgr.is_running = True
        mgr._checkpoint_task = backend.MegatronCheckpointTask()
        mgr._cpu_staging = backend._CpuOffloadStaging()
        mgr.is_weight_offloaded = mgr.is_grad_offloaded = False
        mgr.is_optimizer_offloaded = mgr.mbridge = False
        mgr.model = [model]
        mgr.optimizer = mgr.lr_scheduler = None
        mgr.checkpoint_context = {}
        mgr._should_use_cpu_offload_buffer = lambda: (True, False)
        if args.ckpt_assume_constant_structure:
            # MCore builds its cached strategy and validates the layout on the first save.
            mgr.save_checkpoint(str(tmp_path), step=0)
            mgr.wait_checkpoint()
        params = dict(module.named_parameters())
        expected = {name: p.detach().cpu() for name, p in params.items()}
        accumulators = [
            p.expand_as(p).grad_fn.next_functions[0][0] for p in params.values()
        ]
        flat = model.buffers[0].param_data
        # Observe the actual writer after planning, before it stages any GPU tensors.
        prepare = FileSystemWriterAsync.get_save_function_and_args
        observed = {}

        def capture(writer):
            for _, _, (_, tensors) in writer.write_buckets:
                for item, tensor in tensors:
                    if item.index.fqn in params:
                        observed[item.index.fqn] = tensor
            return prepare(writer)

        monkeypatch.setattr(
            FileSystemWriterAsync, "get_save_function_and_args", capture
        )
        if offloaded:
            mgr.offload_model_weights_and_grad()
        assert mgr.save_checkpoint(str(tmp_path), step=1) is async_save
        assert mgr.is_weight_offloaded is offloaded
        assert mgr.is_grad_offloaded is offloaded
        if async_save:
            assert observed.keys() == params.keys()
            for name, tensor in observed.items():
                offset = params[name].storage_offset() - flat.storage_offset()
                assert (
                    tensor.data_ptr()
                    == flat.cpu_data.data_ptr() + offset * tensor.element_size()
                )
                assert tensor.untyped_storage().nbytes() == tensor.nbytes
        mgr.onload_model_weights_and_grad()
        model.zero_grad_buffer()
        model(torch.ones_like(module.linear.weight)).sum().backward()
        model.finish_grad_sync()
        for p, acc in zip(module.parameters(), accumulators, strict=True):
            assert p.expand_as(p).grad_fn.next_functions[0][0] is acc
            torch.testing.assert_close(p.main_grad, torch.full_like(p.main_grad, 2))
        mgr.close_checkpoint()
        loaded = load_plain_tensors(str(tmp_path / "iter_0000001"))
        for name, tensor in expected.items():
            torch.testing.assert_close(loaded[name].cpu(), tensor)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def test_megatron_blocking_wait_requires_an_empty_queue(monkeypatch):
    pytest.importorskip("megatron.training")
    from rlinf.hybrid_engines.megatron import megatron_model_manager as backend

    calls = []

    def finalize(blocking, terminate=False):
        calls.append((blocking, terminate))

    monkeypatch.setattr(backend, "maybe_finalize_async_save", finalize)
    monkeypatch.setattr(backend, "is_empty_async_queue", lambda: False)
    task = backend.MegatronCheckpointTask()
    task.pending = True
    with pytest.raises(RuntimeError, match="still pending"):
        task.wait()
    with pytest.raises(RuntimeError, match="still pending"):
        task.close()
    assert calls == [(True, False)]


def test_megatron_dist_ckpt_offloaded_fp32_params_falls_back_to_gpu_residency(
    tmp_path: Path, monkeypatch
):
    pytest.importorskip("megatron.training")
    from rlinf.hybrid_engines.megatron import megatron_model_manager as mmm_mod
    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronModelManager,
        _CpuOffloadStaging,
    )

    mgr = MegatronModelManager.__new__(MegatronModelManager)
    mgr.is_running = True
    mgr._checkpoint_task = mmm_mod.MegatronCheckpointTask()
    mgr.is_weight_offloaded = True
    mgr.is_grad_offloaded = False
    mgr.is_optimizer_offloaded = False
    mgr._cpu_staging = _CpuOffloadStaging()
    mgr.mbridge = False
    mgr.model = []
    mgr.optimizer = MagicMock(shard_fp32_groups=[[torch.zeros(2)]])
    mgr.lr_scheduler = None
    mgr.checkpoint_context = {}
    mgr._cfg = OmegaConf.create({"megatron": {"save_hf_ckpt": False}})

    events = []
    monkeypatch.setattr(
        mgr,
        "onload_model_weights_and_grad",
        lambda load_grad=True: events.append(("onload", load_grad)),
    )
    monkeypatch.setattr(
        mgr,
        "offload_model_weights_and_grad",
        lambda offload_grad=True, offload_weight=True: events.append(
            ("offload", offload_grad, offload_weight)
        ),
    )

    fake_args = OmegaConf.create(
        {"save": None, "use_dist_ckpt": True, "async_save": False}
    )
    monkeypatch.setattr(mmm_mod, "get_args", lambda: fake_args)
    monkeypatch.setattr(
        mmm_mod, "save_checkpoint", lambda **_kwargs: events.append(("save",))
    )

    mgr.save_checkpoint(str(tmp_path / "fp32_ckpt"), step=1, is_temporary=True)
    assert events == [
        ("onload", False),
        ("save",),
        ("offload", False, True),
    ]


def _make_fsdp_cfg():
    return OmegaConf.create(
        {
            "model": {"model_type": "qwen2_5", "precision": "fp32"},
            "optim": {"lr": 1e-4, "clip_grad": 1.0},
            "fsdp_config": {
                "strategy": "fsdp2",
                "sharding_strategy": "full_shard",
                "cpu_offload": False,
                "mixed_precision": {
                    "param_dtype": "fp32",
                    "reduce_dtype": "fp32",
                    "buffer_dtype": "fp32",
                },
                "amp_autocast": {"enabled": False, "precision": "bf16"},
                "grad_scaler": {"enabled": False},
            },
        }
    )


def test_validate_fsdp_cfg_async_save_options():
    from rlinf.config import validate_fsdp_cfg

    cfg = validate_fsdp_cfg(_make_fsdp_cfg())
    assert cfg.fsdp_config.async_save is False
    assert cfg.fsdp_config.async_save_pinned_memory is True
    assert cfg.fsdp_config.async_save_thread_count == 1

    bad_async = _make_fsdp_cfg()
    bad_async.fsdp_config.async_save = "yes"
    with pytest.raises(ValueError, match="fsdp_config.async_save"):
        validate_fsdp_cfg(bad_async)

    bad_pin = _make_fsdp_cfg()
    bad_pin.fsdp_config.async_save_pinned_memory = 1
    with pytest.raises(ValueError, match="fsdp_config.async_save_pinned_memory"):
        validate_fsdp_cfg(bad_pin)

    bad_threads = _make_fsdp_cfg()
    bad_threads.fsdp_config.async_save_thread_count = 0
    with pytest.raises(ValueError, match="fsdp_config.async_save_thread_count"):
        validate_fsdp_cfg(bad_threads)


def test_fsdp_async_staging_pool_reuses_buffers_and_isolates_mutations():
    from rlinf.hybrid_engines.fsdp.strategy.checkpoint import FSDPAsyncStagingPool

    pool = FSDPAsyncStagingPool(pin_memory=False)
    weight = torch.ones(4, 4)
    opt_buf = torch.full((4, 4), 2.0)
    raw = {
        "model": {"w": weight},
        "optimizers": {"state": {0: {"exp_avg": opt_buf}}},
        "lr_schedulers": [{"last_epoch": 1}],
        "fsdp_version": "fsdp2",
    }

    staged_1 = pool.stage_checkpoint_state(raw, namespace="main")
    ptr_1 = staged_1["model"]["w"].data_ptr()
    assert torch.equal(staged_1["model"]["w"], torch.ones(4, 4))

    # Mutating live source tensors must not affect staged CPU snapshot.
    weight.fill_(99.0)
    opt_buf.fill_(88.0)
    assert torch.equal(staged_1["model"]["w"], torch.ones(4, 4))
    assert torch.equal(
        staged_1["optimizers"]["state"][0]["exp_avg"], torch.full((4, 4), 2.0)
    )

    # Next stage with same shape/dtype reuses the exact same buffer storage.
    staged_2 = pool.stage_checkpoint_state(raw, namespace="main")
    assert staged_2["model"]["w"].data_ptr() == ptr_1
    assert torch.equal(staged_2["model"]["w"], torch.full((4, 4), 99.0))

    # Shape change reallocates cleanly.
    raw["model"]["w"] = torch.zeros(2, 8)
    staged_3 = pool.stage_checkpoint_state(raw, namespace="main")
    assert staged_3["model"]["w"].shape == (2, 8)

    # Zero-copy CPU mode preserves CPU tensor pointer directly.
    cpu_tensor = torch.arange(6, dtype=torch.float32)
    staged_zc = pool.stage_checkpoint_state(
        {"model": {"z": cpu_tensor}, "optimizers": {}},
        namespace="zc",
        zero_copy_cpu_weights=True,
    )
    assert staged_zc["model"]["z"].data_ptr() == cpu_tensor.data_ptr()

    pool.clear()
    assert pool._buffers == {}


def _cpu_checkpoint_manager(*, asynchronous=True, manager_type=None):
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.hybrid_engines.fsdp.strategy.checkpoint import FSDPCheckpointTask
    from rlinf.hybrid_engines.fsdp.strategy.fsdp2 import FSDP2Strategy

    manager = object.__new__(manager_type or FSDPModelManager)
    manager._cfg = _make_fsdp_cfg()
    manager._cfg.fsdp_config.async_save = asynchronous
    manager._strategy = FSDP2Strategy(manager._cfg, 1)
    manager.device = torch.device("cpu")
    manager.model = torch.nn.Linear(4, 4)
    manager.optimizer = torch.optim.SGD(manager.model.parameters(), lr=0.1)
    manager.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        manager.optimizer, lambda _: 1.0
    )
    manager.ema = None
    manager.is_weight_offloaded = manager.is_optimizer_offloaded = False
    manager._checkpoint_task = (
        FSDPCheckpointTask(pin_memory=False, thread_count=1) if asynchronous else None
    )
    return manager


def test_fsdp_model_manager_offload_aware_async_save_skips_redundant_onload(tmp_path):
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    events = []

    class OffloadedManager(FSDPModelManager):
        def load_param_and_grad(self, device_id, load_grad=False):
            events.append("onload")
            self.is_weight_offloaded = False

        def offload_param_and_grad(self, offload_grad=False):
            events.append("offload")
            self.is_weight_offloaded = True

        def load_optimizer(self, device_id):
            pytest.fail("Offloaded optimizer must stay on CPU")

    mgr = _cpu_checkpoint_manager(manager_type=OffloadedManager)
    mgr.is_weight_offloaded = mgr.is_optimizer_offloaded = True
    assert mgr.save_checkpoint(str(tmp_path / "temp"), is_temporary=True)
    mgr.wait_checkpoint()
    assert events == []
    assert mgr.save_checkpoint(str(tmp_path / "perm"))
    mgr.close_checkpoint()
    assert events == ["onload", "offload"]
    assert mgr.is_weight_offloaded and mgr.is_optimizer_offloaded


def test_cpu_training_cannot_reuse_offloaded_snapshot_storage(tmp_path, monkeypatch):
    from threading import Event

    mgr = _cpu_checkpoint_manager()
    mgr.is_weight_offloaded = True
    expected = mgr.model.weight.detach().clone()
    gate = Event()
    original_save = torch.save

    def delayed_save(*args, **kwargs):
        assert gate.wait(timeout=10)
        return original_save(*args, **kwargs)

    monkeypatch.setattr(torch, "save", delayed_save)
    try:
        with mgr._checkpoint_writer(str(tmp_path), is_temporary=True) as writer:
            mgr._save_model_checkpoint(
                writer, mgr.optimizer, mgr.lr_scheduler, "local_shard"
            )
        assert writer.pending
        with torch.no_grad():
            mgr.model.weight.add_(10)
    finally:
        gate.set()
        mgr.close_checkpoint()
    saved = torch.load(
        tmp_path / "local_shard_checkpoint/checkpoint_rank_0.pt", weights_only=False
    )
    torch.testing.assert_close(saved["model"]["weight"], expected)


@pytest.mark.parametrize(
    "checkpoint_format, layout",
    [
        ("local_shard", "multiple"),
        ("local_shard", "composite"),
        ("dcp", "composite"),
        ("dcp", "sibling"),
    ],
)
def test_async_save_waits_before_updating_shared_optimizer_state(
    tmp_path, monkeypatch, checkpoint_format, layout
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from torch.distributed import checkpoint as dcp

    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.hybrid_engines.fsdp.optim import CompositeOptimizer, StreamedAdamW

    class Manager(FSDPModelManager):
        def save_checkpoint(self, save_path, step=0, is_temporary=False):
            with self._checkpoint_writer(save_path, is_temporary) as writer:
                self._save_model_checkpoint(
                    writer, self.optimizers, [], checkpoint_format
                )
                if layout == "sibling":
                    self._strategy.save_checkpoint(
                        self.critic,
                        self.second,
                        [],
                        os.path.join(save_path, "critic"),
                        checkpoint_format=checkpoint_format,
                        writer=writer,
                        save_full_model_weights=False,
                    )
            return writer.pending

        def load_checkpoint(self, load_path):
            self._load_model_checkpoint(
                load_path, self.optimizers, [], checkpoint_format
            )
            if layout == "sibling":
                self._strategy.load_checkpoint(
                    self.critic,
                    self.second,
                    [],
                    os.path.join(load_path, "critic"),
                    checkpoint_format=checkpoint_format,
                )

    mgr = _cpu_checkpoint_manager(manager_type=Manager)
    # Exercise accelerator policy with real CPU-resident optimizer state.
    mgr.device = torch.device("meta")
    mgr.critic = torch.nn.Linear(4, 4) if layout == "sibling" else mgr.model
    mgr.optimizer = torch.optim.SGD([mgr.model.bias], lr=0.1, momentum=0.9)
    mgr.model.bias.grad = torch.ones_like(mgr.model.bias)
    mgr.optimizer.step()
    mgr.is_optimizer_offloaded = layout != "sibling"
    param = mgr.critic.weight
    mgr.second = StreamedAdamW([param])
    mgr.optimizers = (
        mgr.optimizer if layout == "sibling" else [mgr.optimizer, mgr.second]
    )
    if layout == "composite":
        mgr.optimizers = CompositeOptimizer(mgr.optimizers)
    param.grad = torch.ones_like(param)
    mgr.second.step()
    moment = mgr.second.state[param]["exp_avg"]
    expected = moment.clone()
    gate = Event()
    stepping = Event()
    mgr.second.register_step_pre_hook(lambda *_: stepping.set())
    backend = dcp if checkpoint_format == "dcp" else torch
    original_save = backend.save
    saved_moments = []

    def delayed_save(obj, *args, **kwargs):
        state = obj["fsdp_checkpoint"] if checkpoint_format == "dcp" else obj
        opts = state["optimizers"]
        for opt in opts if isinstance(opts, list) else [opts]:
            for values in opt["state"].values():
                if "exp_avg" in values:
                    saved_moments.append(values["exp_avg"].data_ptr())
        assert gate.wait(timeout=10)
        return original_save(obj, *args, **kwargs)

    monkeypatch.setattr(backend, "save", delayed_save)
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "group").as_uri(), rank=0, world_size=1
    )
    try:
        assert mgr.save_checkpoint(str(tmp_path), is_temporary=True)
        # Only the primary optimizer is cycled back before the next update.
        mgr.is_optimizer_offloaded = False
        with ThreadPoolExecutor(max_workers=1) as executor:
            update = executor.submit(mgr.second.step)
            try:
                assert stepping.wait(timeout=5)
                with pytest.raises(TimeoutError):
                    update.result(timeout=0.1)
                assert not mgr.poll_checkpoint()
                torch.testing.assert_close(moment, expected)
            finally:
                gate.set()
            update.result(timeout=10)
        assert saved_moments == [moment.data_ptr()]
        assert not torch.equal(moment, expected)
        assert mgr.poll_checkpoint()
        mgr.load_checkpoint(str(tmp_path))
        torch.testing.assert_close(mgr.second.state[param]["exp_avg"], expected)
        assert mgr.second.state[param]["step"].item() == 1
    finally:
        gate.set()
        mgr.close_checkpoint()
        dist.destroy_process_group()


def test_async_save_does_not_block_step_after_optimizer_onload(tmp_path, monkeypatch):
    from threading import Event

    from torch.distributed import checkpoint as dcp

    mgr = _cpu_checkpoint_manager()
    mgr.device = torch.device("meta")
    mgr.optimizer = torch.optim.AdamW(mgr.model.parameters())
    mgr.model(torch.ones(4)).sum().backward()
    mgr.optimizer.step()
    mgr.is_optimizer_offloaded = True
    gate = Event()
    saved_steps = []

    def delayed_save(obj, **kwargs):
        assert gate.wait(timeout=10)
        state = obj["fsdp_checkpoint"]["optimizers"]["state"]
        saved_steps.append(state["weight"]["step"].item())

    monkeypatch.setattr(dcp, "save", delayed_save)
    try:
        assert mgr.save_checkpoint(str(tmp_path), is_temporary=True)
        # Simulate device copies for the moments, retaining Adam's CPU counter.
        for state in mgr.optimizer.state.values():
            for key in ("exp_avg", "exp_avg_sq"):
                state[key] = state[key].to(mgr.device)
        mgr.optimizer.zero_grad(set_to_none=True)
        mgr.optimizer.step()
        mgr.optimizer.state[mgr.model.weight]["step"].add_(1)
        assert not mgr.poll_checkpoint()
    finally:
        gate.set()
        mgr.close_checkpoint()
    assert saved_steps == [1]


def test_async_save_error_prevents_optimizer_update(tmp_path, monkeypatch):
    from torch.distributed import checkpoint as dcp

    mgr = _cpu_checkpoint_manager()
    mgr.device = torch.device("meta")
    mgr.optimizer = torch.optim.AdamW(mgr.model.parameters())
    mgr.model(torch.ones(4)).sum().backward()
    mgr.optimizer.step()
    expected = mgr.model.weight.detach().clone()

    def fail_save(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(dcp, "save", fail_save)
    assert mgr.save_checkpoint(str(tmp_path), is_temporary=True)
    with pytest.raises(OSError, match="disk full"):
        mgr.optimizer.step()
    torch.testing.assert_close(mgr.model.weight, expected)
    with pytest.raises(OSError, match="disk full"):
        mgr.close_checkpoint()
    mgr.optimizer.step()
    assert not torch.equal(mgr.model.weight, expected)


def test_fsdp_async_checkpoint_exception_propagates():
    from threading import Event

    mgr = _cpu_checkpoint_manager()
    task = mgr._checkpoint_task
    finished = Event()

    def fail():
        raise OSError("disk full")

    task.start()
    task.submit(fail)
    task.submit(finished.set)
    assert finished.wait(timeout=5)
    with pytest.raises(OSError, match="disk full"):
        mgr.poll_checkpoint()
    with pytest.raises(OSError, match="disk full"):
        mgr.close_checkpoint()
    assert not task.pending


def _run_two_ranks(tmp_path, check, *args, cuda_only=False):
    from rlinf.scheduler import Worker

    use_cuda = (
        Worker.torch_device_type == "cuda" and Worker.torch_platform.device_count() >= 2
    )
    if cuda_only and not use_cuda:
        pytest.skip("Requires two CUDA devices")
    torch.multiprocessing.spawn(
        _checkpoint_rank, args=(tmp_path, use_cuda, check, args), nprocs=2
    )


def _checkpoint_rank(rank, tmp_path, use_cuda, check, args):
    from torch.distributed.device_mesh import init_device_mesh

    from rlinf.scheduler import Worker

    if use_cuda:
        Worker.torch_platform.set_device(rank)
    device = torch.device("cuda", rank) if use_cuda else torch.device("cpu")
    dist.init_process_group(
        "nccl" if use_cuda else "gloo",
        init_method=(tmp_path / "group").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        mesh = init_device_mesh(device.type, (2,), mesh_dim_names=("fsdp",))
        check(tmp_path, device, mesh, *args)
    finally:
        dist.destroy_process_group()


def _shard_model(model, strategy_name, device, mesh):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import fully_shard

    model.to(device)
    if strategy_name == "fsdp2":
        return fully_shard(model, mesh=mesh)
    return FSDP(model, device_mesh=mesh, use_orig_params=True, device_id=device)


def _sharded_checkpoint_manager(device, mesh, strategy_name, checkpoint_format):
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.hybrid_engines.fsdp.strategy.base import FSDPStrategyBase
    from rlinf.hybrid_engines.fsdp.strategy.checkpoint import FSDPCheckpointTask

    class LocalShardManager(FSDPModelManager):
        def save_checkpoint(self, save_path, step=0, is_temporary=False):
            with self._checkpoint_writer(save_path, is_temporary) as writer:
                self._save_model_checkpoint(
                    writer, self.optimizer, self.lr_scheduler, "local_shard"
                )
            return writer.pending

        def load_checkpoint(self, load_path):
            self._load_model_checkpoint(
                load_path, self.optimizer, self.lr_scheduler, "local_shard"
            )

    torch.manual_seed(42)
    model = _shard_model(
        nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4)),
        strategy_name,
        device,
        mesh,
    )
    manager_type = FSDPModelManager if checkpoint_format == "dcp" else LocalShardManager
    mgr = object.__new__(manager_type)
    mgr._cfg = _make_fsdp_cfg()
    mgr._cfg.fsdp_config.strategy = strategy_name
    mgr._strategy = FSDPStrategyBase.create(
        mgr._cfg, dist.get_world_size(), mesh.get_group("fsdp")
    )
    mgr.device = device
    mgr.model = model
    mgr.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    mgr.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(mgr.optimizer, lambda _: 1.0)
    mgr.ema = None
    mgr.is_weight_offloaded = mgr.is_optimizer_offloaded = False
    mgr._checkpoint_task = FSDPCheckpointTask(
        pin_memory=device.type == "cuda", thread_count=1
    )
    model(torch.randn(4, 8, device=device)).sum().backward()
    mgr.optimizer.step()
    mgr.optimizer.zero_grad()
    return mgr


def _check_fsdp_snapshot(tmp_path, device, mesh, strategy_name, checkpoint_format):
    from rlinf.hybrid_engines.fsdp import to_local_if_dtensor
    from rlinf.hybrid_engines.fsdp.ema import FSDPEMA

    mgr = _sharded_checkpoint_manager(device, mesh, strategy_name, checkpoint_format)
    model, opt = mgr.model, mgr.optimizer
    mgr.ema = FSDPEMA(model, decay=0.9, device_mode="cpu")
    mgr.ema.update(model)
    expected_params = [
        to_local_if_dtensor(p).detach().clone() for p in model.parameters()
    ]
    expected_ema = {k: v.detach().clone() for k, v in mgr.ema.params.items()}
    expected_moments = {
        p: to_local_if_dtensor(state["exp_avg"]).clone()
        for p, state in opt.state.items()
        if "exp_avg" in state
    }
    assert expected_moments
    expected_epoch = mgr.lr_scheduler.last_epoch
    try:
        assert mgr.save_checkpoint(str(tmp_path), step=5)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(123.0)
            for p in expected_moments:
                opt.state[p]["exp_avg"].add_(456.0)
        mgr.lr_scheduler.step()
        mgr.ema.update(model)
    finally:
        mgr.close_checkpoint()

    if dist.get_rank() == 0:
        for filename in ("full_weights.pt", "raw_full_weights.pt"):
            assert (tmp_path / "model_state_dict" / filename).is_file()
    dist.barrier()
    mgr.load_checkpoint(str(tmp_path))
    for p, exp in zip(model.parameters(), expected_params, strict=True):
        torch.testing.assert_close(to_local_if_dtensor(p), exp)
    for k, exp in expected_ema.items():
        torch.testing.assert_close(mgr.ema.params[k], exp)
    for p, exp in expected_moments.items():
        torch.testing.assert_close(to_local_if_dtensor(opt.state[p]["exp_avg"]), exp)
    assert mgr.lr_scheduler.last_epoch == expected_epoch


@pytest.mark.parametrize("strategy_name", ["fsdp", "fsdp2"])
@pytest.mark.parametrize("checkpoint_format", ["dcp", "local_shard"])
def test_fsdp_async_save_snapshot_isolation_and_ema_roundtrip(
    tmp_path: Path, strategy_name: str, checkpoint_format: str
):
    _run_two_ranks(tmp_path, _check_fsdp_snapshot, strategy_name, checkpoint_format)


def _check_offloaded_fsdp2(tmp_path, device, mesh):
    mgr = _sharded_checkpoint_manager(device, mesh, "fsdp2", "dcp")
    expected = [p.to_local().detach().cpu().clone() for p in mgr.model.parameters()]
    mgr.offload_param_and_grad()
    mgr.offload_optimizer()
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                mgr, "load_param_and_grad", lambda *_: pytest.fail("Onloaded weights")
            )
            patch.setattr(
                mgr, "load_optimizer", lambda *_: pytest.fail("Onloaded optimizer")
            )
            assert mgr.save_checkpoint(str(tmp_path), step=2, is_temporary=True)
    finally:
        mgr.close_checkpoint()
    dist.barrier()
    mgr.load_param_and_grad(device)
    mgr.load_optimizer(device)
    with torch.no_grad():
        for p in mgr.model.parameters():
            p.to_local().zero_()
    mgr.load_checkpoint(str(tmp_path))
    for p, exp in zip(mgr.model.parameters(), expected, strict=True):
        torch.testing.assert_close(p.to_local().cpu(), exp)


def test_fsdp2_offloaded_async_save_roundtrip(tmp_path: Path):
    _run_two_ranks(tmp_path, _check_offloaded_fsdp2, cuda_only=True)


def test_embodied_offline_supermimic_runners_use_checkpoint_manager(tmp_path: Path):
    from rlinf.runners.embodied_runner import EmbodiedRunner
    from rlinf.runners.offline_runner import OfflineRunner
    from rlinf.runners.supermimic_runner import _RUNNER_STATE, SuperMimicRunner

    class _DoneHandle:
        def __init__(self, result):
            self._result = result

        def wait(self):
            return self._result

    # 1. EmbodiedRunner: registers async save and closes on _finish_run.
    embodied = EmbodiedRunner.__new__(EmbodiedRunner)
    embodied.cfg = OmegaConf.create(
        {
            "runner": {
                "logger": {"log_path": str(tmp_path / "emb"), "experiment_name": "exp"},
                "max_ckpt_to_keep": 1,
                "enable_per_step_save": True,
            }
        }
    )
    embodied.session_server = None
    embodied._log_stopped = False
    embodied.global_step = 3
    embodied.logger = MagicMock()
    embodied.metric_logger = MagicMock()
    embodied.log_queue = MagicMock()
    embodied.log_thread = MagicMock()
    embodied._checkpoint_manager = CheckpointManager(max_ckpt_to_keep=1)
    embodied.actor = MagicMock()
    embodied.actor.save_checkpoint.return_value = _DoneHandle([True])
    embodied.actor.poll_checkpoint.return_value = _DoneHandle([False])
    embodied.actor.close_checkpoint.return_value = _DoneHandle([None])

    embodied._maybe_save_checkpoint(save_model=False)
    step3_dir = tmp_path / "emb" / "exp" / "checkpoints" / "global_step_3"
    assert is_temporary_checkpoint(str(step3_dir))
    assert embodied._checkpoint_manager.has_pending is True

    embodied._finish_run()
    assert embodied._checkpoint_manager.has_pending is False
    embodied.actor.close_checkpoint.assert_called_with()
    embodied.metric_logger.finish.assert_called_once()

    # 2. OfflineRunner: registers async save and closes on _finish_run.
    offline = OfflineRunner.__new__(OfflineRunner)
    offline.cfg = OmegaConf.create(
        {
            "runner": {
                "logger": {"log_path": str(tmp_path / "off"), "experiment_name": "exp"},
                "max_ckpt_to_keep": 1,
                "enable_per_step_save": False,
            }
        }
    )
    offline.global_step = 2
    offline.logger = MagicMock()
    offline.metric_logger = MagicMock()
    offline.log_queue = MagicMock()
    offline.log_thread = MagicMock()
    offline._checkpoint_manager = CheckpointManager(max_ckpt_to_keep=1)
    offline.actor = MagicMock()
    offline.actor.save_checkpoint.return_value = _DoneHandle([True])
    offline.actor.close_checkpoint.return_value = _DoneHandle([None])

    offline._maybe_save_checkpoint(save_model=True)
    assert offline._checkpoint_manager.has_pending is True
    offline._finish_run()
    assert offline._checkpoint_manager.has_pending is False
    offline.metric_logger.finish.assert_called_once()

    # 3. SuperMimic saves the runner state while the actor writes.
    sm = SuperMimicRunner.__new__(SuperMimicRunner)
    sm.cfg = OmegaConf.create(
        {
            "runner": {
                "logger": {"log_path": str(tmp_path / "sm"), "experiment_name": "exp"},
                "max_ckpt_to_keep": 1,
            }
        }
    )
    sm.session_server = None
    sm._log_stopped = False
    sm.global_step = 4
    sm.anchor = 1.0
    sm.env_steps = 10
    sm.logger = MagicMock()
    sm.metric_logger = MagicMock()
    sm.log_queue = MagicMock()
    sm.log_thread = MagicMock()
    sm._checkpoint_manager = CheckpointManager(max_ckpt_to_keep=1)
    sm.actor = MagicMock()
    sm.env = MagicMock()
    sm.actor.save_checkpoint.return_value = _DoneHandle([True])
    sm.env.save_checkpoint.return_value = _DoneHandle([None])
    sm.actor.poll_checkpoint.return_value = _DoneHandle([False])
    sm.actor.close_checkpoint.return_value = _DoneHandle([None])

    sm._save_checkpoint(is_temporary=False)
    sm_step_dir = Path(sm._checkpoint_root()) / "global_step_4"
    assert (sm_step_dir / _RUNNER_STATE).is_file()
    assert sm._latest_checkpoint() is None

    sm._finish_run()
    assert sm._latest_checkpoint() == str(sm_step_dir)


def test_fsdp_async_save_uses_zero_copy_ahead_filesystem_writer(tmp_path, monkeypatch):
    from torch.distributed import checkpoint as dcp

    from rlinf.hybrid_engines.fsdp.ema import FSDPEMA
    from rlinf.hybrid_engines.fsdp.strategy.checkpoint import FSDPCheckpointTask

    recorded = []
    orig_writer_cls = dcp.FileSystemWriter

    def recording_writer(path, *args, **kwargs):
        writer = orig_writer_cls(path, *args, **kwargs)
        recorded.append(
            (
                Path(path).name,
                writer.thread_count,
                writer.per_thread_copy_ahead,
            )
        )
        return writer

    monkeypatch.setattr(dcp, "FileSystemWriter", recording_writer)
    mgr = _cpu_checkpoint_manager()
    mgr.ema = FSDPEMA(mgr.model, decay=0.9, device_mode="cpu")
    mgr._checkpoint_task = FSDPCheckpointTask(pin_memory=False, thread_count=2)
    with pytest.raises(RuntimeError, match="Start"):
        mgr._checkpoint_task.submit(lambda: None)
    assert mgr.save_checkpoint(str(tmp_path), is_temporary=True)
    mgr.close_checkpoint()
    assert recorded == [("dcp_checkpoint", 2, 0), ("ema_checkpoint", 2, 0)]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_fsdp_checkpoint_files_and_permissions(tmp_path, asynchronous):
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    class Manager(FSDPModelManager):
        def save_checkpoint(self, save_path, step=0, is_temporary=False):
            with self._checkpoint_writer(save_path, is_temporary) as writer:
                self._save_model_checkpoint(writer, self.optimizer, [], "local_shard")
                writer.write_extra(
                    {"step": step}, os.path.join(save_path, "extra/state.pt")
                )
            return writer.pending

    reference = tmp_path / "reference.pt"
    torch.save({}, reference)
    manager = _cpu_checkpoint_manager(asynchronous=asynchronous, manager_type=Manager)
    manager._cfg.fsdp_config.save_full_model_weights = True
    temporary = tmp_path / "temporary"
    assert manager.save_checkpoint(str(temporary), is_temporary=True) is asynchronous
    assert manager.save_checkpoint(str(tmp_path), step=2) is asynchronous
    manager.close_checkpoint()
    assert (temporary / "local_shard_checkpoint/checkpoint_rank_0.pt").is_file()
    assert not (temporary / "model_state_dict").exists()
    assert torch.load(tmp_path / "extra/state.pt", weights_only=True) == {"step": 2}
    for name in (
        "local_shard_checkpoint/checkpoint_rank_0.pt",
        "model_state_dict/full_weights.pt",
        "extra/state.pt",
    ):
        assert (tmp_path / name).stat().st_mode == reference.stat().st_mode


def _check_partial_staging_failure(tmp_path, device, mesh):
    manager = _cpu_checkpoint_manager()
    task = manager._checkpoint_task

    def fail(*args, **kwargs):
        raise MemoryError("CPU staging failed")

    for owner, method in [(task.pool, "stage_checkpoint_state"), (task, "submit")]:
        with pytest.MonkeyPatch.context() as patch:
            if dist.get_rank() == 0:
                patch.setattr(owner, method, fail)
                error, message = MemoryError, "CPU staging failed"
            else:
                error, message = RuntimeError, "Another rank failed"
            with pytest.raises(error, match=message):
                manager.save_checkpoint(str(tmp_path), step=1, is_temporary=True)
        assert not task.pending and task.group is None
        assert not (tmp_path / "dcp_checkpoint" / ".metadata").exists()
        dist.barrier()


def test_fsdp_staging_failure_prevents_partial_collective(tmp_path):
    _run_two_ranks(tmp_path, _check_partial_staging_failure)


def test_full_export_reuses_independent_tensors_and_isolates_views(
    tmp_path, monkeypatch
):
    from rlinf.hybrid_engines.fsdp.strategy import checkpoint as backend

    model = nn.Linear(4, 2)
    model.register_buffer("running", torch.ones(3))
    gathered = model.weight.detach().clone()

    def gather(module, state, prefix, metadata):
        state["weight"] = gathered
        state["running"] = module.running[1:]

    model.register_state_dict_post_hook(gather)
    task = backend.FSDPCheckpointTask(pin_memory=False, thread_count=1)
    task.start()
    gate = threading.Event()
    original_save = torch.save
    path = tmp_path / "full.pt"

    def save(state, path):
        assert gate.wait(timeout=10)
        assert state["weight"] is gathered
        original_save(state, path)

    monkeypatch.setattr(torch, "save", save)
    try:
        backend.CheckpointWriter(str(tmp_path), task).write_full(model, str(path), save)
        model.running.zero_()
    finally:
        gate.set()
        task.close()
    torch.testing.assert_close(
        torch.load(path, weights_only=True)["running"], torch.ones(2)
    )


def test_fsdp_checkpoint_drains_writes_on_rollback(tmp_path):
    manager = _cpu_checkpoint_manager()
    with pytest.raises(RuntimeError, match="boom"):
        with manager._checkpoint_writer(str(tmp_path), is_temporary=True) as writer:
            manager._save_model_checkpoint(
                writer, manager.optimizer, manager.lr_scheduler
            )
            raise RuntimeError("boom")
    assert not manager._checkpoint_task.pending


@pytest.fixture
def checkpoint_group(tmp_path):
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "group").as_uri(), rank=0, world_size=1
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_iql_checkpoint_restores_networks_and_rank_zero_state(
    tmp_path, checkpoint_group, asynchronous
):
    from rlinf.workers.actor.fsdp_iql_policy_worker import EmbodiedIQLFSDPPolicy

    worker = _cpu_checkpoint_manager(
        manager_type=EmbodiedIQLFSDPPolicy, asynchronous=asynchronous
    )
    worker._use_fsdp_wrap = False
    worker.critic_model = torch.nn.Linear(4, 4)
    worker.value_model = torch.nn.Linear(4, 1)
    worker.target_model = torch.nn.Linear(4, 4)
    worker.qf_optimizer = worker.vf_optimizer = None
    worker.qf_lr_scheduler = worker.vf_lr_scheduler = None
    worker.offline_data_loader = None
    worker._global_step, worker._data_epoch, worker._data_iter_offset = 5, 1, 2
    models = [
        worker.model,
        worker.critic_model,
        worker.value_model,
        worker.target_model,
    ]
    expected = [model.weight.detach().clone() for model in models]
    try:
        for rank in (1, 0):
            worker._rank = rank
            path = tmp_path / f"iql_rank_{rank}"
            assert (
                worker.save_checkpoint(str(path), 5, is_temporary=True) is asynchronous
            )
            if rank == 1:
                worker.wait_checkpoint()
                assert not (path / "iql_components").exists()
        with torch.no_grad():
            for model in models:
                model.weight.zero_()
        worker._global_step = worker._data_epoch = worker._data_iter_offset = 0
        worker.load_checkpoint(str(path))
        for model, weight in zip(models, expected):
            torch.testing.assert_close(model.weight, weight)
        assert (worker._global_step, worker._data_epoch, worker._data_iter_offset) == (
            5,
            1,
            2,
        )
        for directory in ("actor_policy", "critic", "value"):
            assert (
                path / directory / "local_shard_checkpoint/checkpoint_rank_0.pt"
            ).is_file()
            assert not (path / directory / "model_state_dict").exists()
    finally:
        worker.close_checkpoint()


def _make_sac_worker(*, asynchronous, device):
    from rlinf.data.storage.replay import TrajectoryReplayBuffer
    from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy

    worker = _cpu_checkpoint_manager(
        manager_type=EmbodiedSACFSDPPolicy, asynchronous=asynchronous
    )
    worker._rank = dist.get_rank()
    worker.device = device
    worker.model.to(device)
    worker.cfg = OmegaConf.create({"actor": {"fsdp_config": {"use_orig_params": True}}})
    worker.optimizer = torch.optim.SGD([worker.model.weight], lr=0.1)
    worker.lr_scheduler = torch.optim.lr_scheduler.StepLR(worker.optimizer, 2)
    worker.qf_optimizer = torch.optim.SGD([worker.model.bias], lr=0.2)
    worker.qf_lr_scheduler = torch.optim.lr_scheduler.StepLR(worker.qf_optimizer, 2)
    worker.alpha_optimizer = None
    worker.replay_buffer = TrajectoryReplayBuffer(seed=12)
    return worker


def _check_sac_target(tmp_path, device, mesh):
    from rlinf.hybrid_engines.fsdp import to_local_if_dtensor
    from rlinf.hybrid_engines.fsdp.strategy.base import FSDPStrategyBase

    for strategy_name, asynchronous in (("fsdp", False), ("fsdp2", True)):
        torch.manual_seed(42)
        worker = _make_sac_worker(asynchronous=asynchronous, device=device)
        worker._cfg.fsdp_config.strategy = strategy_name
        worker._strategy = FSDPStrategyBase.create(
            worker._cfg, dist.get_world_size(), mesh.get_group("fsdp")
        )
        target = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
        expected = {k: v.clone() for k, v in target.state_dict().items()}
        worker.target_model = _shard_model(target, strategy_name, device, mesh)
        path = tmp_path / strategy_name
        try:
            assert (
                worker.save_checkpoint(str(path), step=1, is_temporary=True)
                is asynchronous
            )
            worker.wait_checkpoint()
            saved = (
                path
                / "sac_components/target_model"
                / f"checkpoint_rank_{worker._rank}.pt"
            )
            torch.testing.assert_close(
                torch.load(saved, map_location="cpu", weights_only=True), expected
            )
            with torch.no_grad():
                for p in worker.target_model.parameters():
                    to_local_if_dtensor(p).zero_()
            worker.load_checkpoint(str(path))
            restored = worker._strategy.get_model_state_dict(
                worker.target_model, cpu_offload=False, full_state_dict=True
            )
            torch.testing.assert_close(
                {k: v.cpu() for k, v in restored.items()}, expected
            )
        finally:
            worker.close_checkpoint()
            worker.replay_buffer.close()


def test_sac_checkpoint_restores_full_target_on_each_rank(tmp_path):
    _run_two_ranks(tmp_path, _check_sac_target)


def test_sac_async_checkpoint_restores_temperature_target_and_replay(
    tmp_path, checkpoint_group
):
    worker = _make_sac_worker(asynchronous=True, device=torch.device("cpu"))
    worker.entropy_temp = torch.nn.Linear(1, 1)
    worker.alpha_optimizer = torch.optim.SGD(worker.entropy_temp.parameters(), lr=0.3)
    worker.alpha_lr_scheduler = torch.optim.lr_scheduler.StepLR(
        worker.alpha_optimizer, 2
    )
    worker.target_model = torch.nn.Linear(4, 4)
    models = [worker.model, worker.entropy_temp, worker.target_model]
    expected = [model.weight.detach().clone() for model in models]
    try:
        assert worker.save_checkpoint(str(tmp_path), 1)
        worker.replay_buffer.seed = 99
        with torch.no_grad():
            for model in models:
                model.weight.zero_()
        worker.load_checkpoint(str(tmp_path))
        for model, weight in zip(models, expected):
            torch.testing.assert_close(model.weight, weight)
        assert worker.replay_buffer.seed == 12
        assert (tmp_path / "sac_components/alpha/dcp_checkpoint").is_dir()
        assert not (tmp_path / "sac_components/alpha/model_state_dict").exists()
    finally:
        worker.close_checkpoint()
        worker.replay_buffer.close()


def test_vlm_sft_async_checkpoint_restores_data_position(tmp_path, checkpoint_group):
    from rlinf.workers.sft.fsdp_vlm_sft_worker import FSDPVlmSftWorker

    worker = _cpu_checkpoint_manager(manager_type=FSDPVlmSftWorker)
    worker._rank = 0
    worker.data_loader = range(5)
    worker._data_epoch, worker._data_iter_offset = 3, 2
    try:
        assert worker.save_checkpoint(str(tmp_path), 8, is_temporary=True)
        assert (tmp_path / "data_state.json").is_file()
        worker._data_epoch = worker._data_iter_offset = 0
        worker.load_checkpoint(str(tmp_path))
        assert worker._data_epoch == 3
        assert next(worker.data_iter) == 2
        assert not (tmp_path / "model_state_dict").exists()
    finally:
        worker.close_checkpoint()


def _check_cuda_staging(save_dir, device, mesh):
    from torch.distributed import checkpoint as dcp
    from torch.distributed._shard.sharded_tensor import ShardedTensor
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict
    from torch.distributed.fsdp import CPUOffload, fully_shard
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.tensor import DTensor

    from rlinf.hybrid_engines.fsdp.strategy.checkpoint import (
        CheckpointWriter,
        FSDPAsyncStagingPool,
        FSDPCheckpointTask,
    )

    rank = dist.get_rank()
    gloo_pg = dist.new_group(backend="gloo")
    pool = FSDPAsyncStagingPool(pin_memory=True, pin_memory_min_bytes=1)

    models = [
        ("fsdp2", fully_shard(nn.Linear(8, 4).to(device), mesh=mesh), DTensor),
        (
            "fsdp1_mesh",
            FSDP(nn.Linear(8, 4).to(device), device_mesh=mesh, use_orig_params=True),
            DTensor,
        ),
        (
            "fsdp1_nomesh",
            FSDP(nn.Linear(8, 4).to(device), use_orig_params=True),
            ShardedTensor,
        ),
    ]

    for tag, model, expected_cls in models:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        model(torch.randn(2, 8, device=device)).sum().backward()
        opt.step()
        opt.zero_grad()
        msd, osd = get_state_dict(
            model,
            opt,
            options=StateDictOptions(full_state_dict=False, cpu_offload=False),
        )
        staged = pool.stage_checkpoint_state(
            {"model": msd, "optimizers": osd}, namespace=tag
        )
        for val in staged["model"].values():
            assert isinstance(val, expected_cls), (
                f"{tag}: expected {expected_cls}, got {type(val)}"
            )
            if isinstance(val, DTensor):
                assert val.device.type == "cpu", (
                    f"{tag}: DTensor stayed on {val.device}"
                )
                assert val.to_local().device.type == "cpu", (
                    f"{tag}: DTensor local on {val.to_local().device}"
                )
            else:
                assert all(
                    sh.tensor.device.type == "cpu" for sh in val.local_shards()
                ), f"{tag}: ShardedTensor shard not on CPU"
        dcp.save(
            {"fsdp_checkpoint": staged},
            storage_writer=dcp.FileSystemWriter(os.path.join(save_dir, tag)),
            process_group=gloo_pg,
        )

    # After backward, native CPU offload parks shards on the host even though
    # FSDP1 unshards on the accelerator during a full export.
    torch.manual_seed(42)
    layer = nn.Linear(8, 4)
    expected = {k: v.clone() for k, v in layer.state_dict().items()}
    model = FSDP(
        layer,
        device_id=rank,
        use_orig_params=True,
        cpu_offload=CPUOffload(offload_params=True),
    )
    model(torch.randn(2, 8, device=device)).sum().backward()
    assert all(p.device.type == "cpu" for p in model.parameters())
    for asynchronous in (False, True):
        task = (
            FSDPCheckpointTask(pin_memory=True, thread_count=1)
            if asynchronous
            else None
        )
        path = os.path.join(save_dir, f"full_{asynchronous}.pt")
        if task is not None:
            task.start()
        try:
            CheckpointWriter(save_dir, task).write_full(model, path, torch.save)
        finally:
            if task is not None:
                task.close()
        if rank == 0:
            saved = torch.load(path, weights_only=True)
            torch.testing.assert_close(saved, expected)


def test_fsdp_staging_keeps_cuda_shards_on_cpu_and_dcp_saves(tmp_path: Path):
    _run_two_ranks(tmp_path, _check_cuda_staging, cuda_only=True)


def test_incomplete_checkpoint_never_evicts_complete_and_same_step_invalidates(
    tmp_path: Path,
):
    pytest.importorskip("pandas")
    from rlinf.runners.reasoning_runner import ReasoningRunner
    from rlinf.runners.supermimic_runner import _RUNNER_STATE, SuperMimicRunner

    # 1. ReasoningRunner: half-written step 110 (both legacy and .in_progress) must not evict step 100.
    runner = ReasoningRunner.__new__(ReasoningRunner)
    runner.critic = None
    runner._checkpoint_manager = CheckpointManager(
        max_ckpt_to_keep=2, is_complete_fn=runner._is_complete_checkpoint
    )
    runner.cfg = OmegaConf.create(
        {
            "runner": {
                "output_dir": str(tmp_path / "reason"),
                "experiment_name": "exp",
                "max_ckpt_to_keep": 2,
            }
        }
    )

    class _FakeDataloader:
        def state_dict(self):
            return {"step": runner.global_steps}

    runner.train_dataloader = _FakeDataloader()

    def _fake_actor_save(path: str, step: int, is_temporary: bool = False):
        os.makedirs(path, exist_ok=True)
        handle = MagicMock()
        handle.wait.return_value = [False]
        return handle

    runner.actor = MagicMock()
    runner.actor.save_checkpoint.side_effect = _fake_actor_save

    ckpt_root = tmp_path / "reason" / "exp" / "checkpoints"
    runner.global_steps = 100
    runner._save_checkpoint()
    assert runner._is_complete_checkpoint(str(ckpt_root / "global_step_100"))

    # Half-written step 110 (missing data/data.pt)
    half_110 = ckpt_root / "global_step_110"
    (half_110 / "actor").mkdir(parents=True)
    assert not runner._is_complete_checkpoint(str(half_110))

    # Saving step 105 with max_ckpt_to_keep=2 must keep complete step 100 (not count 110).
    runner.global_steps = 105
    runner._save_checkpoint()
    assert (ckpt_root / "global_step_100").is_dir()
    assert (ckpt_root / "global_step_105").is_dir()

    # A failed retry leaves the old cursor behind, but the step is incomplete.
    def _failing_actor_save(path: str, step: int, is_temporary: bool = False):
        raise RuntimeError("save crashed")

    runner.actor.save_checkpoint.side_effect = _failing_actor_save
    runner.global_steps = 100
    with pytest.raises(RuntimeError, match="save crashed"):
        runner._save_checkpoint()
    assert (ckpt_root / "global_step_100" / "data" / "data.pt").is_file()
    assert not runner._is_complete_checkpoint(str(ckpt_root / "global_step_100"))

    # 2. SuperMimicRunner: half-written step 110 does not evict step 100 and is skipped by _latest_checkpoint.
    sm = SuperMimicRunner.__new__(SuperMimicRunner)
    sm.cfg = OmegaConf.create(
        {
            "runner": {
                "logger": {"log_path": str(tmp_path / "sm"), "experiment_name": "exp"},
                "max_ckpt_to_keep": 2,
            }
        }
    )
    sm.anchor = 1.0
    sm.env_steps = 10
    sm.logger = MagicMock()
    sm._checkpoint_manager = CheckpointManager(
        max_ckpt_to_keep=2, is_complete_fn=sm._is_complete_checkpoint
    )
    sm.actor = MagicMock()
    sm.env = MagicMock()
    sm.actor.save_checkpoint.return_value = MagicMock(wait=lambda: [False])
    sm.env.save_checkpoint.return_value = MagicMock(wait=lambda: None)

    sm_root = Path(sm._checkpoint_root())
    sm.global_step = 100
    sm._save_checkpoint()
    (sm_root / "global_step_110" / "actor").mkdir(parents=True)
    assert sm._latest_checkpoint() == str(sm_root / "global_step_100")

    sm.global_step = 105
    sm._save_checkpoint()
    assert (sm_root / "global_step_100").is_dir()
    assert (sm_root / "global_step_105").is_dir()
    assert sm._latest_checkpoint() == str(sm_root / "global_step_105")

    # Auto resume skips the failed retry even with the old runner state present.
    sm.actor.save_checkpoint.side_effect = RuntimeError("mid-save crash")
    sm.global_step = 105
    with pytest.raises(RuntimeError, match="mid-save crash"):
        sm._save_checkpoint()
    assert (sm_root / "global_step_105" / _RUNNER_STATE).is_file()
    assert sm._latest_checkpoint() == str(sm_root / "global_step_100")


@pytest.mark.parametrize("checkpoint_format", ["dcp", "local_shard"])
def test_async_components_isolate_full_ema_extra_and_sibling_state(
    tmp_path, monkeypatch, checkpoint_format
):
    from threading import Event

    from torch.distributed import checkpoint as dcp

    from rlinf.hybrid_engines.fsdp.ema import FSDPEMA
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    class TwoModels(FSDPModelManager):
        def save_checkpoint(self, save_path, step=0, is_temporary=False):
            with self._checkpoint_writer(save_path, is_temporary) as writer:
                self._save_model_checkpoint(
                    writer, self.optimizer, self.lr_scheduler, checkpoint_format
                )
                self._strategy.save_checkpoint(
                    self.critic,
                    self.critic_opt,
                    [],
                    os.path.join(save_path, "critic"),
                    checkpoint_format=checkpoint_format,
                    writer=writer,
                    save_full_model_weights=writer.save_full_model_weights,
                )
                writer.write_extra(
                    {"running": self.model.running, "step": step},
                    os.path.join(save_path, "extra.pt"),
                )
            return writer.pending

        def load_checkpoint(self, load_path):
            self._load_model_checkpoint(
                load_path, self.optimizer, self.lr_scheduler, checkpoint_format
            )
            self._strategy.load_checkpoint(
                self.critic,
                self.critic_opt,
                [],
                os.path.join(load_path, "critic"),
                checkpoint_format=checkpoint_format,
            )
            self.restored = torch.load(Path(load_path) / "extra.pt", weights_only=True)

    mgr = _cpu_checkpoint_manager(manager_type=TwoModels)
    mgr.model.register_buffer("running", torch.tensor([5.0]))
    mgr.critic = torch.nn.Linear(4, 4)
    mgr.critic.register_buffer("running", torch.tensor([12.0]))
    mgr.critic_opt = torch.optim.SGD(mgr.critic.parameters(), lr=0.2)
    mgr.ema = FSDPEMA(mgr.model, decay=0.9, device_mode="cpu")
    mgr.ema.params["weight"].fill_(42.0)
    raw = mgr.model.weight.detach().clone()
    gate = Event()
    original_save = dcp.save
    original_torch_save = torch.save

    def delayed_save(*args, **kwargs):
        assert gate.wait(timeout=20)
        return original_save(*args, **kwargs)

    def delayed_torch_save(obj, path, *args, **kwargs):
        if isinstance(path, str) and path.endswith(".pt"):
            assert gate.wait(timeout=20)
        return original_torch_save(obj, path, *args, **kwargs)

    monkeypatch.setattr(dcp, "save", delayed_save)
    monkeypatch.setattr(torch, "save", delayed_torch_save)
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "group").as_uri(), rank=0, world_size=1
    )
    try:
        try:
            assert mgr.save_checkpoint(str(tmp_path), step=9)
            assert not mgr.poll_checkpoint()
            with torch.no_grad():
                mgr.model.running.fill_(8.0)
                mgr.critic.running.fill_(99.0)
                mgr.model.weight.zero_()
                mgr.ema.params["weight"].zero_()
        finally:
            gate.set()
        mgr.close_checkpoint()
        model_dir = tmp_path / "model_state_dict"
        saved = torch.load(model_dir / "full_weights.pt", weights_only=True)
        saved_raw = torch.load(model_dir / "raw_full_weights.pt", weights_only=True)
        assert saved["running"].item() == saved_raw["running"].item() == 5
        torch.testing.assert_close(saved_raw["weight"], raw)
        assert torch.all(saved["weight"] == 42)
        mgr.load_checkpoint(str(tmp_path))
        assert mgr.model.running.item() == 5
        assert mgr.critic.running.item() == 12
        assert mgr.restored["running"].item() == 5 and mgr.restored["step"] == 9
        torch.testing.assert_close(mgr.model.weight, raw)
        assert torch.all(mgr.ema.params["weight"] == 42)
    finally:
        mgr.close_checkpoint()
        dist.destroy_process_group()


def test_duplicate_checkpoint_path_cannot_overwrite_snapshot(tmp_path):
    manager = _cpu_checkpoint_manager()
    with pytest.raises(ValueError, match="unique checkpoint path"):
        with manager._checkpoint_writer(str(tmp_path), is_temporary=True) as writer:
            writer.write_extra({"step": 1}, str(tmp_path / "state.pt"))
            writer.write_extra({"step": 2}, str(tmp_path / "other/../state.pt"))
    assert torch.load(tmp_path / "state.pt", weights_only=True) == {"step": 1}
    assert manager.poll_checkpoint()


@pytest.mark.parametrize(
    ("max_steps", "duration", "resume_step"),
    [(1, None, 0), (6, "0:0:0:0", 0), (1, None, 1)],
    ids=["step-limit", "time-limit", "already-complete"],
)
def test_agentlightning_early_stop_closes_checkpoint_before_rollout(
    tmp_path, monkeypatch, max_steps, duration, resume_step
):
    pytest.importorskip("pandas")
    from rlinf.runners.agentlightning_runner import AgentLightningRLinfRunner
    from rlinf.scheduler import Channel
    from rlinf.utils.runner_utils import checkpoint_resume_step
    from rlinf.utils.timers import Timer

    cfg = OmegaConf.create(
        {
            "runner": {
                "output_dir": str(tmp_path),
                "experiment_name": "exp",
                "logger": {"logger_backends": []},
                "max_epochs": 3,
                "max_steps": max_steps,
                "save_interval": 1,
                "val_check_interval": -1,
            },
            "data": {"shuffle": False, "num_workers": 0, "rollout_batch_size": 1},
            "algorithm": {"kl_beta": 0, "recompute_logprobs": False},
        }
    )
    monkeypatch.setattr(Channel, "create", MagicMock())
    actor = MagicMock()
    actor.run_training.return_value.wait.return_value = [({}, [{}])]
    actor.save_checkpoint.return_value.wait.return_value = [True]
    rollout = MagicMock()
    runner = AgentLightningRLinfRunner(
        cfg=cfg,
        placement=SimpleNamespace(
            is_pipeline=False, is_collocated=False, is_auto=False
        ),
        train_dataset=[{"prompt": "a"}, {"prompt": "b"}],
        val_dataset=None,
        rollout=rollout,
        inference=None,
        actor=actor,
        store=None,
        adapter=None,
        agentlightning_rollout_worker=MagicMock(),
    )
    runner.global_steps = resume_step
    runner.run_timer = Timer(duration)
    path = tmp_path / "exp" / "checkpoints" / "global_step_1"

    def stop_server():
        if not resume_step:
            assert checkpoint_resume_step(str(path)) == 1
            assert (path / "data" / "data.pt").is_file()
        return MagicMock()

    rollout.http_server_stop.side_effect = stop_server
    runner.run()
    assert runner.global_steps == 1
    assert actor.run_training.call_count == 1 - resume_step
    rollout.http_server_stop.assert_called_once_with()
    actor.abort_checkpoint.assert_not_called()


def test_sft_eval_failure_leaves_pending_save_incomplete(tmp_path: Path):
    from rlinf.runners.sft_runner import SFTRunner
    from rlinf.utils.runner_utils import checkpoint_resume_step

    cfg = OmegaConf.create(
        {
            "runner": {
                "logger": {
                    "log_path": str(tmp_path),
                    "experiment_name": "sft",
                    "logger_backends": [],
                },
                "val_check_interval": 1,
                "save_interval": 1,
            }
        }
    )
    actor = MagicMock()
    actor.get_max_steps_per_epoch.return_value.wait.return_value = [1]
    actor.run_training.return_value.wait.return_value = [{}]
    actor.save_checkpoint.return_value.wait.return_value = [True]
    actor.run_eval.return_value.wait.side_effect = RuntimeError("evaluation failed")
    runner = SFTRunner(cfg, actor)

    with pytest.raises(RuntimeError, match="evaluation failed"):
        runner.run()
    actor.close_checkpoint.assert_not_called()
    path = tmp_path / "sft" / "checkpoints" / "global_step_1"
    with pytest.raises(RuntimeError, match="incomplete"):
        checkpoint_resume_step(str(path))

    actor.abort_checkpoint.assert_called_once_with()
    runner._checkpoint_manager.abort()
    actor.abort_checkpoint.assert_called_once_with()
    assert (path / ".in_progress").is_file()


@pytest.mark.parametrize("failure", ["poll", "wait", "close"])
def test_failed_checkpoint_cannot_publish_on_close_or_resume(tmp_path, failure):
    from rlinf.utils.runner_utils import checkpoint_resume_step

    manager = CheckpointManager(max_ckpt_to_keep=1)
    old = _make_step_dir(tmp_path, 1)
    path = _make_step_dir(tmp_path, 2)
    assert checkpoint_resume_step(str(old)) == 1
    worker = MagicMock()
    peer = MagicMock()
    for remote in [worker, peer]:
        remote.save_checkpoint.return_value.wait.return_value = [True]
        remote.close_checkpoint.return_value.wait.return_value = [None]
    if failure == "poll":
        worker.poll_checkpoint.return_value.wait.side_effect = OSError("disk full")
    elif failure == "wait":
        worker.wait_checkpoint.return_value.wait.side_effect = OSError("disk full")
    elif failure == "close":
        worker.close_checkpoint.return_value.wait.side_effect = OSError("disk full")
    if failure != "close":
        worker.abort_checkpoint.return_value.wait.side_effect = RuntimeError(
            "queue shutdown failed"
        )
    with manager.begin_save(str(path), step=2) as checkpoint:
        checkpoint.save_worker(worker, "actor")
        checkpoint.save_worker(peer, "critic")
        (path / "data").mkdir()
        (path / "data" / "data.pt").write_bytes(b"cursor")

    with pytest.raises(OSError, match="disk full"):
        getattr(manager, failure)()

    assert not manager.has_pending
    for remote in (worker, peer):
        if failure == "close":
            remote.close_checkpoint.assert_called_once_with()
        else:
            remote.abort_checkpoint.assert_called_once_with()
            remote.close_checkpoint.assert_not_called()
    manager.close()
    assert (path / ".in_progress").is_file()
    assert (path / "data" / "data.pt").is_file()
    assert old.exists()
    assert peer.abort_checkpoint.call_count + peer.close_checkpoint.call_count == 1
    with pytest.raises(RuntimeError, match="incomplete"):
        checkpoint_resume_step(str(path))


def test_failed_critic_save_drains_actor_on_transaction_exit(tmp_path):
    from rlinf.utils.runner_utils import checkpoint_resume_step

    path = _make_step_dir(tmp_path, 3)
    actor, critic = MagicMock(), MagicMock()
    actor.save_checkpoint.return_value.wait.return_value = [True]
    critic.save_checkpoint.return_value.wait.side_effect = OSError("critic failed")
    for worker in (actor, critic):
        worker.abort_checkpoint.return_value.wait.return_value = [None]

    manager = CheckpointManager()
    with pytest.raises(OSError, match="critic failed"):
        with manager.begin_save(str(path), step=3) as checkpoint:
            checkpoint.save_worker(actor, "actor")
            checkpoint.save_worker(critic, "critic")
    manager.close()
    for worker in (actor, critic):
        worker.abort_checkpoint.assert_called_once_with()
    with pytest.raises(RuntimeError, match="incomplete"):
        checkpoint_resume_step(str(path))
