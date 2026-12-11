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

import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from omegaconf import OmegaConf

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

    def _fake_buffer_save(path: str, publish: bool = True):
        os.makedirs(path, exist_ok=True)
        filename = "data.pt" if publish else "data.pt.tmp"
        Path(path, filename).write_bytes(b"ok")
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
    def _failing_buffer_save(path: str, publish: bool = True):
        handle = MagicMock()
        handle.wait.side_effect = RuntimeError("disk full")
        return handle

    runner.rollout_buffer.save_checkpoint.side_effect = _failing_buffer_save
    runner.global_steps = 8
    with pytest.raises(RuntimeError, match="disk full"):
        runner._save_checkpoint()

    assert (ckpt_root / "global_step_4").is_dir()
    assert (ckpt_root / "global_step_6").is_dir()


def test_reasoning_runner_async_save_defers_publish_and_pruning(tmp_path: Path):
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
    runner.actor.poll_async_checkpoint.side_effect = _fake_poll

    runner.global_steps = 4
    runner._save_checkpoint()

    step4 = ckpt_root / "global_step_4"
    assert (step4 / "data" / "data.pt.tmp").is_file()
    assert not (step4 / "data" / "data.pt").exists()
    assert not runner._is_complete_checkpoint(str(step4))
    assert old_ckpt.is_dir()

    # Still in flight on rank 0 -> neither published nor pruned.
    runner._checkpoint_manager.poll()
    assert not (step4 / "data" / "data.pt").exists()
    assert old_ckpt.is_dir()

    # All ranks finished -> data.pt published atomically and old ckpt pruned.
    poll_state["results"] = [True, True]
    runner._checkpoint_manager.poll()
    assert (step4 / "data" / "data.pt").is_file()
    assert not (step4 / "data" / "data.pt.tmp").exists()
    assert runner._is_complete_checkpoint(str(step4))
    assert not old_ckpt.exists()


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

    def _fake_finalize(blocking: bool = True, terminate: bool = False):
        handle = MagicMock()
        handle.wait.return_value = [True]
        return handle

    def _fake_buffer_save(path: str, publish: bool = True):
        os.makedirs(path, exist_ok=True)
        filename = "data.pt" if publish else "data.pt.tmp"
        Path(path, filename).write_bytes(b"ok")
        handle = MagicMock()
        handle.wait.return_value = None
        return handle

    runner.actor = MagicMock()
    runner.actor.save_checkpoint.side_effect = _fake_actor_save
    runner.actor.finalize_async_checkpoint.side_effect = _fake_finalize
    runner.rollout_buffer = MagicMock()
    runner.rollout_buffer.save_checkpoint.side_effect = _fake_buffer_save

    ckpt_root = tmp_path / "exp" / "checkpoints"

    runner.global_steps = 2
    runner._save_checkpoint()
    assert (ckpt_root / "global_step_2" / "data" / "data.pt.tmp").is_file()
    assert not (ckpt_root / "global_step_2" / "data" / "data.pt").exists()

    # Starting step 4 finalizes step 2 first and leaves step 4 pending.
    runner.global_steps = 4
    runner._save_checkpoint()
    assert (ckpt_root / "global_step_2" / "data" / "data.pt").is_file()
    assert (ckpt_root / "global_step_4" / "data" / "data.pt.tmp").is_file()
    assert not (ckpt_root / "global_step_4" / "data" / "data.pt").exists()

    # Finalizing on exit publishes step 4 and prunes step 2.
    runner._checkpoint_manager.close()
    assert sorted(p.name for p in ckpt_root.iterdir()) == ["global_step_4"]
    assert (ckpt_root / "global_step_4" / "data" / "data.pt").is_file()


def test_checkpoint_manager_close_terminates_worker_after_poll_completed(
    tmp_path: Path,
):
    manager = CheckpointManager(max_ckpt_to_keep=2)
    worker = MagicMock()
    poll_handle = MagicMock()
    poll_handle.wait.return_value = [True]
    worker.poll_async_checkpoint.return_value = poll_handle

    finalize_handle = MagicMock()
    finalize_handle.wait.return_value = [True]
    worker.finalize_async_checkpoint.return_value = finalize_handle

    manager.register_save(
        checkpoints_dir=str(tmp_path),
        step=1,
        async_workers=[worker],
    )
    assert manager.has_pending
    assert manager.poll() is True
    assert not manager.has_pending

    # Even after poll() cleared _pending, close() must still terminate the worker queue.
    manager.close()
    worker.finalize_async_checkpoint.assert_called_once_with(
        blocking=True, terminate=True
    )

    # Repeated close() is a no-op.
    manager.close()
    worker.finalize_async_checkpoint.assert_called_once()


def test_validate_megatron_cfg_async_save_and_dist_ckpt_defaults():
    pytest.importorskip("megatron.core")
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
    assert sync_cfg.megatron.async_strategy == "mcore"
    assert sync_cfg.megatron.ckpt_fully_parallel_save_process_group == "dp"
    assert sync_cfg.megatron.dist_ckpt_strictness == "assume_ok_unexpected"
    assert sync_cfg.megatron.save_hf_ckpt is True

    async_cfg = validate_megatron_cfg(
        _base_cfg(use_dist_ckpt=True, ckpt_format="torch_dist", async_save=True)
    )
    assert async_cfg.megatron.save_hf_ckpt is True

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

    with pytest.raises(AssertionError, match="megatron.async_strategy"):
        validate_megatron_cfg(_base_cfg(async_strategy="invalid"))


def test_megatron_preprocess_common_state_dict_converts_dictconfig():
    pytest.importorskip("megatron.training")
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
    assert "param_state" not in processed["optimizer"]


@pytest.mark.parametrize("bad_value", [1, 0, "true", "false"])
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
    runner._checkpoint_manager = CheckpointManager(
        max_ckpt_to_keep=1, enable_per_step_save=True
    )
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
    runner._checkpoint_manager = CheckpointManager(
        max_ckpt_to_keep=2, enable_per_step_save=True
    )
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

    def _fake_finalize(blocking: bool = True, terminate: bool = False):
        handle = MagicMock()
        handle.wait.return_value = [True]
        return handle

    runner.actor = MagicMock()
    runner.actor.save_checkpoint.side_effect = _fake_actor_save
    runner.actor.poll_async_checkpoint.side_effect = _fake_poll
    runner.actor.finalize_async_checkpoint.side_effect = _fake_finalize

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
    assert sorted(p.name for p in ckpt_root.iterdir()) == ["global_step_2"]
    assert runner._is_complete_checkpoint(str(ckpt_root / "global_step_2"))

    # Step 3 permanent starts asynchronously; step 2 stays until step 3 finishes.
    poll_ready["ready"] = False
    runner.global_steps = 3
    runner._maybe_save_checkpoint(save_model=True)
    runner._checkpoint_manager.poll()
    assert sorted(p.name for p in ckpt_root.iterdir()) == [
        "global_step_2",
        "global_step_3",
    ]

    # Step 3 finishes -> step 2 temporary is removed, step 3 permanent remains.
    poll_ready["ready"] = True
    runner._checkpoint_manager.poll()
    assert sorted(p.name for p in ckpt_root.iterdir()) == ["global_step_3"]
    assert runner._is_complete_checkpoint(str(ckpt_root / "global_step_3"))
    assert not is_temporary_checkpoint(str(ckpt_root / "global_step_3"))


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
    mgr._async_save_in_flight = False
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


def test_fsdp_save_checkpoint_skips_full_weights_when_temporary(tmp_path: Path):
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    mgr = FSDPModelManager.__new__(FSDPModelManager)
    mgr.is_weight_offloaded = False
    mgr.is_optimizer_offloaded = False
    mgr.model = object()
    mgr.optimizer = object()
    mgr.lr_scheduler = object()
    mgr.ema = None
    mgr._cfg = OmegaConf.create({"fsdp_config": {"save_full_model_weights": True}})
    mgr._strategy = MagicMock()

    assert (
        mgr.save_checkpoint(str(tmp_path / "temp"), step=1, is_temporary=True) is False
    )
    assert (
        mgr._strategy.save_checkpoint.call_args.kwargs["save_full_model_weights"]
        is False
    )

    assert (
        mgr.save_checkpoint(str(tmp_path / "perm"), step=2, is_temporary=False) is False
    )
    assert (
        mgr._strategy.save_checkpoint.call_args.kwargs["save_full_model_weights"]
        is True
    )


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
    mgr._async_save_in_flight = False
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

    def _spy_finalize(blocking: bool = True, terminate: bool = False) -> bool:
        if not mgr._async_save_in_flight and not terminate:
            return True
        finalize_calls.append(blocking)
        mgr._async_save_in_flight = False
        return True

    monkeypatch.setattr(mgr, "finalize_async_checkpoint", _spy_finalize)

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
    assert mgr._async_save_in_flight is True

    # 2. Subsequent offload skips both buffer copy and async finalization wait.
    mgr.offload_megatron_optimizer()
    mgr.offload_model_weights_and_grad(offload_grad=True, offload_weight=True)
    assert buffer_alloc_or_reuse_calls == 1
    assert finalize_calls == []
    assert mgr.is_weight_offloaded is True
    assert mgr.is_optimizer_offloaded is True
    assert mgr._async_save_in_flight is True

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
    assert finalize_calls == [True]
    assert buffer_alloc_or_reuse_calls == 2
    assert torch.equal(module.weight.cpu_data, torch.full((2, 4), 3.0))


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
    mgr._async_save_in_flight = False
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
