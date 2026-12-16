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
from omegaconf import OmegaConf

from rlinf.utils.runner_utils import CheckpointManager, cleanup_old_checkpoints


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

    def _fake_actor_save(path: str, step: int):
        os.makedirs(path, exist_ok=True)
        Path(path, f"step_{step}.pt").write_bytes(b"ok")
        handle = MagicMock()
        handle.wait.return_value = None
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
