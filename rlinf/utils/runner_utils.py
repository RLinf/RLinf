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

import os
import re
import shutil
import tempfile
from collections.abc import Iterable
from typing import Any, Optional, Union

from rlinf.utils.logging import get_logger

logger = get_logger()

_GLOBAL_STEP_DIR_RE = re.compile(r"^global_step_(\d+)$")


def safe_is_divisible(a, b):
    """a safe divisible check to allow b to be 0"""
    if a == 0 or b == 0:
        return False
    return a % b == 0


def check_progress(
    step: int,
    max_steps: int,
    val_check_interval: int,
    save_interval: int,
    limit_val_batches: Union[int, float, None],
    run_time_exceeded: bool = False,
):
    is_validation_enabled = limit_val_batches != 0 and val_check_interval > 0
    is_save_enabled = save_interval > 0
    is_train_end = step == max_steps

    if is_validation_enabled:
        assert save_interval < 0 or save_interval % val_check_interval == 0, (
            f"{save_interval=} must be divisible by {val_check_interval=}"
        )

    # run validation on the last step
    # or when we hit the val check interval
    run_val = (
        safe_is_divisible(step, val_check_interval) or is_train_end or run_time_exceeded
    )
    run_val &= is_validation_enabled

    # save model at save intervals or last step
    save_model = (
        safe_is_divisible(step, save_interval) or is_train_end or run_time_exceeded
    )
    # sometimes the user will provide a validation metric
    # to save against, so we need to run val when we save
    save_model &= is_save_enabled

    return run_val, save_model, is_train_end


def local_mkdir_safe(path):
    from filelock import FileLock

    if not os.path.isabs(path):
        working_dir = os.getcwd()
        path = os.path.join(working_dir, path)

    # Using hash value of path as lock file name to avoid long file name
    lock_filename = f"ckpt_{hash(path) & 0xFFFFFFFF:08x}.lock"
    lock_path = os.path.join(tempfile.gettempdir(), lock_filename)

    try:
        with FileLock(lock_path, timeout=60):  # Add timeout
            # make a new dir
            os.makedirs(path, exist_ok=True)
    except Exception as e:
        print(f"Warning: Failed to acquire lock for {path}: {e}")
        # Even if the lock is not acquired, try to create the directory
        os.makedirs(path, exist_ok=True)

    return path


def cleanup_old_checkpoints(
    checkpoints_dir: str,
    max_ckpt_to_keep: Optional[int],
    keep_steps: Optional[Iterable[int]] = None,
) -> list[str]:
    """Delete older ``global_step_<N>`` directories beyond ``max_ckpt_to_keep``.

    Only directories strictly matching ``global_step_<digits>`` inside
    ``checkpoints_dir`` are considered; other files or directories (such as
    ``best_model``) are left untouched.

    Args:
        checkpoints_dir: Path to the ``checkpoints`` directory.
        max_ckpt_to_keep: Maximum number of ``global_step_<N>`` checkpoints to
            retain. ``None`` or ``<= 0`` disables cleanup.
        keep_steps: Optional step numbers that must never be deleted (e.g. the
            checkpoint step that was just saved).

    Returns:
        List of deleted checkpoint directory paths.
    """
    if max_ckpt_to_keep is None or max_ckpt_to_keep <= 0:
        return []
    if not os.path.isdir(checkpoints_dir):
        return []

    protected_steps = {int(step) for step in keep_steps} if keep_steps else set()
    step_dirs: list[tuple[int, str]] = []
    for entry in os.scandir(checkpoints_dir):
        if not entry.is_dir(follow_symlinks=False):
            continue
        match = _GLOBAL_STEP_DIR_RE.match(entry.name)
        if match is not None:
            step_dirs.append((int(match.group(1)), entry.path))

    if len(step_dirs) <= max_ckpt_to_keep:
        return []

    # Keep the newest checkpoints by numeric step, always preserving protected_steps.
    step_dirs.sort(key=lambda item: item[0])
    protected = [item for item in step_dirs if item[0] in protected_steps]
    unprotected = [item for item in step_dirs if item[0] not in protected_steps]

    unprotected_keep_slots = max(max_ckpt_to_keep - len(protected), 0)
    to_delete = (
        unprotected[:-unprotected_keep_slots]
        if unprotected_keep_slots > 0
        else unprotected
    )

    deleted_paths: list[str] = []
    for step_num, path in to_delete:
        try:
            shutil.rmtree(path)
            deleted_paths.append(path)
            logger.info(
                f"Removed old checkpoint global_step_{step_num} at {path} "
                f"(max_ckpt_to_keep={max_ckpt_to_keep})."
            )
        except OSError as exc:
            logger.warning(f"Failed to remove old checkpoint {path}: {exc}")

    return deleted_paths


_MINIMIZE_METRIC_SUFFIXES = (
    "loss",
    "mae",
    "mse",
    "rmse",
    "perplexity",
    "error",
    "err",
)


def _default_monitor_mode(monitor: str) -> str:
    leaf = monitor.lower().rsplit("/", 1)[-1]
    if any(
        leaf == suffix or leaf.endswith(f"_{suffix}")
        for suffix in _MINIMIZE_METRIC_SUFFIXES
    ):
        return "min"
    return "max"


class EarlyStopController:
    """Track a configured validation metric and decide whether to stop early."""

    def __init__(self, cfg: Any) -> None:
        self.enabled = bool(cfg.get("enabled", False))
        self.patience = int(cfg.get("patience", 5))
        self.min_delta = float(cfg.get("min_delta", 0.001))
        self.monitor = str(cfg.get("monitor", "val_loss"))

        raw_mode = cfg.get("mode", None)
        if raw_mode is None:
            self.mode = _default_monitor_mode(self.monitor)
        else:
            mode_str = str(raw_mode).lower()
            if mode_str not in ("min", "max"):
                raise ValueError(
                    f"Expected early_stop.mode to be 'min' or 'max', got {raw_mode!r}."
                )
            self.mode = mode_str

        self.counter = 0
        self.stopped_early = False
        self.best_value = float("inf") if self.mode == "min" else float("-inf")

    def _is_better(self, value: float, best: float) -> bool:
        if self.mode == "min":
            return value < best - self.min_delta
        return value > best + self.min_delta

    def update(self, metrics: dict[str, float]) -> tuple[bool, bool]:
        """Update tracker with eval metrics and return ``(should_stop, is_best)``."""
        if self.monitor not in metrics:
            return False, False

        current = float(metrics[self.monitor])
        is_best = self._is_better(current, self.best_value)
        if is_best:
            self.best_value = current

        if not self.enabled:
            return False, is_best

        if is_best:
            self.counter = 0
        else:
            self.counter += 1
            logger.info(
                f"Early stop counter ({self.monitor}): {self.counter}/{self.patience}"
            )

        if self.counter >= self.patience:
            self.stopped_early = True
            logger.info(
                f"Early stopping triggered on '{self.monitor}'! "
                f"No improvement for {self.patience} checks."
            )
            return True, is_best

        return False, is_best
