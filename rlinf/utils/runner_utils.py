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
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Optional, Union

from rlinf.utils.logging import get_logger

logger = get_logger()

_GLOBAL_STEP_DIR_RE = re.compile(r"^global_step_(\d+)$")
TEMPORARY_CHECKPOINT_MARKER = ".temporary"


def is_temporary_checkpoint(checkpoint_dir: str) -> bool:
    """Return whether ``checkpoint_dir`` is marked as a temporary checkpoint."""
    return os.path.exists(os.path.join(checkpoint_dir, TEMPORARY_CHECKPOINT_MARKER))


def mark_temporary_checkpoint(checkpoint_dir: str, is_temporary: bool) -> None:
    """Create or clear the temporary marker file in ``checkpoint_dir``."""
    marker_path = os.path.join(checkpoint_dir, TEMPORARY_CHECKPOINT_MARKER)
    if is_temporary:
        os.makedirs(checkpoint_dir, exist_ok=True)
        with open(marker_path, "w"):
            pass
    elif os.path.exists(marker_path):
        os.remove(marker_path)


def cleanup_temporary_checkpoints(
    checkpoints_dir: str,
    before_step: int,
) -> list[str]:
    """Delete temporary ``global_step_<N>`` directories strictly older than ``before_step``.

    Called only after a newer temporary or permanent checkpoint at ``before_step``
    has completed, leaving permanent checkpoints untouched.

    Args:
        checkpoints_dir: Path to the ``checkpoints`` directory.
        before_step: Step number of the newly completed checkpoint.

    Returns:
        List of deleted temporary checkpoint directory paths.
    """
    if not os.path.isdir(checkpoints_dir):
        return []

    deleted_paths: list[str] = []
    for entry in os.scandir(checkpoints_dir):
        if not entry.is_dir(follow_symlinks=False):
            continue
        match = _GLOBAL_STEP_DIR_RE.match(entry.name)
        if match is None:
            continue
        step_num = int(match.group(1))
        if step_num >= before_step or not is_temporary_checkpoint(entry.path):
            continue
        try:
            shutil.rmtree(entry.path)
            deleted_paths.append(entry.path)
            logger.info(
                f"Removed superseded temporary checkpoint global_step_{step_num} "
                f"at {entry.path} after global_step_{before_step} completed."
            )
        except OSError as exc:
            logger.warning(f"Failed to remove temporary checkpoint {entry.path}: {exc}")

    return deleted_paths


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
        if is_temporary_checkpoint(entry.path):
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


@dataclass
class _PendingCheckpoint:
    """Deferred completion callback and pruning for async checkpoints."""

    workers: list[Any]
    checkpoints_dir: str
    max_ckpt_to_keep: Optional[int]
    keep_steps: set[int]
    step: Optional[int] = None
    is_temporary: bool = False
    on_complete: Optional[Callable[[], None]] = None
    prune: bool = True

    def poll(self) -> bool:
        """Commit and return True if every async worker has finished writing."""
        for worker in self.workers:
            results = worker.poll_async_checkpoint().wait()
            if not all(results):
                return False
        self.commit()
        return True

    def finalize(self, terminate: bool = False) -> None:
        """Block until every worker finishes writing, then commit."""
        for worker in self.workers:
            worker.finalize_async_checkpoint(blocking=True, terminate=terminate).wait()
        self.commit()

    def commit(self) -> None:
        """Publish completion markers and prune superseded checkpoints."""
        if self.on_complete is not None:
            self.on_complete()
        if self.step is not None:
            cleanup_temporary_checkpoints(
                self.checkpoints_dir,
                before_step=self.step,
            )
        if self.prune and not self.is_temporary:
            cleanup_old_checkpoints(
                self.checkpoints_dir,
                self.max_ckpt_to_keep,
                keep_steps=self.keep_steps,
            )


class CheckpointManager:
    """Coordinate sync and async checkpoint completion, pruning, and shutdown."""

    def __init__(
        self,
        max_ckpt_to_keep: Optional[int] = None,
        enable_per_step_save: bool = False,
    ) -> None:
        self.max_ckpt_to_keep = max_ckpt_to_keep
        self.enable_per_step_save = enable_per_step_save
        self._pending: Optional[_PendingCheckpoint] = None
        self._async_workers: list[Any] = []

    @staticmethod
    def is_async_save_result(save_results: Any) -> bool:
        """Return whether a worker-group ``save_checkpoint`` call left async writes running."""
        return isinstance(save_results, (list, tuple)) and any(
            bool(result) for result in save_results
        )

    @property
    def has_pending(self) -> bool:
        """Return whether an async checkpoint save is currently in flight."""
        return self._pending is not None

    def poll(self) -> bool:
        """Poll any pending async checkpoint and commit it once all ranks finish."""
        if self._pending is None:
            return True
        if self._pending.poll():
            self._pending = None
            return True
        return False

    def finalize(self) -> None:
        """Block until any pending async checkpoint finishes and commits."""
        if self._pending is None:
            return
        pending = self._pending
        self._pending = None
        pending.finalize(terminate=False)

    def close(self) -> None:
        """Finalize pending saves and terminate async worker queues."""
        terminated_ids: set[int] = set()
        if self._pending is not None:
            pending = self._pending
            self._pending = None
            pending.finalize(terminate=True)
            terminated_ids.update(id(worker) for worker in pending.workers)
        for worker in self._async_workers:
            if id(worker) not in terminated_ids:
                worker.finalize_async_checkpoint(blocking=True, terminate=True).wait()
        self._async_workers.clear()

    def maybe_save(self, save_model: bool, save_fn: Callable[[bool], None]) -> None:
        """Poll any pending save, then trigger a permanent or temporary save."""
        self.poll()
        if save_model:
            save_fn(False)
        elif self.enable_per_step_save:
            save_fn(True)

    def register_save(
        self,
        *,
        checkpoints_dir: str,
        step: Optional[int],
        is_temporary: bool = False,
        async_workers: Iterable[Any] = (),
        on_complete: Optional[Callable[[], None]] = None,
        prune: bool = True,
        keep_steps: Optional[set[int]] = None,
    ) -> None:
        """Register a completed or in-flight save for commit and cleanup."""
        workers = list(async_workers)
        resolved_keep_steps = (
            set(keep_steps)
            if keep_steps is not None
            else ({step} if step is not None else set())
        )
        pending = _PendingCheckpoint(
            workers=workers,
            checkpoints_dir=checkpoints_dir,
            max_ckpt_to_keep=self.max_ckpt_to_keep,
            keep_steps=resolved_keep_steps,
            step=step,
            is_temporary=is_temporary,
            on_complete=on_complete,
            prune=prune,
        )
        if not workers:
            pending.commit()
            return
        known_ids = {id(worker) for worker in self._async_workers}
        for worker in workers:
            if id(worker) not in known_ids:
                self._async_workers.append(worker)
                known_ids.add(id(worker))
        self._pending = pending


class EarlyStopController:
    """Track validation metrics and decide whether to stop early."""

    def __init__(self, cfg: Any) -> None:
        self.enabled = cfg.get("enabled", False)
        self.patience = cfg.get("patience", 5)
        self.min_delta = cfg.get("min_delta", 0.001)
        self.monitor = cfg.get("monitor", "val_loss")

        self.counter = 0
        self.best_val_loss = float("inf")
        self.best_val_acc = 0.0

    def update(self, metrics: dict[str, float]) -> tuple[bool, bool]:
        """Return (should_stop, best_val_acc_improved)."""
        improved_for_monitor = False
        best_val_acc_improved = False

        if "val_loss" in metrics:
            val_loss = metrics["val_loss"]
            if val_loss < self.best_val_loss - self.min_delta:
                self.best_val_loss = val_loss
                if self.monitor == "val_loss":
                    improved_for_monitor = True

        if "val_accuracy" in metrics:
            val_acc = metrics["val_accuracy"]
            if val_acc > self.best_val_acc + self.min_delta:
                self.best_val_acc = val_acc
                best_val_acc_improved = True
                if self.monitor == "val_accuracy":
                    improved_for_monitor = True

        if not self.enabled:
            return False, best_val_acc_improved

        has_monitored_metrics = "val_loss" in metrics or "val_accuracy" in metrics
        if not has_monitored_metrics:
            return False, best_val_acc_improved

        if improved_for_monitor:
            self.counter = 0
        else:
            self.counter += 1
            logger.info(f"Early stop counter: {self.counter}/{self.patience}")

        if self.counter >= self.patience:
            logger.info(
                f"Early stopping triggered! No improvement for {self.patience} checks."
            )
            return True, best_val_acc_improved

        return False, best_val_acc_improved
