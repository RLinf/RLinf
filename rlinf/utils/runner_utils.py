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
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from functools import wraps
from typing import Any, Optional, Union

from rlinf.utils.checkpoint import parse_global_step_from_checkpoint_path
from rlinf.utils.logging import get_logger

logger = get_logger()

_GLOBAL_STEP_DIR_RE = re.compile(r"^global_step_(\d+)$")
TEMPORARY_CHECKPOINT_MARKER = ".temporary"
INCOMPLETE_CHECKPOINT_MARKER = ".in_progress"


def is_incomplete_checkpoint(checkpoint_dir: str) -> bool:
    """Return whether ``checkpoint_dir`` is currently being written."""
    return os.path.exists(os.path.join(checkpoint_dir, INCOMPLETE_CHECKPOINT_MARKER))


def mark_checkpoint_incomplete(checkpoint_dir: str) -> None:
    """Create ``checkpoint_dir`` and mark it as an in-progress write."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    with open(os.path.join(checkpoint_dir, INCOMPLETE_CHECKPOINT_MARKER), "w"):
        pass


def mark_checkpoint_complete(checkpoint_dir: str) -> None:
    """Remove the in-progress marker once ``checkpoint_dir`` is published."""
    marker_path = os.path.join(checkpoint_dir, INCOMPLETE_CHECKPOINT_MARKER)
    if os.path.exists(marker_path):
        os.remove(marker_path)


def is_complete_checkpoint(
    checkpoint_dir: str,
    extra_check: Optional[Callable[[str], bool]] = None,
) -> bool:
    """Return whether ``checkpoint_dir`` finished writing and passed ``extra_check``."""
    if is_incomplete_checkpoint(checkpoint_dir):
        return False
    if extra_check is not None:
        return bool(extra_check(checkpoint_dir))
    return True


def checkpoint_resume_step(checkpoint_dir: str) -> int:
    """Validate a training directory before any worker begins loading state."""
    step = parse_global_step_from_checkpoint_path(checkpoint_dir)
    if is_incomplete_checkpoint(checkpoint_dir):
        raise RuntimeError(
            f"Cannot resume from incomplete checkpoint {checkpoint_dir!r}."
        )
    actor_path = os.path.join(checkpoint_dir, "actor")
    if not os.path.isdir(actor_path):
        raise FileNotFoundError(
            f"Expected an actor checkpoint directory at {actor_path!r}."
        )
    return step


def abort_checkpoints_on_error(run: Callable) -> Callable:
    """Drain outstanding worker writes without publishing after a training error."""

    @wraps(run)
    def guarded(runner):
        try:
            return run(runner)
        except BaseException:
            runner._checkpoint_manager.abort()
            raise

    return guarded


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
    is_complete_fn: Optional[Callable[[str], bool]] = None,
) -> list[str]:
    """Delete older ``global_step_<N>`` directories beyond ``max_ckpt_to_keep``.

    Only complete, permanent directories strictly matching ``global_step_<digits>``
    inside ``checkpoints_dir`` are considered; temporary, in-progress, and
    incomplete directories are skipped so they never evict recoverable checkpoints.

    Args:
        checkpoints_dir: Path to the ``checkpoints`` directory.
        max_ckpt_to_keep: Maximum number of ``global_step_<N>`` checkpoints to
            retain. ``None`` or ``<= 0`` disables cleanup.
        keep_steps: Optional step numbers that must never be deleted (e.g. the
            checkpoint step that was just saved).
        is_complete_fn: Optional runner predicate returning whether a checkpoint
            directory is complete.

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
        if not is_complete_checkpoint(entry.path, extra_check=is_complete_fn):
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


def _checkpoint_statuses(results: Any) -> list[bool] | tuple[bool, ...]:
    if (
        not isinstance(results, (list, tuple))
        or not results
        or not all(isinstance(result, bool) for result in results)
    ):
        raise RuntimeError(
            f"Expected a boolean checkpoint status from every rank, got {results!r}."
        )
    return results


class CheckpointTransaction:
    """One runner save, open for submissions only inside ``begin_save()``."""

    def __init__(
        self,
        checkpoint_dir: str,
        step: int,
        is_temporary: bool,
        prune: bool,
    ) -> None:
        self._closed = False
        self.checkpoint_dir = checkpoint_dir
        self.step = step
        self.is_temporary = is_temporary
        self._prune = prune
        self._workers: dict[int, Any] = {}
        self._submitted = False

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError(
                "Expected an active checkpoint transaction, found a closed one."
            )

    def save_worker(self, worker: Any, path: str) -> None:
        """Capture one worker group's state under the checkpoint directory.

        Args:
            worker: Training worker group implementing the checkpoint RPCs.
            path: Worker subdirectory, for example ``actor`` or ``critic``.
        """
        self._check_open()
        try:
            directory = os.path.join(self.checkpoint_dir, path)
            os.makedirs(directory, exist_ok=True)
            results = worker.save_checkpoint(
                directory, self.step, is_temporary=self.is_temporary
            ).wait()
            if any(_checkpoint_statuses(results)):
                self._workers[id(worker)] = worker
        except BaseException:
            # A failed RPC can leave writes running on other ranks.
            self._workers[id(worker)] = worker
            self._closed = True
            raise
        self._submitted = True


class CheckpointManager:
    """Coordinate sync and async checkpoint completion, pruning, and shutdown."""

    def __init__(
        self,
        max_ckpt_to_keep: Optional[int] = None,
        is_complete_fn: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self.max_ckpt_to_keep = max_ckpt_to_keep
        self.is_complete_fn = is_complete_fn
        self._active: CheckpointTransaction | None = None
        self._pending: CheckpointTransaction | None = None
        self._async_workers: dict[int, Any] = {}

    @contextmanager
    def begin_save(
        self,
        checkpoint_dir: str,
        step: int,
        *,
        is_temporary: bool = False,
        prune: bool = True,
    ) -> Iterator[CheckpointTransaction]:
        """Finish the previous save and track this step's worker writes.

        Args:
            checkpoint_dir: Directory for this checkpoint.
            step: Completed training step passed to every worker.
            is_temporary: Skip optional exports for a temporary recovery point.
            prune: Whether this save participates in step retention.

        Yields:
            A transaction that publishes on successful exit or after pending writes.
        """
        if self._active is not None:
            raise RuntimeError(
                "Expected one checkpoint transaction, found a nested save."
            )
        self.wait()
        checkpoint = CheckpointTransaction(
            os.path.normpath(checkpoint_dir), step, is_temporary, prune
        )
        mark_checkpoint_incomplete(checkpoint.checkpoint_dir)
        mark_temporary_checkpoint(checkpoint.checkpoint_dir, is_temporary)
        self._active = checkpoint
        try:
            yield checkpoint
            checkpoint._check_open()
            if not checkpoint._submitted:
                raise RuntimeError("Expected at least one checkpoint worker, got none.")
        except BaseException:
            self.abort()
            raise
        finally:
            checkpoint._closed = True
            self._active = None

        if checkpoint._workers:
            self._async_workers.update(checkpoint._workers)
            self._pending = checkpoint
        else:
            self._commit(checkpoint)

    def _commit(self, checkpoint: CheckpointTransaction) -> None:
        mark_checkpoint_complete(checkpoint.checkpoint_dir)
        if not checkpoint._prune:
            return
        root = os.path.dirname(checkpoint.checkpoint_dir)
        cleanup_temporary_checkpoints(root, before_step=checkpoint.step)
        if not checkpoint.is_temporary:
            cleanup_old_checkpoints(
                root,
                self.max_ckpt_to_keep,
                keep_steps={checkpoint.step},
                is_complete_fn=self.is_complete_fn,
            )

    @property
    def has_pending(self) -> bool:
        """Return whether an async checkpoint save is currently in flight."""
        return self._pending is not None

    def poll(self) -> bool:
        """Publish the pending checkpoint once every rank finishes writing."""
        pending, self._pending = self._pending, None
        if pending is None:
            return True
        for worker in pending._workers.values():
            results = worker.poll_checkpoint().wait()
            if not all(_checkpoint_statuses(results)):
                self._pending = pending
                return False
        self._commit(pending)
        return True

    def wait(self) -> None:
        """Wait for the pending save without releasing reusable worker queues."""
        pending, self._pending = self._pending, None
        if pending is not None:
            for worker in pending._workers.values():
                worker.wait_checkpoint().wait()
            self._commit(pending)

    def abort(self) -> None:
        """Leave the incomplete marker in place and preserve the training exception."""
        if self._active is not None:
            self._active._closed = True
            self._async_workers.update(self._active._workers)
            self._active = None
        self._pending = None
        try:
            self.close()
        except BaseException:
            logger.exception(
                "Failed to shut down checkpoint workers after a training error."
            )

    def close(self) -> None:
        """Terminate every queue, publishing only if all ranks completed successfully."""
        if self._active is not None:
            raise RuntimeError(
                "Expected to close after saving, found an open transaction."
            )
        pending, self._pending = self._pending, None
        workers, self._async_workers = self._async_workers, {}
        first_error = None
        for worker in workers.values():
            try:
                worker.close_checkpoint().wait()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error
        if pending is not None:
            self._commit(pending)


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
