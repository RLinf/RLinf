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

"""Lightweight local/remote asset resolver matching ``openpi.shared.download``."""

from __future__ import annotations

import concurrent.futures
import logging
import os
import pathlib
import shutil
import stat
import time
import urllib.parse

_OPENPI_DATA_HOME = "OPENPI_DATA_HOME"
DEFAULT_CACHE_DIR = "~/.cache/openpi"

logger = logging.getLogger(__name__)


def get_cache_dir() -> pathlib.Path:
    cache_dir = (
        pathlib.Path(os.getenv(_OPENPI_DATA_HOME, DEFAULT_CACHE_DIR))
        .expanduser()
        .resolve()
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    _set_folder_permission(cache_dir)
    return cache_dir


def _remove_path(path: pathlib.Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def maybe_download(url: str, *, force_download: bool = False, **kwargs) -> pathlib.Path:
    """Resolve a local path or download a remote URI into the OpenPI cache dir."""
    parsed = urllib.parse.urlparse(url)

    # Short-circuit local paths without touching fsspec or cache directories.
    if parsed.scheme == "":
        path = pathlib.Path(url).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"File not found at {url}")
        return path.resolve()

    cache_dir = get_cache_dir()
    cache_entry = cache_dir / parsed.netloc / parsed.path.strip("/")

    if cache_entry.exists() and not force_download:
        return cache_entry.resolve()

    try:
        import filelock
    except ImportError as exc:
        raise ImportError(
            f"Asset {url!r} was not found in cache ({cache_entry}) and `filelock` "
            "is not installed to download remote URIs. Run "
            "`bash requirements/embodied/download_assets.sh --assets openpi` "
            "or install `filelock` and `fsspec[gcs]`."
        ) from exc

    try:
        lock_path = cache_entry.parent / f"{cache_entry.name}.lock"
        scratch_path = cache_entry.parent / f"{cache_entry.name}.partial"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with filelock.FileLock(lock_path):
            _ensure_permissions(lock_path)
            if force_download and cache_entry.exists():
                logger.info(
                    "Removing cached entry for forced download: %s", cache_entry
                )
                _remove_path(cache_entry)
            elif cache_entry.exists():
                return cache_entry.resolve()

            logger.info("Downloading %s to %s", url, cache_entry)
            _remove_path(scratch_path)
            try:
                _download_fsspec(url, scratch_path, **kwargs)
                shutil.move(str(scratch_path), str(cache_entry))
            except BaseException:
                _remove_path(scratch_path)
                raise
            _ensure_permissions(cache_entry)
    except PermissionError as exc:
        raise PermissionError(
            f"Local file permission error while downloading {url}. "
            f"Please retry after removing cached data: `rm -rf {cache_entry}*`"
        ) from exc

    return cache_entry.resolve()


def _download_fsspec(url: str, local_path: pathlib.Path, **kwargs) -> None:
    try:
        import fsspec
    except ImportError as exc:
        raise ImportError(
            f"Downloading remote asset {url!r} requires `fsspec` (and `gcsfs` "
            "for gs:// URIs). Alternatively, pre-download OpenPI assets with "
            "`bash requirements/embodied/download_assets.sh --assets openpi`."
        ) from exc

    fs, _ = fsspec.core.url_to_fs(url, **kwargs)
    info = fs.info(url)
    is_dir = info["type"] == "directory" or (
        info.get("size") == 0 and info["name"].endswith("/")
    )
    total_size = fs.du(url) if is_dir else info.get("size")

    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = None

    if tqdm is None:
        fs.get(url, str(local_path), recursive=is_dir)
        return

    with tqdm(total=total_size, unit="iB", unit_scale=True, unit_divisor=1024) as pbar:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(fs.get, url, str(local_path), recursive=is_dir)
            while not future.done():
                current_size = sum(
                    f.stat().st_size
                    for f in [*local_path.rglob("*"), local_path]
                    if f.is_file()
                )
                pbar.update(max(0, current_size - pbar.n))
                time.sleep(1)
            future.result()
            if total_size is not None:
                pbar.update(max(0, total_size - pbar.n))


def _set_permission(path: pathlib.Path, target_permission: int) -> None:
    try:
        if path.stat().st_mode & target_permission == target_permission:
            return
        path.chmod(target_permission)
    except PermissionError:
        pass


def _set_folder_permission(folder_path: pathlib.Path) -> None:
    _set_permission(folder_path, stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)


def _ensure_permissions(path: pathlib.Path) -> None:
    cache_dir = get_cache_dir()
    try:
        relative_path = path.relative_to(cache_dir)
    except ValueError:
        return

    moving_path = cache_dir
    for part in relative_path.parts:
        candidate = moving_path / part
        if candidate.is_dir():
            _set_folder_permission(candidate)
        moving_path = candidate

    file_rw = (
        stat.S_IRUSR
        | stat.S_IWUSR
        | stat.S_IRGRP
        | stat.S_IWGRP
        | stat.S_IROTH
        | stat.S_IWOTH
    )

    def _set_file_permission(file_path: pathlib.Path) -> None:
        if file_path.stat().st_mode & 0o100:
            _set_permission(
                file_path, file_rw | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
            )
        else:
            _set_permission(file_path, file_rw)

    if path.is_file():
        _set_file_permission(path)
        return

    for root, dirs, files in os.walk(str(path)):
        root_path = pathlib.Path(root)
        for file in files:
            _set_file_permission(root_path / file)
        for directory in dirs:
            _set_folder_permission(root_path / directory)
