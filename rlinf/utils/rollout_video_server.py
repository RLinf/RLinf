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

"""Serve recorded PPO videos with byte-range seeking and refresh their pages."""

from __future__ import annotations

import json
import logging
import re
import threading
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit, urlunsplit

logger = logging.getLogger(__name__)


class VideoRequestHandler(SimpleHTTPRequestHandler):
    """Serve a single video directory, including HTTP byte ranges for seeking."""

    def __init__(self, *args, media_root=None, **kwargs):
        self.media_root = Path(media_root).resolve() if media_root is not None else None
        super().__init__(*args, **kwargs)

    def send_head(self):
        self._remaining = None
        root = Path(self.directory).resolve()
        url = urlsplit(self.path)
        decoded = unquote(url.path)
        requested = root / decoded.lstrip("/")
        path = requested.resolve()
        allowed_video = (
            self.media_root is not None
            and requested.is_symlink()
            and requested.parent.resolve().is_relative_to(root)
            and requested.suffix.lower() == ".mp4"
            and path.suffix.lower() == ".mp4"
            and path.is_relative_to(self.media_root)
            and path.is_file()
        )
        if ".." in Path(decoded).parts or not (
            path.is_relative_to(root) or allowed_video
        ):
            self.send_error(HTTPStatus.FORBIDDEN, "Path is outside the video directory")
            return None
        if path.is_dir():
            if not url.path.endswith("/"):
                self.send_response(HTTPStatus.MOVED_PERMANENTLY)
                self.send_header(
                    "Location", urlunsplit(url._replace(path=url.path + "/"))
                )
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            for name in ("index.html", "index.htm"):
                index = (path / name).resolve()
                if index.is_file() and index.is_relative_to(root):
                    path = index
                    break
            else:
                return self.list_directory(str(path))
        try:
            source = path.open("rb")
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None
        try:
            size = path.stat().st_size
            start, end = 0, size - 1
            range_header = self.headers.get("Range")
            if range_header:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
                if match is None or not any(match.groups()):
                    return self._invalid_range(source, size)
                first, last = match.groups()
                if first:
                    start = int(first)
                    end = min(int(last), size - 1) if last else size - 1
                else:
                    suffix = int(last)
                    if suffix == 0:
                        return self._invalid_range(source, size)
                    start = max(0, size - suffix)
                if start >= size or end < start:
                    return self._invalid_range(source, size)
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(HTTPStatus.OK)
            self._remaining = max(0, end - start + 1)
            self.send_header("Content-Type", self.guess_type(str(path)))
            self.send_header("Content-Length", str(self._remaining))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-cache")
            self.send_header(
                "Last-Modified", self.date_time_string(path.stat().st_mtime)
            )
            self.end_headers()
            source.seek(start)
            return source
        except Exception:
            source.close()
            raise

    def _invalid_range(self, source, size: int):
        source.close()
        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
        self.send_header("Content-Range", f"bytes */{size}")
        self.send_header("Content-Length", "0")
        self.end_headers()
        return None

    def copyfile(self, source, outputfile) -> None:
        remaining = self._remaining
        if remaining is None:
            return super().copyfile(source, outputfile)
        try:
            while remaining:
                data = source.read(min(64 * 1024, remaining))
                if not data:
                    break
                outputfile.write(data)
                remaining -= len(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, message: str, *args) -> None:
        logger.info("%s %s", self.address_string(), message % args)


def refresh_video_pages(
    logdir: str | Path, output_dir: str | Path | None = None
) -> list[Path]:
    """Export only completed videos; retain current pages while training advances."""
    from rlinf.utils import rollout_video

    source_root = Path(logdir).resolve() / "video/train"
    root = Path(output_dir).resolve() if output_dir is not None else source_root
    root.mkdir(parents=True, exist_ok=True)
    source_time = max(
        Path(__file__).stat().st_mtime_ns,
        Path(rollout_video.__file__).stat().st_mtime_ns,
        Path(rollout_video.__file__)
        .with_name("ppo_video_detail.html")
        .stat()
        .st_mtime_ns,
    )
    histories_by_step = {}
    exported = []
    for manifest_path in sorted(source_root.glob("seed_*/*.ppo_frames.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not manifest.get("ppo_annotated", False):
                continue
            stem = manifest_path.name.removesuffix(".ppo_frames.json")
            mp4_path = manifest_path.with_name(stem + ".mp4")
            target_directory = root / manifest_path.parent.name
            target_directory.mkdir(parents=True, exist_ok=True)
            target_video = target_directory / mp4_path.name
            if root != source_root:
                if target_video.is_symlink() or target_video.exists():
                    if target_video.resolve() != mp4_path.resolve():
                        raise ValueError(
                            f"Refusing to replace an unrelated output video: {target_video}."
                        )
                else:
                    try:
                        target_video.symlink_to(mp4_path.resolve())
                    except FileExistsError:
                        if target_video.resolve() != mp4_path.resolve():
                            raise
            outputs = [
                target_video.with_suffix(suffix)
                for suffix in (
                    ".ppo.html",
                    ".ppo_details.json",
                    ".ppo.csv",
                    ".ppo_summary.json",
                )
            ]
            required_time = max(source_time, manifest_path.stat().st_mtime_ns)
            if all(
                p.exists() and p.stat().st_mtime_ns >= required_time for p in outputs
            ):
                continue
            first_id = next(
                sample_id
                for frame in manifest["frames"]
                for sample_id in frame.get("sample_ids") or []
                if sample_id is not None
            )
            step = int(first_id[0])
            if step not in histories_by_step:
                directory = source_root / "ppo_metrics" / f"step_{step + 1:06d}"
                ranks = [
                    int(match.group(1))
                    for path in sorted(directory.glob("rank_*.jsonl"))
                    if (match := re.fullmatch(r"rank_(\d+)\.jsonl", path.name))
                ]
                if not ranks:
                    raise ValueError(
                        f"No completed actor metric shards found for rollout {step + 1}."
                    )
                histories_by_step[step] = rollout_video.load_video_metric_history(
                    Path(logdir), step, ranks
                )
            histories = histories_by_step[step]
            latest = {key: rows[-1] for key, rows in histories.items()}
            page = rollout_video.export_video_page(
                mp4_path, latest, histories, output_dir=target_directory
            )
            exported.append(page)
            logger.info("Saved PPO video details: %s", page)
        except (OSError, ValueError, KeyError, StopIteration) as error:
            logger.warning("PPO video page not ready for %s: %s", manifest_path, error)
    rollout_video.build_video_catalog(root)
    return exported


def serve_video_pages(
    logdir: str | Path,
    *,
    bind: str = "127.0.0.1",
    port: int = 6012,
    refresh_seconds: float = 10,
    output_dir: str | Path | None = None,
) -> None:
    """Serve a run's video details and discover later completed rollouts."""
    if refresh_seconds <= 0:
        raise ValueError("Expected refresh_seconds > 0.")
    source_root = Path(logdir).resolve() / "video/train"
    root = Path(output_dir).resolve() if output_dir is not None else source_root
    refresh_video_pages(logdir, output_dir)
    stopping = threading.Event()

    def refresh_loop():
        while not stopping.wait(refresh_seconds):
            try:
                refresh_video_pages(logdir, output_dir)
            except Exception:
                logger.exception("Unable to refresh PPO video catalog")

    server = ThreadingHTTPServer(
        (bind, port),
        partial(VideoRequestHandler, directory=str(root), media_root=source_root),
    )
    server.daemon_threads = True
    refresh_thread = threading.Thread(
        target=refresh_loop, name="ppo-video-catalog", daemon=True
    )
    refresh_thread.start()
    logger.info(
        "PPO video viewer: http://%s:%d/ (root=%s)", bind, server.server_port, root
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stopping.set()
        server.server_close()
        refresh_thread.join(timeout=5)
