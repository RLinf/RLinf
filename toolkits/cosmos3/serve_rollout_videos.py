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

"""Serve the saved videos and per-frame PPO metrics from one training run."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logdir",
        required=True,
        type=Path,
        help="Training run directory containing video/train",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Writable website directory; recorded videos are linked from the original run",
    )
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6012)
    parser.add_argument("--refresh-seconds", type=float, default=10)
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Write saved pages and data without starting HTTP",
    )
    args = parser.parse_args()
    if not args.logdir.is_dir():
        parser.error(f"Log directory does not exist: {args.logdir}")
    if not 0 <= args.port <= 65535:
        parser.error("Expected a port between 0 and 65535")
    if args.refresh_seconds <= 0:
        parser.error("Expected --refresh-seconds > 0")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from rlinf.utils.rollout_video_server import refresh_video_pages, serve_video_pages

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if args.export_only:
        refresh_video_pages(args.logdir, args.output_dir)
    else:
        serve_video_pages(
            args.logdir,
            bind=args.bind,
            port=args.port,
            refresh_seconds=args.refresh_seconds,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
