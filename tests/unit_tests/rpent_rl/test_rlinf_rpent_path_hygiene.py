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

"""Verify RLinf RPent configs, scripts, and docs have no cluster path leaks."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cluster shared path", re.compile(r"/mnt/public/")),
    ("cluster shm stage path", re.compile(r"/dev/shm/rpent_h100")),
    ("personal username", re.compile(r"\bxzxuan\b")),
    ("internal project codename", re.compile(r"\bpear80\b", re.IGNORECASE)),
    ("internal env hostname", re.compile(r"\bhenv_\d+\b", re.IGNORECASE)),
    ("internal cluster range", re.compile(r"\bh1\.\.h16\b", re.IGNORECASE)),
    ("internal harness codename", re.compile(r"\bharness-v2-rl\b", re.IGNORECASE)),
    (
        "private cluster HTTP IP",
        re.compile(r"http://(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d+\.\d+"),
    ),
)

_SCAN_SUFFIXES = frozenset({".py", ".yaml", ".yml", ".sh", ".md", ".txt"})


def test_rlinf_rpent_examples_have_no_hardcoded_cluster_paths_or_internal_ips() -> None:
    targets = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README.zh-CN.md",
        *sorted((REPO_ROOT / "examples/agent/rpent").rglob("*")),
    ]
    hits: list[str] = []
    for path in targets:
        if not path.is_file() or path.suffix not in _SCAN_SUFFIXES:
            continue
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for label, pattern in _FORBIDDEN_PATTERNS:
            for match in pattern.finditer(text):
                line_no = text.count("\n", 0, match.start()) + 1
                hits.append(
                    f"{path.relative_to(REPO_ROOT)}:{line_no} ({label}: {match.group(0)})"
                )
    assert not hits, "Forbidden cluster paths/IPs/codenames found:\n" + "\n".join(hits)
