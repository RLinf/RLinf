#!/usr/bin/env python3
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

"""Validate, harvest, and score the ``review-pr`` golden-bug benchmark.

Subcommands::

    validate                           check golden_bugs.json schema and caps
    harvest --since <ref> [--max N]    propose new candidates from recent fix commits
    score <review.json> --case <id>    score a review payload against a golden case
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
from pathlib import Path

GOLDEN_FILE = Path(__file__).resolve().parent / "golden_bugs.json"
REQUIRED_FIELDS = (
    "id",
    "pr",
    "base_sha",
    "buggy_sha",
    "fix_sha",
    "failure_class",
    "severity",
    "expected_paths",
    "expected_keywords",
    "summary",
)
VALID_SEVERITIES = frozenset({"critical", "major", "minor"})
PR_NUM_RE = re.compile(r"\(#(\d+)\)\s*$")
CLASS_HINTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("workflow-boundary", re.compile(r"\.github/workflows/", re.IGNORECASE)),
    (
        "untouched-consumer",
        re.compile(r"\.agents/skills/|config|key|rename", re.IGNORECASE),
    ),
    ("whole-repo-doc-claim", re.compile(r"^docs/|README", re.IGNORECASE)),
    (
        "distributed-pipeline",
        re.compile(r"megatron|fsdp|rank|collective|pipeline|ray", re.IGNORECASE),
    ),
    (
        "numerics-inplace",
        re.compile(r"grad|dtype|bf16|fp16|nan|mask|entropy|loss", re.IGNORECASE),
    ),
    (
        "lifecycle-teardown",
        re.compile(r"close|cleanup|teardown|ipc|leak|shutdown|signal", re.IGNORECASE),
    ),
    (
        "hostile-env",
        re.compile(r"venv|install|musa|rocm|ascend|cpu|docker|env", re.IGNORECASE),
    ),
)


def _load_golden(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def cmd_validate(path: Path) -> int:
    data = _load_golden(path)
    cases: list[dict[str, object]] = data.get("cases", [])  # type: ignore[assignment]
    max_cases = int(data.get("max_cases", 25))  # type: ignore[arg-type]
    max_per_class = int(data.get("max_per_class", 4))  # type: ignore[arg-type]

    errors: list[str] = []
    seen_ids: set[str] = set()
    by_class: collections.Counter[str] = collections.Counter()

    if len(cases) > max_cases:
        errors.append(f"total cases ({len(cases)}) exceeds max_cases ({max_cases})")

    for idx, case in enumerate(cases):
        for field in REQUIRED_FIELDS:
            if field not in case or case[field] in (None, "", []):
                errors.append(f"case[{idx}] missing required field '{field}'")
        cid = str(case.get("id", ""))
        if cid in seen_ids:
            errors.append(f"duplicate case id '{cid}'")
        seen_ids.add(cid)
        sev = str(case.get("severity", ""))
        if sev not in VALID_SEVERITIES:
            errors.append(f"case '{cid}' invalid severity '{sev}'")
        fclass = str(case.get("failure_class", ""))
        by_class[fclass] += 1

    for fclass, count in sorted(by_class.items()):
        if count > max_per_class:
            errors.append(
                f"failure_class '{fclass}' has {count} cases (cap {max_per_class}); "
                "replace an older case instead of bloating the benchmark"
            )

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(
        f"OK: {len(cases)}/{max_cases} golden cases across {len(by_class)} failure classes "
        f"(max per class {max(by_class.values(), default=0)}/{max_per_class})."
    )
    return 0


def _infer_class(subject: str, files: list[str]) -> str:
    joined = subject + "\n" + "\n".join(files)
    for cls_name, pattern in CLASS_HINTS:
        if pattern.search(joined):
            return cls_name
    return "logic-boundary"


def cmd_harvest(path: Path, since: str, ref: str, max_candidates: int) -> int:
    """Propose new stratified golden-bug candidates from recent fix/revert commits."""
    repo_root = Path(
        subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    data = _load_golden(path)
    cases: list[dict[str, object]] = data.get("cases", [])  # type: ignore[assignment]
    max_per_class = int(data.get("max_per_class", 4))  # type: ignore[arg-type]
    existing_prs = {int(c["pr"]) for c in cases if isinstance(c.get("pr"), int)}
    existing_fixes = {str(c.get("fix_sha", ""))[:12] for c in cases}
    by_class: collections.Counter[str] = collections.Counter(
        str(c.get("failure_class", "")) for c in cases
    )

    log_out = _git(
        "log",
        f"--since={since}",
        "--grep=^fix\\|^Revert",
        "--format=%H\t%P\t%s",
        ref,
        cwd=repo_root,
    )
    candidates: list[dict[str, object]] = []
    for line in log_out.splitlines():
        parts = line.split("\t", 2)
        if len(parts) < 3:
            continue
        sha, parents, subject = parts
        parent_sha = parents.split()[0] if parents.split() else ""
        if not parent_sha or sha[:12] in existing_fixes:
            continue
        m = PR_NUM_RE.search(subject)
        pr_num = int(m.group(1)) if m else 0
        if pr_num and pr_num in existing_prs:
            continue

        files = [
            f
            for f in _git(
                "diff-tree", "--no-commit-id", "--name-only", "-r", sha, cwd=repo_root
            ).splitlines()
            if f
        ]
        fclass = _infer_class(subject, files)
        if by_class[fclass] >= max_per_class:
            continue

        slug = re.sub(r"[^a-z0-9]+", "-", subject.lower()).strip("-")[:36]
        candidates.append(
            {
                "id": f"pr{pr_num}-{slug}" if pr_num else f"fix-{sha[:8]}-{slug}",
                "pr": pr_num,
                "base_sha": parent_sha[:12],
                "buggy_sha": parent_sha[:12],
                "fix_sha": sha[:12],
                "failure_class": fclass,
                "severity": "major",
                "expected_paths": files[:3],
                "expected_keywords": [],
                "summary": subject,
            }
        )
        by_class[fclass] += 1
        if len(candidates) >= max_candidates:
            break

    print(json.dumps({"proposed_candidates": candidates}, indent=2))
    return 0


def cmd_score(path: Path, review_json: Path, case_id: str) -> int:
    data = _load_golden(path)
    cases: list[dict[str, object]] = data.get("cases", [])  # type: ignore[assignment]
    case = next((c for c in cases if c.get("id") == case_id), None)
    if case is None:
        print(f"ERROR: case '{case_id}' not found in {path}", file=sys.stderr)
        return 2

    payload = json.loads(review_json.read_text(encoding="utf-8"))
    body = str(payload.get("body", ""))
    comments = payload.get("comments", [])
    all_text = "\n".join(
        [body]
        + [
            f"{c.get('path', '')}\n{c.get('body', '')}"
            for c in comments
            if isinstance(c, dict)
        ]
    ).lower()

    expected_paths: list[str] = case["expected_paths"]  # type: ignore[assignment]
    expected_keywords: list[str] = case["expected_keywords"]  # type: ignore[assignment]
    path_hit = any(p.lower() in all_text for p in expected_paths)
    kw_hits = [kw for kw in expected_keywords if kw.lower() in all_text]
    kw_ratio = len(kw_hits) / len(expected_keywords) if expected_keywords else 1.0
    caught = path_hit and kw_ratio >= 0.5

    result = {
        "case_id": case_id,
        "failure_class": case["failure_class"],
        "caught": caught,
        "path_hit": path_hit,
        "keyword_hits": kw_hits,
        "keyword_recall": round(kw_ratio, 2),
        "inline_comment_count": len(comments),
    }
    print(json.dumps(result, indent=2))
    return 0 if caught else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--golden",
        type=Path,
        default=GOLDEN_FILE,
        help="Path to golden_bugs.json.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate", help="Validate golden_bugs.json schema and caps.")

    p_harvest = sub.add_parser(
        "harvest", help="Propose new candidates from recent merged fix/revert commits."
    )
    p_harvest.add_argument(
        "--since", default="30 days ago", help="git log --since range."
    )
    p_harvest.add_argument("--ref", default="upstream/main", help="Branch/ref to scan.")
    p_harvest.add_argument(
        "--max", type=int, default=5, help="Max candidates to print."
    )

    p_score = sub.add_parser(
        "score", help="Score a review.json payload against a golden case."
    )
    p_score.add_argument("review_json", type=Path, help="Path to review payload JSON.")
    p_score.add_argument(
        "--case", required=True, help="Golden case ID to score against."
    )

    args = parser.parse_args(argv)
    if args.cmd == "validate":
        return cmd_validate(args.golden)
    if args.cmd == "harvest":
        return cmd_harvest(args.golden, args.since, args.ref, args.max)
    if args.cmd == "score":
        return cmd_score(args.golden, args.review_json, args.case)
    return 2


if __name__ == "__main__":
    sys.exit(main())
