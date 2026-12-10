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

"""Build a compact pre-review contract graph and blast-radius brief for a PR.

Computes four deterministic artifacts against ``--base`` in seconds before any
LLM review pass starts:

1. File partition by concern (shared infra, feature code, workflows/install,
   tests, docs, skills).
2. Untouched-consumer sweep: extracts replaced/removed symbols, scripts, env
   vars, and workflow commands from the diff, greps the entire repository at
   HEAD, and reports files **outside** the PR diff that still reference them.
3. Recent ``main`` git history on touched core/shared files to flag prior fixes
   and invariants at risk of regression.
4. Summary metrics (file count, changed lines, whether large-PR / shared-layer
   blind pass is mandatory).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

SHARED_INFRA_PREFIXES = (
    "rlinf/workers/",
    "rlinf/runners/",
    "rlinf/scheduler/",
    "rlinf/hybrid_engines/",
    "rlinf/envs/wrappers/",
    "rlinf/config.py",
    "rlinf/envs/__init__.py",
    "rlinf/models/__init__.py",
    "rlinf/__init__.py",
    "requirements/install.sh",
    ".github/workflows/",
    "pyproject.toml",
)

REMOVED_DEF_RE = re.compile(
    r"^-\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
SCRIPT_REF_RE = re.compile(
    r"\b(?:requirements/install\.sh|evaluations/run_eval\.sh|"
    r"examples/[A-Za-z0-9_/-]+/run_[A-Za-z0-9_]+\.sh|"
    r"tests/e2e_tests/[A-Za-z0-9_/-]+\.sh)\b"
)
ENV_VAR_RE = re.compile(r"\b((?:RLINF|REPO)_[A-Z0-9_]{2,}|REPO_PATH)\b")
IGNORE_SYMBOLS = frozenset(
    {"main", "setup", "teardown", "test", "run", "init", "forward"}
)


def _git(repo_root: Path, *args: str, check: bool = True) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _repo_root() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return Path(out)


def _classify_file(path: str) -> str:
    if path.startswith(".agents/") or path.startswith(".claude/"):
        return "skills"
    if path.startswith("docs/") or path in ("README.md", "README.zh-CN.md"):
        return "docs"
    if path.startswith("tests/"):
        return "tests"
    if path.startswith(SHARED_INFRA_PREFIXES):
        return "shared_infra"
    if path.startswith(("requirements/", "docker/", ".github/")):
        return "workflows_install"
    if path.startswith(("rlinf/", "cli/", "examples/", "evaluations/", "toolkits/")):
        return "feature_code"
    return "other"


def _extract_contract_tokens(diff_text: str) -> list[tuple[str, str]]:
    """Extract high-signal replaced/removed contract tokens from unified diff."""
    removed_defs: set[str] = set()
    added_defs: set[str] = set()
    removed_scripts: set[str] = set()
    touched_envs: set[str] = set()

    for line in diff_text.splitlines():
        if line.startswith(("---", "+++", "@@")):
            continue
        if line.startswith("-"):
            m = REMOVED_DEF_RE.match(line)
            if (
                m
                and not m.group(1).startswith("_")
                and m.group(1) not in IGNORE_SYMBOLS
            ):
                removed_defs.add(m.group(1))
            for sm in SCRIPT_REF_RE.findall(line):
                removed_scripts.add(sm)
            for em in ENV_VAR_RE.findall(line):
                touched_envs.add(em)
        elif line.startswith("+"):
            m = re.match(
                r"^\+\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b", line
            )
            if m:
                added_defs.add(m.group(1))
            for em in ENV_VAR_RE.findall(line):
                touched_envs.add(em)

    tokens: list[tuple[str, str]] = []
    for s in sorted(removed_scripts)[:12]:
        tokens.append(("script", s))
    for sym in sorted(removed_defs - added_defs)[:12]:
        tokens.append(("removed_symbol", sym))
    for env_key in sorted(touched_envs)[:10]:
        tokens.append(("env_var", env_key))
    return tokens


def _find_untouched_consumers(
    repo_root: Path,
    head: str,
    changed_files: set[str],
    tokens: list[tuple[str, str]],
    max_per_token: int = 8,
) -> list[dict[str, object]]:
    """Return files outside ``changed_files`` that reference contract tokens."""
    results: list[dict[str, object]] = []
    prefix = f"{head}:"
    for kind, token in tokens:
        out = _git(repo_root, "grep", "-l", "-F", "-e", token, head, check=False)
        if not out.strip():
            continue
        untouched = []
        for raw in out.splitlines():
            path = raw[len(prefix) :] if raw.startswith(prefix) else raw
            if path and path not in changed_files:
                untouched.append(path)
        if not untouched:
            continue
        # Prioritize checkers, workflows, and code over large doc sweeps.
        untouched.sort(
            key=lambda p: (
                0
                if p.startswith((".agents/", ".github/"))
                else 1
                if p.startswith(("rlinf/", "tests/", "requirements/"))
                else 2,
                p,
            )
        )
        results.append(
            {
                "kind": kind,
                "token": token,
                "total_untouched": len(untouched),
                "sample": untouched[:max_per_token],
            }
        )
    return results


def _recent_history(
    repo_root: Path, base: str, files: list[str], limit: int = 10
) -> dict[str, list[str]]:
    history: dict[str, list[str]] = {}
    for path in files[:limit]:
        out = _git(
            repo_root, "log", "-n", "3", "--oneline", base, "--", path, check=False
        ).strip()
        if out:
            history[path] = out.splitlines()
    return history


def build_brief(repo_root: Path, base: str, head: str) -> dict[str, object]:
    """Assemble the preflight contract-graph and blast-radius brief."""
    merge_base = _git(repo_root, "merge-base", base, head).strip()
    numstat = _git(repo_root, "diff", "--numstat", f"{merge_base}..{head}")

    partitions: dict[str, list[str]] = {
        "shared_infra": [],
        "feature_code": [],
        "workflows_install": [],
        "tests": [],
        "docs": [],
        "skills": [],
        "other": [],
    }
    changed_files: set[str] = set()
    total_added = 0
    total_deleted = 0

    for line in numstat.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        ins, dels, path = parts[0], parts[1], parts[-1]
        changed_files.add(path)
        if ins.isdigit():
            total_added += int(ins)
        if dels.isdigit():
            total_deleted += int(dels)
        partitions[_classify_file(path)].append(path)

    # Extract diff only on non-doc text files for contract tokens + doc headings separately.
    diff_text = _git(
        repo_root,
        "diff",
        "-U0",
        f"{merge_base}..{head}",
        "--",
        ":!docs/",
        ":!*.svg",
        ":!*.png",
    )
    tokens = _extract_contract_tokens(diff_text)
    untouched = _find_untouched_consumers(repo_root, head, changed_files, tokens)

    core_for_history = (
        partitions["shared_infra"]
        + partitions["workflows_install"]
        + partitions["feature_code"]
    )
    history = _recent_history(repo_root, merge_base, core_for_history, limit=12)

    total_changed_lines = total_added + total_deleted
    needs_blind_pass = bool(
        partitions["shared_infra"]
        or len(changed_files) > 15
        or total_changed_lines > 1000
    )

    return {
        "base": base,
        "merge_base": merge_base[:12],
        "head": _git(repo_root, "rev-parse", "--short=12", head).strip(),
        "total_files": len(changed_files),
        "total_added": total_added,
        "total_deleted": total_deleted,
        "needs_blind_pass": needs_blind_pass,
        "partitions": {k: sorted(v) for k, v in partitions.items() if v},
        "untouched_consumers": untouched,
        "recent_main_history": history,
    }


def _render_text(brief: dict[str, object]) -> str:
    lines = [
        f"Preflight brief: head {brief['head']} vs {brief['base']} (merge-base {brief['merge_base']})",
        f"Scope: {brief['total_files']} files (+{brief['total_added']}/-{brief['total_deleted']} lines) · blind_pass_required={brief['needs_blind_pass']}",
        "",
        "Partitions:",
    ]
    partitions: dict[str, list[str]] = brief["partitions"]  # type: ignore[assignment]
    for bucket, files in partitions.items():
        preview = ", ".join(files[:6])
        suffix = f" (+{len(files) - 6} more)" if len(files) > 6 else ""
        lines.append(f"  - {bucket} ({len(files)}): {preview}{suffix}")

    untouched: list[dict[str, object]] = brief["untouched_consumers"]  # type: ignore[assignment]
    lines.append("")
    lines.append(
        f"Untouched repo consumers of changed/replaced tokens ({len(untouched)}):"
    )
    if not untouched:
        lines.append("  (none)")
    for item in untouched:
        sample = ", ".join(item["sample"])  # type: ignore[arg-type]
        extra = item["total_untouched"] - len(item["sample"])  # type: ignore[operator]
        tail = f" (+{extra} more)" if extra > 0 else ""
        lines.append(f"  - [{item['kind']}] `{item['token']}` -> {sample}{tail}")

    history: dict[str, list[str]] = brief["recent_main_history"]  # type: ignore[assignment]
    if history:
        lines.append("")
        lines.append("Recent main history on touched core files:")
        for path, commits in history.items():
            lines.append(f"  - {path}:")
            for commit in commits:
                lines.append(f"      {commit}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", default="upstream/main", help="Base ref to diff against."
    )
    parser.add_argument("--head", default="HEAD", help="Head ref to inspect.")
    parser.add_argument(
        "--json", action="store_true", help="Output JSON instead of text."
    )
    args = parser.parse_args(argv)

    root = _repo_root()
    brief = build_brief(root, args.base, args.head)
    if args.json:
        print(json.dumps(brief, indent=2))
    else:
        print(_render_text(brief))
    return 0


if __name__ == "__main__":
    sys.exit(main())
