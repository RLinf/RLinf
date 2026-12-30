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
import ast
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
FEATURE_SWITCH_RE = re.compile(
    r"\b(?:model_type|env_type|family|profile|backend|subgroup|accelerator_type)\b|"
    r"['\"][a-z0-9_-]+['\"]\s+in\s+[A-Za-z0-9_.]*(?:name|stem|target|path|cfg|config)"
)
UTILITY_PATH_RE = re.compile(r"(?:^|/)(?:utils?|helpers?|common)(?:/|_|\.py$)")

ALLOWED_NON_CLI_E2E_SH = frozenset(
    {
        "tests/e2e_tests/auto_placement/run.sh",
        "tests/e2e_tests/elastic_scaling/run.sh",
        "tests/e2e_tests/offline_rl/run_steam_compute_advantages.sh",
    }
)
ALLOWED_NON_CLI_DOC_SH = (
    "examples/agent/tools/",
    "examples/offline_rl/advantage_labeling/recap/process/run_compute_",
    "examples/offline_rl/advantage_labeling/steam/process/run_compute_",
    "examples/reasoning/run_placement_autotune.sh",
)
CLI_BYPASS_EXEMPT_DOCS = (
    "start/installation.rst",
    "reference/cli.rst",
    "evaluations/reference/cli.rst",
    "extending/new_accelerator.rst",
    "resources/release_",
)
CLI_BYPASS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "install-sh-bypass",
        re.compile(r"(?:^|[;&|]\s*)(?:bash\s+|\./)?requirements/install\.sh\b"),
    ),
    ("python-m-rlinf-cli", re.compile(r"\bpython3?\s+-m\s+rlinf\.cli\b")),
    (
        "e2e-run-sh-bypass",
        re.compile(r"\b(tests/e2e_tests/[A-Za-z0-9_/-]+\.sh)\b"),
    ),
    (
        "example-run-sh-bypass",
        re.compile(
            r"\b(?:bash\s+|\./)?(examples/[A-Za-z0-9_/-]+/run_[A-Za-z0-9_-]+\.sh|evaluations/run_eval\.sh)\b"
        ),
    ),
    (
        "bare-example-python",
        re.compile(
            r"\bpython3?\s+(?:\S*/)?examples/[A-Za-z0-9_/-]+/"
            r"(?:train_[A-Za-z0-9_]+|eval_[A-Za-z0-9_]+|main_[A-Za-z0-9_]+|collect_[A-Za-z0-9_]+|train|eval|main)\.py\b"
        ),
    ),
)


def _elif_chain_len(node: ast.If) -> int:
    depth = 1
    cur = node
    while len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
        depth += 1
        cur = cur.orelse[0]
    return depth


def _max_nesting_depth(node: ast.AST, depth: int = 0) -> int:
    """Return the maximum control-flow nesting depth inside ``node``."""
    best = depth
    elif_id = (
        id(node.orelse[0])
        if (
            isinstance(node, ast.If)
            and len(node.orelse) == 1
            and isinstance(node.orelse[0], ast.If)
        )
        else -1
    )
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        is_branch = isinstance(
            child,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.Try,
                ast.With,
                ast.AsyncWith,
            ),
        )
        next_depth = depth + 1 if (is_branch and id(child) != elif_id) else depth
        child_best = _max_nesting_depth(child, next_depth)
        if child_best > best:
            best = child_best
    return best


def _is_mutable_literal(node: ast.AST | None) -> bool:
    if isinstance(node, (ast.Dict, ast.List, ast.Set)):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id in {"dict", "list", "set", "defaultdict"}
    return False


def _scan_design_structure(
    repo_root: Path, head: str, py_files: list[str]
) -> list[dict[str, object]]:
    """Compute objective OOP, global-state, and branching design signals via AST."""
    signals: list[dict[str, object]] = []
    for path in sorted(py_files):
        if path.startswith(("tests/", ".agents/", "docs/")) or path.endswith(
            "__init__.py"
        ):
            continue
        source = _git(repo_root, "show", f"{head}:{path}", check=False)
        if not source.strip():
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue

        top_classes = 0
        top_funcs = 0
        total_globals = 0
        mutable_globals = 0
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                top_classes += 1
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                top_funcs += 1
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                val = stmt.value
                total_globals += 1
                if _is_mutable_literal(val):
                    mutable_globals += 1

        nested_elifs: set[int] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.If)
                and len(node.orelse) == 1
                and isinstance(node.orelse[0], ast.If)
            ):
                nested_elifs.add(id(node.orelse[0]))

        long_elifs = 0
        max_elif = 0
        feature_switches = 0
        defensive_guards = 0
        bypass_kwargs = 0
        daemon_threads = 0
        max_class_locks = 0
        max_func_lines = 0
        max_nesting = 0
        hot_func = ""

        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                class_locks = 0
                for item in stmt.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                        for sub in ast.walk(item):
                            if (
                                isinstance(sub, ast.Call)
                                and isinstance(sub.func, ast.Attribute)
                                and sub.func.attr in ("Lock", "RLock", "Condition")
                            ):
                                class_locks += 1
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        end_ln = item.end_lineno or item.lineno
                        fn_lines = end_ln - item.lineno + 1
                        fn_nest = _max_nesting_depth(item)
                        if fn_lines > max_func_lines or (
                            fn_lines == max_func_lines and fn_nest > max_nesting
                        ):
                            max_func_lines = max(max_func_lines, fn_lines)
                            hot_func = f"{stmt.name}.{item.name}"
                        if fn_nest > max_nesting:
                            max_nesting = fn_nest
                if class_locks > max_class_locks:
                    max_class_locks = class_locks
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_ln = stmt.end_lineno or stmt.lineno
                fn_lines = end_ln - stmt.lineno + 1
                fn_nest = _max_nesting_depth(stmt)
                if fn_lines > max_func_lines or (
                    fn_lines == max_func_lines and fn_nest > max_nesting
                ):
                    max_func_lines = max(max_func_lines, fn_lines)
                    hot_func = stmt.name
                if fn_nest > max_nesting:
                    max_nesting = fn_nest

        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                if id(node) not in nested_elifs:
                    depth = _elif_chain_len(node)
                    if depth > max_elif:
                        max_elif = depth
                    if depth >= 3:
                        long_elifs += 1
                test_src = ast.get_source_segment(source, node.test) or ""
                if FEATURE_SWITCH_RE.search(test_src):
                    feature_switches += 1
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                all_args = [
                    *node.args.args,
                    *node.args.kwonlyargs,
                ]
                for arg in all_args:
                    if arg.arg.startswith(("ignore_", "skip_", "allow_")):
                        bypass_kwargs += 1
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and (
                    node.func.id == "hasattr"
                    or (node.func.id == "getattr" and len(node.args) >= 3)
                ):
                    defensive_guards += 1
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "Thread"
                    and any(
                        kw.arg == "daemon"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                        for kw in node.keywords
                    )
                ):
                    daemon_threads += 1
            elif isinstance(node, ast.ExceptHandler):
                if node.type is None or (
                    isinstance(node.type, ast.Name) and node.type.id == "Exception"
                ):
                    defensive_guards += 1

        num_lines = len(source.splitlines())
        flags: list[str] = []
        is_util = bool(UTILITY_PATH_RE.search(path))
        if not is_util and top_funcs >= 5 and top_funcs > top_classes * 3:
            flags.append("procedural-non-util")
        if mutable_globals >= 2:
            flags.append("mutable-globals")
        if total_globals >= 6:
            flags.append("global-sprawl")
        if max_elif >= 4 or long_elifs >= 2:
            flags.append("if-elif-dispatch")
        if feature_switches >= 2:
            flags.append("feature-switch")
        if defensive_guards >= 3:
            flags.append("defensive-guards")
        if max_class_locks >= 4:
            flags.append("lock-sprawl")
        if bypass_kwargs >= 3:
            flags.append("bypass-kwargs")
        if daemon_threads >= 3:
            flags.append("daemon-thread-sprawl")
        if num_lines >= 1200:
            flags.append("monolith-file")
        if max_func_lines >= 100:
            flags.append("long-method")
        if max_nesting >= 5:
            flags.append("deep-nesting")

        if flags:
            signals.append(
                {
                    "path": path,
                    "lines": num_lines,
                    "classes": top_classes,
                    "top_funcs": top_funcs,
                    "globals": total_globals,
                    "mutable_globals": mutable_globals,
                    "long_elifs": long_elifs,
                    "max_elif": max_elif,
                    "feature_switches": feature_switches,
                    "defensive_guards": defensive_guards,
                    "max_class_locks": max_class_locks,
                    "bypass_kwargs": bypass_kwargs,
                    "daemon_threads": daemon_threads,
                    "max_func_lines": max_func_lines,
                    "max_nesting": max_nesting,
                    "hot_func": hot_func,
                    "flags": flags,
                }
            )
    return signals


def _scan_churn_hotspots(
    repo_root: Path, merge_base: str, head: str, pr_files: set[str]
) -> list[dict[str, object]]:
    """Flag product Python files repeatedly touched by fix commits on the PR branch."""
    out = _git(
        repo_root,
        "log",
        "--no-merges",
        "--no-renames",
        "--format=__COMMIT__\t%H\t%s",
        "--numstat",
        f"{merge_base}..{head}",
        check=False,
    )
    if not out.strip():
        return []
    stats: dict[str, dict[str, int]] = {}
    is_fix = False
    for raw in out.splitlines():
        if raw.startswith("__COMMIT__\t"):
            parts = raw.split("\t", 2)
            subject = parts[2] if len(parts) >= 3 else ""
            is_fix = bool(re.match(r"^(?:fix\b|revert\b)", subject, re.IGNORECASE))
            continue
        parts = raw.split("\t")
        if len(parts) < 3:
            continue
        ins, dels, path = parts[0], parts[1], parts[-1]
        if (
            path not in pr_files
            or not path.endswith(".py")
            or path.startswith(("tests/", ".agents/", "docs/"))
        ):
            continue
        rec = stats.setdefault(
            path, {"commits": 0, "fix_commits": 0, "added": 0, "deleted": 0}
        )
        rec["commits"] += 1
        if is_fix:
            rec["fix_commits"] += 1
        if ins.isdigit():
            rec["added"] += int(ins)
        if dels.isdigit():
            rec["deleted"] += int(dels)

    hotspots = [
        {
            "path": path,
            "commits": rec["commits"],
            "fix_commits": rec["fix_commits"],
            "net_lines": rec["added"] - rec["deleted"],
            "added": rec["added"],
            "deleted": rec["deleted"],
        }
        for path, rec in stats.items()
        if rec["fix_commits"] >= 2 or rec["commits"] >= 4
    ]
    hotspots.sort(
        key=lambda x: (
            -int(x["fix_commits"]),  # type: ignore[arg-type]
            -int(x["commits"]),  # type: ignore[arg-type]
            -int(x["net_lines"]),  # type: ignore[arg-type]
            str(x["path"]),
        )
    )
    return hotspots[:10]


HUNK_HEADER_RE = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def _scan_added_attr_probes(
    repo_root: Path, diff_start: str, head: str, py_files: list[str]
) -> list[dict[str, object]]:
    """List every added hasattr() or 3-arg getattr() call in product rlinf/ code."""
    probes: list[dict[str, object]] = []
    for path in sorted(py_files):
        if not path.startswith("rlinf/") or not path.endswith(".py"):
            continue
        source = _git(repo_root, "show", f"{head}:{path}", check=False)
        if not source.strip():
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        diff = _git(
            repo_root, "diff", "-U0", f"{diff_start}..{head}", "--", path, check=False
        )
        added_lines: set[int] = set()
        for hunk in HUNK_HEADER_RE.finditer(diff):
            start, count = int(hunk[1]), int(hunk[2] or 1)
            added_lines.update(range(start, start + count))
        if not added_lines:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                continue
            is_hasattr = node.func.id == "hasattr" and len(node.args) >= 2
            is_getattr_default = node.func.id == "getattr" and len(node.args) >= 3
            if not (is_hasattr or is_getattr_default):
                continue
            if node.lineno not in added_lines:
                continue
            target = node.args[0]
            snippet = " ".join((ast.get_source_segment(source, node) or "").split())
            probes.append(
                {
                    "path": path,
                    "line": node.lineno,
                    "self_probe": isinstance(target, ast.Name) and target.id == "self",
                    "snippet": snippet,
                }
            )
    return probes


def _scan_brittle_hacks(
    repo_root: Path, diff_start: str, head: str, py_files: list[str]
) -> list[dict[str, object]]:
    """Run shared encapsulation and brittle-hack AST checks on added rlinf/ lines."""
    skills_code_dir = str(Path(__file__).resolve().parents[1] / "code")
    if skills_code_dir not in sys.path:
        sys.path.insert(0, skills_code_dir)
    import check as code_check  # type: ignore[import-not-found]

    findings: list[dict[str, object]] = []
    for path in sorted(py_files):
        if not path.startswith("rlinf/") or not path.endswith(".py"):
            continue
        source = _git(repo_root, "show", f"{head}:{path}", check=False)
        if not source.strip():
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        diff = _git(
            repo_root, "diff", "-U0", f"{diff_start}..{head}", "--", path, check=False
        )
        added_lines: set[int] = set()
        for hunk in HUNK_HEADER_RE.finditer(diff):
            start, count = int(hunk[1]), int(hunk[2] or 1)
            added_lines.update(range(start, start + count))
        if not added_lines:
            continue
        for sev, rule, lineno, msg in code_check.scan_brittle_hacks(
            source, tree, added_lines
        ):
            findings.append(
                {
                    "path": path,
                    "line": lineno,
                    "severity": sev,
                    "rule": rule,
                    "message": msg,
                }
            )
    return findings


def _scan_test_signals(
    repo_root: Path,
    diff_start: str,
    head: str,
    py_files: list[str],
    added_files: set[str],
) -> dict[str, object]:
    """Audit changed test files for mock density, fake modules, and hygiene hits."""
    skills_code_dir = str(Path(__file__).resolve().parents[1] / "code")
    if skills_code_dir not in sys.path:
        sys.path.insert(0, skills_code_dir)
    import check as code_check  # type: ignore[import-not-found]

    new_unit_test_files: list[str] = []
    per_file: list[dict[str, object]] = []
    hygiene_hits: list[dict[str, object]] = []

    for path in sorted(py_files):
        if (
            not path.startswith("tests/")
            or path.startswith("tests/robot_mocks/")
            or not path.endswith(".py")
        ):
            continue
        source = _git(repo_root, "show", f"{head}:{path}", check=False)
        if not source.strip():
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        diff = _git(
            repo_root, "diff", "-U0", f"{diff_start}..{head}", "--", path, check=False
        )
        added_lines: set[int] = set()
        for hunk in HUNK_HEADER_RE.finditer(diff):
            start, count = int(hunk[1]), int(hunk[2] or 1)
            added_lines.update(range(start, start + count))
        if not added_lines:
            continue

        is_new = path in added_files
        is_unit_test = path.startswith("tests/unit_tests/")
        is_helper_module = is_unit_test and not Path(path).name.startswith("test_")
        if is_new and is_unit_test and Path(path).name.startswith("test_"):
            new_unit_test_files.append(path)

        base_new_counts = base_sys_fakes = base_rlinf_patches = None
        if not is_new:
            base_src = _git(repo_root, "show", f"{diff_start}:{path}", check=False)
            if base_src.strip():
                try:
                    base_tree = ast.parse(base_src)
                    base_new_counts = code_check._count_dunder_new_targets(base_tree)
                    base_sys_fakes = code_check._count_sys_modules_fakes(base_tree)
                    base_rlinf_patches = code_check._count_rlinf_public_patches(
                        base_tree
                    )
                except SyntaxError:
                    pass

        for sev, rule, lineno, msg in code_check.scan_test_hygiene(
            source,
            tree,
            added_lines,
            is_unit_test=is_unit_test,
            is_helper_module=is_helper_module,
            base_new_counts=base_new_counts,
            base_sys_modules_fakes=base_sys_fakes,
            base_rlinf_public_patches=base_rlinf_patches,
        ):
            hygiene_hits.append(
                {
                    "path": path,
                    "line": lineno,
                    "severity": sev,
                    "rule": rule,
                    "message": msg,
                }
            )

        summary = code_check.summarize_test_mock_signals(tree, added_lines)
        has_signal = (
            is_new
            or int(summary["mock_objects"]) > 0  # type: ignore[arg-type]
            or int(summary["patches"]) > 0  # type: ignore[arg-type]
            or int(summary["sys_modules_fakes"]) > 0  # type: ignore[arg-type]
            or int(summary["dunder_new"]) > 0  # type: ignore[arg-type]
            or int(summary["mock_asserts"]) > 0  # type: ignore[arg-type]
            or bool(summary["importorskip"])
        )
        if has_signal:
            per_file.append({"path": path, "is_new": is_new, **summary})

    if not new_unit_test_files and not per_file and not hygiene_hits:
        return {}
    return {
        "new_unit_test_files": new_unit_test_files,
        "per_file": per_file,
        "hygiene_hits": hygiene_hits,
    }


def _scan_tooling_signals(
    repo_root: Path, merge_base: str, head: str, changed_files: set[str]
) -> dict[str, object]:
    """Summarize shell, install, Docker, toolkit, and workflow taste signals."""
    tooling_files = sorted(
        f
        for f in changed_files
        if f.startswith(
            (
                "requirements/",
                "docker/",
                "toolkits/",
                "ray_utils/",
                ".github/",
                "tests/e2e_tests/",
            )
        )
        or f.endswith(".sh")
    )
    if not tooling_files:
        return {}

    flagged: list[dict[str, object]] = []
    for path in tooling_files:
        if path.endswith(".sh"):
            diff = _git(
                repo_root,
                "diff",
                "-U0",
                f"{merge_base}..{head}",
                "--",
                path,
                check=False,
            )
            added = [
                ln[1:]
                for ln in diff.splitlines()
                if ln.startswith("+") and not ln.startswith("+++")
            ]
            env_model_branches = sum(
                1
                for ln in added
                if re.search(r"\$(?:ENV_NAME|MODEL|TARGET)\b", ln)
                and re.search(r"\b(?:if|elif|case)\b", ln)
            )
            if env_model_branches >= 2 or len(added) >= 40:
                flagged.append(
                    {
                        "path": path,
                        "added_lines": len(added),
                        "component_branches": env_model_branches,
                    }
                )
        elif path.startswith("requirements/") and path.endswith(".txt"):
            src = _git(repo_root, "show", f"{head}:{path}", check=False)
            chained = sum(1 for ln in src.splitlines() if ln.strip().startswith("-r "))
            if chained > 0:
                flagged.append({"path": path, "chained_r_includes": chained})

    return {
        "total_tooling_files": len(tooling_files),
        "touches_install_sh": "requirements/install.sh" in changed_files,
        "touches_workflows": any(
            f.startswith(".github/workflows/") for f in tooling_files
        ),
        "flagged": flagged[:10],
    }


def _scan_docs_signals(
    repo_root: Path, head: str, changed_files: set[str]
) -> dict[str, object]:
    """Summarize docs information-architecture and ergonomics signals."""
    doc_files = sorted(
        f
        for f in changed_files
        if f.startswith("docs/") or f in ("README.md", "README.zh-CN.md")
    )
    if not doc_files:
        return {}

    en_docs = [
        f for f in doc_files if f.startswith("docs/source-en/") or f == "README.md"
    ]
    zh_docs = [
        f
        for f in doc_files
        if f.startswith("docs/source-zh/") or f == "README.zh-CN.md"
    ]
    index_docs = [f for f in doc_files if f.endswith("index.rst") or "/_" in f]

    dense_pages: list[dict[str, object]] = []
    for path in doc_files:
        if not path.endswith(".rst"):
            continue
        src = _git(repo_root, "show", f"{head}:{path}", check=False)
        max_para_words = 0
        cur_words = 0
        for raw in src.splitlines():
            stripped = raw.strip()
            if (
                not stripped
                or stripped.startswith(("..", "*", "|", ":", "#"))
                or raw.startswith("   ")
            ):
                max_para_words = max(max_para_words, cur_words)
                cur_words = 0
            else:
                cur_words += len(stripped.split())
        max_para_words = max(max_para_words, cur_words)
        if max_para_words >= 90:
            dense_pages.append({"path": path, "max_para_words": max_para_words})

    dense_pages.sort(key=lambda x: -int(x["max_para_words"]))  # type: ignore[arg-type]
    return {
        "en_count": len(en_docs),
        "zh_count": len(zh_docs),
        "index_or_partial_touched": index_docs[:8],
        "dense_pages": dense_pages[:8],
    }


def _scan_cli_bypass_signals(
    repo_root: Path, merge_base: str, head: str, changed_files: set[str]
) -> list[dict[str, object]]:
    """Flag added lines in CI test workflows, e2e tests, or docs that bypass rlinf-cli."""
    targets = sorted(
        f
        for f in changed_files
        if (
            (
                f.startswith(".github/workflows/")
                and f.endswith("-tests.yml")
                and f != ".github/workflows/ci-tests.yml"
            )
            or f.startswith(("docs/", "tests/e2e_tests/"))
            or f in ("README.md", "README.zh-CN.md", "AGENTS.md")
        )
        and not any(ex in f for ex in CLI_BYPASS_EXEMPT_DOCS)
    )
    if not targets:
        return []

    hits: list[dict[str, object]] = []
    for path in targets:
        diff = _git(
            repo_root, "diff", "-U0", f"{merge_base}..{head}", "--", path, check=False
        )
        cur_line = 0
        for raw in diff.splitlines():
            if raw.startswith("@@"):
                m = re.search(r"\+(\d+)", raw)
                cur_line = int(m.group(1)) if m else 0
                continue
            if not raw.startswith("+") or raw.startswith("+++"):
                continue
            text = raw[1:].strip()
            lineno = cur_line
            cur_line += 1
            if not text or text.startswith("#"):
                continue
            for kind, pat in CLI_BYPASS_PATTERNS:
                m = pat.search(text)
                if not m:
                    continue
                if kind == "e2e-run-sh-bypass" and m.group(1) in ALLOWED_NON_CLI_E2E_SH:
                    continue
                if kind == "example-run-sh-bypass" and (
                    m.group(1).startswith(ALLOWED_NON_CLI_DOC_SH)
                    or "evaluations/run_eval.sh mani-ood" in text
                ):
                    continue
                hits.append(
                    {
                        "path": path,
                        "line": lineno,
                        "kind": kind,
                        "snippet": text[:120],
                    }
                )
                break
    return hits[:20]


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


def build_brief(
    repo_root: Path, base: str, head: str, *, since: str | None = None
) -> dict[str, object]:
    """Assemble the preflight contract-graph and blast-radius brief."""
    merge_base = _git(repo_root, "merge-base", base, head).strip()
    pr_files = {
        line.strip()
        for line in _git(
            repo_root, "diff", "--name-only", f"{merge_base}..{head}"
        ).splitlines()
        if line.strip()
    }
    diff_start = (
        _git(repo_root, "merge-base", since, head).strip() if since else merge_base
    )
    numstat = _git(repo_root, "diff", "--numstat", f"{diff_start}..{head}")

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
        if since and path not in pr_files:
            continue
        changed_files.add(path)
        if ins.isdigit():
            total_added += int(ins)
        if dels.isdigit():
            total_deleted += int(dels)
        partitions[_classify_file(path)].append(path)

    # Extract diff only on non-doc text files for contract tokens + doc headings separately.
    diff_cmd = ["diff", "-U0", f"{diff_start}..{head}", "--"]
    if since:
        non_doc = sorted(
            f
            for f in changed_files
            if not f.startswith("docs/") and not f.endswith((".svg", ".png"))
        )
        diff_text = _git(repo_root, *diff_cmd, *non_doc) if non_doc else ""
    else:
        diff_text = _git(repo_root, *diff_cmd, ":!docs/", ":!*.svg", ":!*.png")
    tokens = _extract_contract_tokens(diff_text)
    untouched = _find_untouched_consumers(repo_root, head, changed_files, tokens)

    core_for_history = (
        partitions["shared_infra"]
        + partitions["workflows_install"]
        + partitions["feature_code"]
    )
    history = _recent_history(repo_root, merge_base, core_for_history, limit=12)
    changed_py = [f for f in changed_files if f.endswith(".py")]
    added_files = {
        line.strip()
        for line in _git(
            repo_root,
            "diff",
            "--diff-filter=A",
            "--name-only",
            f"{diff_start}..{head}",
            check=False,
        ).splitlines()
        if line.strip()
    }
    design_signals = _scan_design_structure(repo_root, head, changed_py)
    churn_hotspots = _scan_churn_hotspots(repo_root, merge_base, head, pr_files)
    added_attr_probes = _scan_added_attr_probes(repo_root, diff_start, head, changed_py)
    brittle_hacks = _scan_brittle_hacks(repo_root, diff_start, head, changed_py)
    test_signals = _scan_test_signals(
        repo_root, diff_start, head, changed_py, added_files
    )
    tooling_signals = _scan_tooling_signals(repo_root, diff_start, head, changed_files)
    docs_signals = _scan_docs_signals(repo_root, head, changed_files)
    cli_bypass_signals = _scan_cli_bypass_signals(
        repo_root, diff_start, head, changed_files
    )

    total_changed_lines = total_added + total_deleted
    needs_blind_pass = bool(
        partitions["shared_infra"]
        or len(changed_files) > 15
        or total_changed_lines > 1000
    )

    return {
        "base": base,
        "since": since,
        "merge_base": merge_base[:12],
        "head": _git(repo_root, "rev-parse", "--short=12", head).strip(),
        "total_files": len(changed_files),
        "total_added": total_added,
        "total_deleted": total_deleted,
        "needs_blind_pass": needs_blind_pass,
        "partitions": {k: sorted(v) for k, v in partitions.items() if v},
        "design_signals": design_signals,
        "churn_hotspots": churn_hotspots,
        "added_attr_probes": added_attr_probes,
        "brittle_hacks": brittle_hacks,
        "test_signals": test_signals,
        "tooling_signals": tooling_signals,
        "docs_signals": docs_signals,
        "cli_bypass_signals": cli_bypass_signals,
        "untouched_consumers": untouched,
        "recent_main_history": history,
    }


def _render_text(brief: dict[str, object]) -> str:
    since_note = f" (delta since {brief['since']})" if brief.get("since") else ""
    lines = [
        f"Preflight brief: head {brief['head']} vs {brief['base']} (merge-base {brief['merge_base']}){since_note}",
        f"Scope: {brief['total_files']} files (+{brief['total_added']}/-{brief['total_deleted']} lines) · blind_pass_required={brief['needs_blind_pass']}",
        "",
        "Partitions:",
    ]
    partitions: dict[str, list[str]] = brief["partitions"]  # type: ignore[assignment]
    for bucket, files in partitions.items():
        preview = ", ".join(files[:6])
        suffix = f" (+{len(files) - 6} more)" if len(files) > 6 else ""
        lines.append(f"  - {bucket} ({len(files)}): {preview}{suffix}")

    design_signals: list[dict[str, object]] = brief["design_signals"]  # type: ignore[assignment]
    if design_signals:
        lines.append("")
        lines.append(
            f"Design structure signals (AST audit of changed .py files, {len(design_signals)} flagged):"
        )
        for sig in design_signals:
            flags = ", ".join(sig["flags"])  # type: ignore[arg-type]
            lines.append(
                f"  - {sig['path']} ({sig['lines']}L): "
                f"classes={sig['classes']}, top_funcs={sig['top_funcs']}, "
                f"globals={sig['globals']} (mutable={sig['mutable_globals']}), "
                f"elif>=3={sig['long_elifs']} (max={sig['max_elif']}), "
                f"feature_switches={sig['feature_switches']}, "
                f"defensive_guards={sig['defensive_guards']}, "
                f"locks={sig['max_class_locks']}, "
                f"bypass_kwargs={sig['bypass_kwargs']}, "
                f"daemon_threads={sig['daemon_threads']}, "
                f"max_fn={sig['max_func_lines']}L ({sig['hot_func']}), "
                f"max_nest={sig['max_nesting']} -> [{flags}]"
            )

    churn_hotspots: list[dict[str, object]] = brief.get("churn_hotspots", [])  # type: ignore[assignment]
    if churn_hotspots:
        lines.append("")
        lines.append(
            f"Churn hotspots ({len(churn_hotspots)} repeatedly patched product file(s) — step back and check design):"
        )
        for item in churn_hotspots:
            lines.append(
                f"  - {item['path']}: {item['commits']} PR commits "
                f"({item['fix_commits']} fix), net {int(item['net_lines']):+d}L "  # type: ignore[arg-type]
                f"(+{item['added']}/-{item['deleted']})"
            )

    added_attr_probes: list[dict[str, object]] = brief.get("added_attr_probes", [])  # type: ignore[assignment]
    if added_attr_probes:
        lines.append("")
        lines.append(
            f"Added hasattr/getattr probes in rlinf/ ({len(added_attr_probes)} — audit against mock-appeasing guards):"
        )
        for item in added_attr_probes[:20]:
            tag = " [self-probe]" if item["self_probe"] else ""
            lines.append(f"  - {item['path']}:{item['line']}{tag}: `{item['snippet']}`")
        if len(added_attr_probes) > 20:
            lines.append(f"  - ... (+{len(added_attr_probes) - 20} more)")

    brittle_hacks: list[dict[str, object]] = brief.get("brittle_hacks", [])  # type: ignore[assignment]
    if brittle_hacks:
        lines.append("")
        lines.append(
            f"Encapsulation & brittle-hack signals in rlinf/ ({len(brittle_hacks)} — prefer OOP/dynamic derivation over heuristics):"
        )
        for item in brittle_hacks[:25]:
            lines.append(
                f"  - {item['path']}:{item['line']} [{item['rule']}] {item['message']}"
            )
        if len(brittle_hacks) > 25:
            lines.append(f"  - ... (+{len(brittle_hacks) - 25} more)")

    test_signals: dict[str, object] = brief.get("test_signals", {})  # type: ignore[assignment]
    if test_signals:
        lines.append("")
        hits: list[dict[str, object]] = test_signals.get("hygiene_hits", [])  # type: ignore[assignment]
        per_file: list[dict[str, object]] = test_signals.get("per_file", [])  # type: ignore[assignment]
        new_files: list[str] = test_signals.get("new_unit_test_files", [])  # type: ignore[assignment]
        lines.append(
            f"Test hygiene & mock signals ({len(per_file)} file(s), {len(hits)} hygiene hit(s) — prefer real objects and CI deps over mocks):"
        )
        if new_files:
            lines.append(
                f"  - new unit-test files (verify each is a new component): {', '.join(new_files)}"
            )
        for item in per_file:
            skips = item.get("importorskip", [])
            skip_note = f", importorskip={skips}" if skips else ""
            new_tag = " [NEW]" if item.get("is_new") else ""
            lines.append(
                f"  - {item['path']}{new_tag}: mocks={item['mock_objects']}, "
                f"patches={item['patches']} (rlinf={item['rlinf_patches']}), "
                f"sys_modules_fakes={item['sys_modules_fakes']}, "
                f"__new__/unwrap={item['dunder_new']}, "
                f"mock_asserts={item['mock_asserts']}/real_asserts={item['real_asserts']}"
                f"{skip_note}"
            )
        for item in hits[:25]:
            lines.append(
                f"  - {item['path']}:{item['line']} [{item['severity']} {item['rule']}] {item['message']}"
            )
        if len(hits) > 25:
            lines.append(f"  - ... (+{len(hits) - 25} more)")

    tooling_signals: dict[str, object] = brief["tooling_signals"]  # type: ignore[assignment]
    if tooling_signals:
        lines.append("")
        lines.append(
            f"Tooling & install signals: {tooling_signals['total_tooling_files']} files "
            f"(install.sh={tooling_signals['touches_install_sh']}, workflows={tooling_signals['touches_workflows']})"
        )
        for item in tooling_signals["flagged"]:  # type: ignore[attr-defined]
            lines.append(f"  - {item}")

    docs_signals: dict[str, object] = brief["docs_signals"]  # type: ignore[assignment]
    if docs_signals:
        lines.append("")
        lines.append(
            f"Docs & IA signals: en={docs_signals['en_count']}, zh={docs_signals['zh_count']}, "
            f"index/partials={len(docs_signals['index_or_partial_touched'])}"  # type: ignore[arg-type]
        )
        if docs_signals["index_or_partial_touched"]:
            lines.append(
                f"  - index/partials: {', '.join(docs_signals['index_or_partial_touched'])}"  # type: ignore[arg-type]
            )
        if docs_signals["dense_pages"]:
            top_dense = ", ".join(
                f"{d['path']} ({d['max_para_words']}w)"
                for d in docs_signals["dense_pages"]  # type: ignore[attr-defined]
            )
            lines.append(f"  - dense paragraphs: {top_dense}")

    cli_bypass: list[dict[str, object]] = brief["cli_bypass_signals"]  # type: ignore[assignment]
    if cli_bypass:
        lines.append("")
        lines.append(
            f"CLI-first bypass signals ({len(cli_bypass)} added line(s) bypassing rlinf-cli):"
        )
        for item in cli_bypass:
            lines.append(
                f"  - {item['path']}:{item['line']} [{item['kind']}] `{item['snippet']}`"
            )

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
        "--since",
        default=None,
        help="Optional prior reviewed SHA to scope Round 2+ deltas without pulling in merged upstream commits.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Output JSON instead of text."
    )
    args = parser.parse_args(argv)

    root = _repo_root()
    brief = build_brief(root, args.base, args.head, since=args.since)
    if args.json:
        print(json.dumps(brief, indent=2))
    else:
        print(_render_text(brief))
    return 0


if __name__ == "__main__":
    sys.exit(main())
