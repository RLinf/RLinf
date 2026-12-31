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

"""Check changed RLinf code: lint, package layout, headers, CI filters, test layout.

Usage::

    python3 .agents/skills/code/check.py            # files changed against main
    python3 .agents/skills/code/check.py FILE ...

``pre-commit`` runs Ruff with ``--fix``, so it may rewrite files in place; run
the check again after it does.
"""

from __future__ import annotations

import ast
import datetime
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import route  # noqa: E402

CI_WORKFLOW = ".github/workflows/ci-tests.yml"
HEADER = re.compile(r"# Copyright (\d{4}) The RLinf Authors\.")


def check_pre_commit(paths: list[str]) -> list[route.Finding]:
    if not shutil.which("pre-commit"):
        print("skipped: pre-commit is not installed (pip install pre-commit)")
        return []
    result = subprocess.run(
        ["pre-commit", "run", "--files", *paths],
        cwd=route.REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return []
    print(result.stdout + result.stderr)
    return [
        route.Finding(
            "major",
            ".pre-commit-config.yaml",
            None,
            "code/pre-commit",
            "pre-commit failed on the changed files (output above); fix what it reports",
        )
    ]


def check_init() -> list[route.Finding]:
    result = subprocess.run(
        [sys.executable, "tests/unit_tests/check_missing_init.py"],
        cwd=route.REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return [
        route.Finding(
            "major",
            line.strip()[2:],
            None,
            "code/init",
            "has Python files but no __init__.py",
        )
        for line in result.stdout.splitlines()
        if line.strip().startswith("- ")
    ]


def check_header(path: str) -> list[route.Finding]:
    head = (route.REPO_ROOT / path).read_text(encoding="utf-8").splitlines()[:5]
    years = [m[1] for line in head if (m := HEADER.match(line))]
    if not years:
        return [
            route.Finding(
                "major",
                path,
                1,
                "code/license",
                "new file without '# Copyright <year> The RLinf Authors.'; "
                "a vendored file keeps its upstream header",
            )
        ]
    year = str(datetime.date.today().year)
    if years[0] != year:
        return [
            route.Finding(
                "minor",
                path,
                1,
                "code/license",
                f"new file carries {years[0]}; use {year} unless it moved from another path",
            )
        ]
    return []


def flatten(items: object) -> list[str]:
    """Patterns from a filter, with YAML aliases (nested lists) expanded."""
    if isinstance(items, str):
        return [items]
    if isinstance(items, dict):
        return [p for value in items.values() for p in flatten(value)]
    return [p for item in items for p in flatten(item)]


def check_ci_filters(changes: list[route.Change]) -> list[route.Finding]:
    """Replay CI's filter-coverage-test: every changed file it tracks is covered."""
    try:
        import yaml
    except ImportError:
        print("skipped: CI filter coverage needs PyYAML (pip install pyyaml)")
        return []
    workflow = yaml.safe_load(
        (route.REPO_ROOT / CI_WORKFLOW).read_text(encoding="utf-8")
    )
    filters = next(
        yaml.safe_load(step["with"]["filters"])
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if str(step.get("uses", "")).startswith("dorny/paths-filter")
    )
    tracked = [route.glob_regex(p) for p in flatten(filters["all_changes_filter"])]
    covered = [route.glob_regex(p) for p in flatten(filters["checked_files_filter"])]
    return [
        route.Finding(
            "major",
            c.path,
            None,
            "code/ci-filter",
            f"matches no path filter in {CI_WORKFLOW}; add it to the filter whose "
            "tests exercise it",
        )
        for c in changes
        if c.status in ("A", "M")
        and any(r.match(c.path) for r in tracked)
        and not any(r.match(c.path) for r in covered)
    ]


def check_defensive_attr_probes(selection: route.Selection) -> list[route.Finding]:
    """Flag added hasattr/3-arg getattr calls in product code under rlinf/."""
    findings: list[route.Finding] = []
    for change in selection.changes:
        if (
            change.status == "D"
            or not change.path.startswith("rlinf/")
            or not change.path.endswith(".py")
        ):
            continue
        source = (route.REPO_ROOT / change.path).read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=change.path)
        except SyntaxError:
            continue
        lines = selection.lines(change)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                continue
            is_hasattr = node.func.id == "hasattr" and len(node.args) >= 2
            is_getattr_default = node.func.id == "getattr" and len(node.args) >= 3
            if not (is_hasattr or is_getattr_default):
                continue
            if lines is not None and node.lineno not in lines:
                continue
            target = node.args[0]
            snippet = ast.get_source_segment(source, node) or node.func.id
            snippet = " ".join(snippet.split())
            if isinstance(target, ast.Name) and target.id == "self":
                findings.append(
                    route.Finding(
                        "major",
                        change.path,
                        node.lineno,
                        "code/defensive-attr-probe",
                        f"defensive `{snippet}` probes `self`; initialize the attribute in "
                        "`__init__` and access it directly instead of working around "
                        "mock/partial-init tests",
                    )
                )
            else:
                findings.append(
                    route.Finding(
                        "minor",
                        change.path,
                        node.lineno,
                        "code/defensive-attr-probe",
                        f"added `{snippet}`; access RLinf objects directly instead of "
                        "guarding for mocks/stubs (keep only for optional external or "
                        "runtime-version APIs)",
                    )
                )
    return findings


IDENT_OR_MOD_RE = re.compile(r"^(?:[a-z][a-z0-9_]*|rlinf(?:\.[a-z0-9_]+)+)$")


def _uses_dunder_file(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Name) and n.id == "__file__" for n in ast.walk(node))


def _dirname_nesting(node: ast.AST) -> int:
    if not isinstance(node, ast.Call):
        return 0
    fn = node.func
    is_dirname = (isinstance(fn, ast.Attribute) and fn.attr == "dirname") or (
        isinstance(fn, ast.Name) and fn.id == "dirname"
    )
    if not is_dirname or not node.args:
        return 0
    return 1 + _dirname_nesting(node.args[0])


def _is_type_name_or_module(node: ast.AST) -> bool:
    if not isinstance(node, ast.Attribute):
        return False
    if node.attr not in ("__module__", "__name__", "__qualname__"):
        return False
    val = node.value
    if (
        isinstance(val, ast.Call)
        and isinstance(val.func, ast.Name)
        and val.func.id == "type"
    ):
        return True
    return isinstance(val, ast.Attribute) and val.attr == "__class__"


def scan_brittle_hacks(
    source: str,
    tree: ast.AST,
    lines: set[int] | None,
) -> list[tuple[str, str, int, str]]:
    """Return ``(severity, rule, lineno, message)`` hits for encapsulation/layout hacks."""
    hits: list[tuple[str, str, int, str]] = []
    seen: set[tuple[str, int]] = set()
    local_classes = {
        stmt.name
        for stmt in getattr(tree, "body", ())
        if isinstance(stmt, ast.ClassDef)
    }

    def _add(sev: str, rule: str, node: ast.AST, msg: str) -> None:
        lineno = getattr(node, "lineno", 0)
        if not lineno or (lines is not None and lineno not in lines):
            return
        key = (rule, lineno)
        if key in seen:
            return
        seen.add(key)
        hits.append((sev, rule, lineno, msg))

    def _snippet(node: ast.AST) -> str:
        raw = ast.get_source_segment(source, node) or type(node).__name__
        text = " ".join(raw.split())
        return text if len(text) <= 90 else f"{text[:87]}..."

    for node in ast.walk(tree):
        # 1. Call-frame inspection hacks (sys._getframe / inspect.currentframe / inspect.stack)
        if isinstance(node, ast.Call):
            fn = node.func
            if (
                (isinstance(fn, ast.Attribute) and fn.attr == "_getframe")
                or (isinstance(fn, ast.Name) and fn.id == "_getframe")
                or (
                    isinstance(fn, ast.Attribute)
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id == "inspect"
                    and fn.attr in ("currentframe", "stack")
                )
            ):
                _add(
                    "major",
                    "code/frame-hack",
                    node,
                    f"frame inspection `{_snippet(node)}`; replace with explicit state, "
                    "a class/metaclass contract, or a re-entrancy flag",
                )

            # 2. Runtime inspect.signature sniffing
            if (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "inspect"
                and fn.attr == "signature"
            ):
                _add(
                    "minor",
                    "code/signature-sniff",
                    node,
                    f"added `{_snippet(node)}`; keep class contracts encapsulated via OOP "
                    "(metaclass `__call__`, `__new__`, subclassing, or explicit methods) "
                    "instead of sniffing parameter names",
                )

            # 3. Nested os.path.dirname(os.path.dirname(__file__))
            if _dirname_nesting(node) >= 2 and _uses_dunder_file(node):
                _add(
                    "major",
                    "code/path-layout-hack",
                    node,
                    f"repo-layout assumption `{_snippet(node)}`; installed wheels do not "
                    "share source-tree paths—use `importlib.metadata` or explicit config",
                )

            # 4. env.setdefault("PYTHONPATH", ...)
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr == "setdefault"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "PYTHONPATH"
            ):
                _add(
                    "major",
                    "code/path-layout-hack",
                    node,
                    f"PYTHONPATH injection `{_snippet(node)}`; target venvs should "
                    "provide the package directly instead of mutating PYTHONPATH",
                )

            # 5. type(x).__module__.startswith(...) / .endswith(...)
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr in ("startswith", "endswith")
                and _is_type_name_or_module(fn.value)
            ):
                _add(
                    "minor",
                    "code/string-type-sniff",
                    node,
                    f"string-based type sniff `{_snippet(node)}`; use `isinstance(...)` "
                    "(with `sys.modules.get(...)` for optional deps) or polymorphism",
                )

        # 6. Path(__file__)...parents[N]
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "parents"
            and _uses_dunder_file(node.value)
        ):
            _add(
                "major",
                "code/path-layout-hack",
                node,
                f"repo-layout assumption `{_snippet(node)}`; installed wheels do not "
                "share source-tree paths—use `importlib.metadata` or explicit config",
            )

        # 7. Writing env["PYTHONPATH"] = ...
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for tgt in targets:
                if (
                    isinstance(tgt, ast.Subscript)
                    and isinstance(tgt.slice, ast.Constant)
                    and tgt.slice.value == "PYTHONPATH"
                ):
                    _add(
                        "major",
                        "code/path-layout-hack",
                        node,
                        f"PYTHONPATH mutation `{_snippet(node)}`; target venvs should "
                        "provide the package directly instead of mutating PYTHONPATH",
                    )

        # 8. "site-packages" / "dist-packages" layout checks
        if isinstance(node, ast.Constant) and node.value in (
            "site-packages",
            "dist-packages",
        ):
            _add(
                "major",
                "code/path-layout-hack",
                node,
                f"install-layout heuristic `{node.value!r}`; use `importlib.metadata` "
                "(PEP 610) or an explicit contract instead of path-string checks",
            )

        # 9. type(x).__module__ == "..." / in (...)
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(_is_type_name_or_module(op) for op in operands) and any(
                isinstance(op, ast.Constant) and isinstance(op.value, str)
                for op in operands
            ):
                _add(
                    "minor",
                    "code/string-type-sniff",
                    node,
                    f"string-based type sniff `{_snippet(node)}`; use `isinstance(...)` "
                    "or polymorphism instead of comparing `__module__`/`__name__`",
                )

        # 10. Cross-module private member access on an external class (e.g. HTTPServer._has_torch)
        if (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and not node.attr.startswith("__")
            and isinstance(node.value, ast.Name)
            and node.value.id[0].isupper()
            and node.value.id not in local_classes
            and not node.value.id.isupper()
        ):
            _add(
                "minor",
                "code/cross-private-access",
                node,
                f"cross-module private access `{_snippet(node)}`; expose a public "
                "method/property on the owning class instead of reaching into `_` internals",
            )

        # 11. Large hardcoded identifier sets/tuples (>= 8 method/field/module names)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            val = node.value
            target_name: str | None = None
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                target_name = node.target.id
            elif (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                target_name = node.targets[0].id
            if target_name in ("__all__", "_LAZY_EXPORTS", None):
                continue
            seq_node: ast.AST | None = val
            if (
                isinstance(val, ast.Call)
                and isinstance(val.func, ast.Name)
                and val.func.id in ("frozenset", "set", "tuple")
                and len(val.args) == 1
            ):
                seq_node = val.args[0]
            if isinstance(seq_node, (ast.Set, ast.Tuple, ast.List)):
                str_items = [
                    el.value
                    for el in seq_node.elts
                    if isinstance(el, ast.Constant) and isinstance(el.value, str)
                ]
                if len(str_items) == len(seq_node.elts) and len(str_items) >= 8:
                    if all(IDENT_OR_MOD_RE.fullmatch(s) for s in str_items):
                        _add(
                            "minor",
                            "code/hardcoded-name-set",
                            node,
                            f"large hardcoded identifier list `{target_name}` ({len(str_items)} items); "
                            "derive from the authoritative class/dataclass/package (`__mro__`, "
                            "`dataclasses.fields`, `pkgutil.iter_modules`, or a `@` decorator)",
                        )

    return hits


def check_brittle_hacks(selection: route.Selection) -> list[route.Finding]:
    """Flag frame hacks, layout heuristics, string-type/signature sniffing, and mirror lists."""
    findings: list[route.Finding] = []
    for change in selection.changes:
        if (
            change.status == "D"
            or not change.path.startswith("rlinf/")
            or not change.path.endswith(".py")
        ):
            continue
        source = (route.REPO_ROOT / change.path).read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=change.path)
        except SyntaxError:
            continue
        lines = selection.lines(change)
        for sev, rule, lineno, msg in scan_brittle_hacks(source, tree, lines):
            findings.append(route.Finding(sev, change.path, lineno, rule, msg))
    return findings


ADHOC_DUMP_TEST_RE = re.compile(
    r"^test_(?:(?:clean_)?review|round\d+|pr\d+|phase\d+.*regress(?:ion)?s?|.*_audit_regress(?:ion)?s?)(?:_|$)"
)
MAX_TEST_FUNCTION_LINES = 120
MAX_MOCK_OBJECTS_PER_TEST = 5
BAD_TEST_FILE_RE = re.compile(
    r"tests/unit_tests/test_(?:fix|bug|regression|issue|pr|patch|review|round)\w*\.py\Z"
)
MOCK_CTOR_NAMES = frozenset({"MagicMock", "Mock", "AsyncMock", "create_autospec"})
MOCK_ASSERT_METHODS = frozenset(
    {
        "assert_called",
        "assert_called_once",
        "assert_called_with",
        "assert_called_once_with",
        "assert_any_call",
        "assert_has_calls",
        "assert_not_called",
    }
)


def _is_sys_modules_expr(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
        and node.attr == "modules"
    )


def _is_none_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _is_sys_modules_fake_call(node: ast.AST) -> bool:
    """Return whether ``node`` injects a non-None fake module via ``setitem(sys.modules, k, v)``."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "setitem"
        and len(node.args) >= 3
        and _is_sys_modules_expr(node.args[0])
        and not _is_none_constant(node.args[2])
    )


def _is_sys_modules_fake_assign(node: ast.AST) -> bool:
    """Return whether ``node`` assigns ``sys.modules[...] = <non-None>``."""
    if not isinstance(node, ast.Assign) or _is_none_constant(node.value):
        return False
    return any(
        isinstance(target, ast.Subscript) and _is_sys_modules_expr(target.value)
        for target in node.targets
    )


def _is_rlinf_public_patch_call(node: ast.AST) -> bool:
    """Return whether ``node`` is ``patch("rlinf.<public>", ...)``."""
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    is_patch = (isinstance(fn, ast.Name) and fn.id == "patch") or (
        isinstance(fn, ast.Attribute) and fn.attr == "patch"
    )
    if not (
        is_patch
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and node.args[0].value.startswith("rlinf.")
    ):
        return False
    leaf = node.args[0].value.rsplit(".", 1)[-1]
    return not (leaf.startswith("_") and not leaf.startswith("__"))


def _count_sys_modules_fakes(tree: ast.AST) -> int:
    return sum(
        1
        for node in ast.walk(tree)
        if _is_sys_modules_fake_call(node) or _is_sys_modules_fake_assign(node)
    )


def _count_rlinf_public_patches(tree: ast.AST) -> int:
    return sum(1 for node in ast.walk(tree) if _is_rlinf_public_patch_call(node))


def _is_mock_ctor_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    return (isinstance(fn, ast.Name) and fn.id in MOCK_CTOR_NAMES) or (
        isinstance(fn, ast.Attribute) and fn.attr in MOCK_CTOR_NAMES
    )


def _count_test_fn_mock_and_asserts(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[int, int, int]:
    """Return ``(mock_ctors, mock_asserts, real_asserts)`` inside one test function."""
    mock_ctors = 0
    mock_asserts = 0
    real_asserts = 0
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Assert):
            real_asserts += 1
        elif isinstance(sub, ast.Call):
            if _is_mock_ctor_call(sub):
                mock_ctors += 1
            fn = sub.func
            if isinstance(fn, ast.Attribute):
                if fn.attr in MOCK_ASSERT_METHODS:
                    mock_asserts += 1
                elif (
                    fn.attr in ("raises", "warns", "fail")
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id == "pytest"
                ) or (
                    fn.attr.startswith(("assert", "_assert"))
                    and fn.attr not in MOCK_ASSERT_METHODS
                ):
                    real_asserts += 1
            elif isinstance(fn, ast.Name) and fn.id.startswith(("assert", "_assert")):
                real_asserts += 1
    return mock_ctors, mock_asserts, real_asserts


def summarize_test_mock_signals(
    tree: ast.AST,
    lines: set[int] | None,
) -> dict[str, object]:
    """Compute objective mock/patch/importorskip counts on changed lines of a test file."""
    mock_objects = 0
    patches = 0
    rlinf_patches = 0
    sys_modules_fakes = 0
    dunder_new = 0
    mock_asserts = 0
    real_asserts = 0
    importorskip_mods: list[str] = []

    def _in_scope(node: ast.AST) -> bool:
        lineno = getattr(node, "lineno", 0)
        return bool(lineno) and (lines is None or lineno in lines)

    for node in ast.walk(tree):
        if not _in_scope(node):
            continue
        if isinstance(node, ast.Assert):
            real_asserts += 1
        elif _is_sys_modules_fake_assign(node):
            sys_modules_fakes += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            if _is_mock_ctor_call(node):
                mock_objects += 1
            if _is_sys_modules_fake_call(node):
                sys_modules_fakes += 1
            if (isinstance(fn, ast.Attribute) and fn.attr == "__new__") or (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "inspect"
                and fn.attr == "unwrap"
            ):
                dunder_new += 1
            if isinstance(fn, ast.Attribute) and fn.attr in MOCK_ASSERT_METHODS:
                mock_asserts += 1
            elif (
                isinstance(fn, ast.Attribute)
                and (
                    (
                        fn.attr in ("raises", "warns", "fail")
                        and isinstance(fn.value, ast.Name)
                        and fn.value.id == "pytest"
                    )
                    or fn.attr.startswith(("assert", "_assert"))
                )
            ) or (isinstance(fn, ast.Name) and fn.id.startswith(("assert", "_assert"))):
                real_asserts += 1
            is_monkeypatch_setattr = (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "monkeypatch"
                and fn.attr == "setattr"
            )
            is_patch_object = (
                isinstance(fn, ast.Attribute)
                and fn.attr == "object"
                and (
                    (isinstance(fn.value, ast.Name) and fn.value.id == "patch")
                    or (
                        isinstance(fn.value, ast.Attribute) and fn.value.attr == "patch"
                    )
                )
            )
            is_patch_call = (isinstance(fn, ast.Name) and fn.id == "patch") or (
                isinstance(fn, ast.Attribute) and fn.attr == "patch"
            )
            if is_monkeypatch_setattr or is_patch_object or is_patch_call:
                patches += 1
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and node.args[0].value.startswith("rlinf.")
                ):
                    rlinf_patches += 1
            if (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "pytest"
                and fn.attr == "importorskip"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                importorskip_mods.append(node.args[0].value)

    return {
        "mock_objects": mock_objects,
        "patches": patches,
        "rlinf_patches": rlinf_patches,
        "sys_modules_fakes": sys_modules_fakes,
        "dunder_new": dunder_new,
        "mock_asserts": mock_asserts,
        "real_asserts": real_asserts,
        "importorskip": sorted(set(importorskip_mods)),
    }


def _is_stateful_model_test(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether ``node`` wraps a Hypothesis ``RuleBasedStateMachine`` test."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.ClassDef):
            for base in sub.bases:
                if (
                    isinstance(base, ast.Name) and base.id == "RuleBasedStateMachine"
                ) or (
                    isinstance(base, ast.Attribute)
                    and base.attr == "RuleBasedStateMachine"
                ):
                    return True
        if isinstance(sub, ast.Call):
            fn = sub.func
            if (isinstance(fn, ast.Name) and fn.id == "run_state_machine_as_test") or (
                isinstance(fn, ast.Attribute) and fn.attr == "run_state_machine_as_test"
            ):
                return True
    return False


def _count_dunder_new_targets(tree: ast.AST) -> dict[str, int]:
    """Count ``.__new__(...)`` calls outside ``def __new__`` bodies, keyed by target class."""
    counts: dict[str, int] = {}

    def _walk(node: ast.AST, in_dunder_new: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name == "__new__"
        ):
            in_dunder_new = True
        elif (
            not in_dunder_new
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "__new__"
        ):
            key = _dunder_new_target_key(node)
            counts[key] = counts.get(key, 0) + 1
        for child in ast.iter_child_nodes(node):
            _walk(child, in_dunder_new)

    _walk(tree, False)
    return counts


def _dunder_new_target_key(node: ast.Call) -> str:
    """Return canonical target-class name for ``object.__new__(Cls)`` or ``Cls.__new__(Cls)``."""
    fn = node.func
    assert isinstance(fn, ast.Attribute)
    if isinstance(fn.value, ast.Name) and fn.value.id == "object" and node.args:
        return ast.unparse(node.args[0])
    return ast.unparse(fn.value)


def scan_test_hygiene(
    source: str,
    tree: ast.AST,
    lines: set[int] | None,
    *,
    is_unit_test: bool,
    is_helper_module: bool = False,
    base_new_counts: dict[str, int] | None = None,
    base_sys_modules_fakes: int | None = None,
    base_rlinf_public_patches: int | None = None,
) -> list[tuple[str, str, int, str]]:
    """Return ``(severity, rule, lineno, message)`` hits for brittle test patterns."""
    hits: list[tuple[str, str, int, str]] = []
    seen: set[tuple[str, int]] = set()
    head_new_counts = (
        _count_dunder_new_targets(tree) if base_new_counts is not None else None
    )
    allow_sys_modules_fakes = (
        base_sys_modules_fakes is not None
        and _count_sys_modules_fakes(tree) <= base_sys_modules_fakes
    )
    allow_rlinf_public_patches = (
        base_rlinf_public_patches is not None
        and _count_rlinf_public_patches(tree) <= base_rlinf_public_patches
    )

    def _add(sev: str, rule: str, node: ast.AST, msg: str) -> None:
        lineno = getattr(node, "lineno", 0)
        if not lineno or (lines is not None and lineno not in lines):
            return
        key = (rule, lineno)
        if key in seen:
            return
        seen.add(key)
        hits.append((sev, rule, lineno, msg))

    def _snippet(node: ast.AST) -> str:
        raw = ast.get_source_segment(source, node) or type(node).__name__
        text = " ".join(raw.split())
        return text if len(text) <= 90 else f"{text[:87]}..."

    def _is_private_name(name: str) -> bool:
        return name.startswith("_") and not name.startswith("__")

    def _walk(node: ast.AST, in_dunder_new: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name == "__new__"
        ):
            in_dunder_new = True

        # 1. Review-round / PR grab-bag test names, mega-tests, and mock-dominated tests.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name.startswith("test_")
        ):
            if ADHOC_DUMP_TEST_RE.match(node.name):
                _add(
                    "major",
                    "code/test-adhoc-dump-name",
                    node,
                    f"ad-hoc grab-bag test name `{node.name}`; name the test after the "
                    "contract it verifies or add a rule/invariant to a stateful model",
                )
            span = (node.end_lineno or node.lineno) - node.lineno + 1
            if span > MAX_TEST_FUNCTION_LINES and not _is_stateful_model_test(node):
                _add(
                    "minor",
                    "code/test-mega-function",
                    node,
                    f"test `{node.name}` is {span} lines (>{MAX_TEST_FUNCTION_LINES}); "
                    "split into focused contract tests or replace with a Hypothesis model",
                )
            if is_unit_test and not is_helper_module:
                mock_ctors, mock_asserts, real_asserts = (
                    _count_test_fn_mock_and_asserts(node)
                )
                if mock_asserts >= 1 and real_asserts == 0:
                    _add(
                        "major",
                        "code/test-mock-only-assertions",
                        node,
                        f"test `{node.name}` only asserts mock calls ({mock_asserts} "
                        "`assert_called*` and 0 real assertions); verify observable state "
                        "or behavior on real objects instead",
                    )
                elif mock_ctors >= MAX_MOCK_OBJECTS_PER_TEST:
                    _add(
                        "minor",
                        "code/test-mock-heavy",
                        node,
                        f"test `{node.name}` constructs {mock_ctors} Mock/MagicMock "
                        f"objects (>={MAX_MOCK_OBJECTS_PER_TEST}); construct real objects "
                        "or use `testing_workers.py` builders instead",
                    )

        # 2. Injecting fake modules into sys.modules (setting None to test missing deps is allowed).
        if (
            is_unit_test
            and not is_helper_module
            and not allow_sys_modules_fakes
            and _is_sys_modules_fake_assign(node)
        ):
            _add(
                "major",
                "code/test-sys-modules-fake",
                node,
                f"fake module injected via `{_snippet(node)}`; install the real "
                "dependency in CI (`unit-tests.yml` or the matching e2e job) instead of "
                "faking modules in `sys.modules`",
            )

        if isinstance(node, ast.Call):
            fn = node.func

            if (
                is_unit_test
                and not is_helper_module
                and not allow_sys_modules_fakes
                and _is_sys_modules_fake_call(node)
            ):
                _add(
                    "major",
                    "code/test-sys-modules-fake",
                    node,
                    f"fake module injected via `{_snippet(node)}`; install the real "
                    "dependency in CI (`unit-tests.yml` or the matching e2e job) instead "
                    "of faking modules in `sys.modules`",
                )

            # 3. object.__new__(...) / Cls.__new__(...) and inspect.unwrap(...) bypassing real initialization.
            if (
                not in_dunder_new
                and isinstance(fn, ast.Attribute)
                and fn.attr == "__new__"
            ):
                target_key = _dunder_new_target_key(node)
                if (
                    base_new_counts is None
                    or head_new_counts is None
                    or head_new_counts.get(target_key, 0)
                    > base_new_counts.get(target_key, 0)
                ):
                    _add(
                        "major",
                        "code/test-object-new",
                        node,
                        f"added `{_snippet(node)}`; construct the real object or extract a "
                        "pure core class instead of bypassing `__init__`",
                    )
            if (
                is_unit_test
                and isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "inspect"
                and fn.attr == "unwrap"
            ):
                _add(
                    "major",
                    "code/test-object-new",
                    node,
                    f"added `{_snippet(node)}`; test through the public contract or a "
                    "pure core class instead of unwrapping worker decorators",
                )

            # 4. Patching private methods/attributes via monkeypatch, mock.patch, or setattr.
            if (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "monkeypatch"
                and fn.attr == "setattr"
                and (
                    (
                        len(node.args) >= 2
                        and isinstance(node.args[1], ast.Constant)
                        and isinstance(node.args[1].value, str)
                        and _is_private_name(node.args[1].value)
                    )
                    or (
                        len(node.args) >= 2
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                        and "." in node.args[0].value
                        and _is_private_name(node.args[0].value.rsplit(".", 1)[-1])
                    )
                )
            ):
                _add(
                    "major",
                    "code/test-private-patch",
                    node,
                    f"patching private member `{_snippet(node)}`; test through the public "
                    "contract and fake only external boundaries",
                )
            if (
                isinstance(fn, ast.Name)
                and fn.id == "setattr"
                and len(node.args) >= 3
                and not (
                    isinstance(node.args[0], ast.Name) and node.args[0].id == "self"
                )
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and _is_private_name(node.args[1].value)
            ):
                _add(
                    "major",
                    "code/test-private-patch",
                    node,
                    f"patching private member `{_snippet(node)}`; test through the public "
                    "contract and fake only external boundaries",
                )
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr == "object"
                and (
                    (isinstance(fn.value, ast.Name) and fn.value.id == "patch")
                    or (
                        isinstance(fn.value, ast.Attribute) and fn.value.attr == "patch"
                    )
                )
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and _is_private_name(node.args[1].value)
            ):
                _add(
                    "major",
                    "code/test-private-patch",
                    node,
                    f"patching private member `{_snippet(node)}`; test through the public "
                    "contract and fake only external boundaries",
                )
            if (
                (
                    (isinstance(fn, ast.Name) and fn.id == "patch")
                    or (isinstance(fn, ast.Attribute) and fn.attr == "patch")
                )
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and node.args[0].value.startswith("rlinf.")
                and _is_private_name(node.args[0].value.rsplit(".", 1)[-1])
            ):
                _add(
                    "major",
                    "code/test-private-patch",
                    node,
                    f"patching private RLinf symbol `{_snippet(node)}`; test through the "
                    "public contract and fake only external boundaries",
                )
            if (
                is_unit_test
                and not is_helper_module
                and not allow_rlinf_public_patches
                and _is_rlinf_public_patch_call(node)
            ):
                _add(
                    "minor",
                    "code/test-internal-patch",
                    node,
                    f"patching internal RLinf symbol `{_snippet(node)}`; prefer real "
                    "objects and fake only external boundaries",
                )

            # 5. time.sleep(...) in unit tests (prefer Events, Barriers, or virtual time).
            if (
                is_unit_test
                and isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "time"
                and fn.attr == "sleep"
            ):
                _add(
                    "minor",
                    "code/test-sleep-sync",
                    node,
                    f"added `{_snippet(node)}` in unit tests; prefer `Event`/`Barrier` "
                    "synchronization or explicit timestamps over sleep-based timing",
                )

        for child in ast.iter_child_nodes(node):
            _walk(child, in_dunder_new)

    _walk(tree, False)
    return hits


def _base_test_ratchet_counts(
    base: str, path: str
) -> tuple[dict[str, int] | None, int | None, int | None]:
    """Return merge-base counts of ``.__new__``, fake ``sys.modules``, and ``patch('rlinf...')``."""
    try:
        base_src = route.git("show", f"{route.merge_base(base)}:{path}")
        base_tree = ast.parse(base_src, filename=path)
    except (subprocess.CalledProcessError, SyntaxError):
        return None, None, None
    return (
        _count_dunder_new_targets(base_tree),
        _count_sys_modules_fakes(base_tree),
        _count_rlinf_public_patches(base_tree),
    )


def check_test_hygiene(selection: route.Selection) -> list[route.Finding]:
    """Ratchet guardrails on changed lines in tests/ against brittle whitebox mocks."""
    findings: list[route.Finding] = []
    for change in selection.changes:
        if (
            change.status == "D"
            or not change.path.startswith("tests/")
            or change.path.startswith("tests/robot_mocks/")
            or not change.path.endswith(".py")
        ):
            continue
        source = (route.REPO_ROOT / change.path).read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=change.path)
        except SyntaxError:
            continue
        lines = selection.lines(change)
        is_unit_test = change.path.startswith("tests/unit_tests/")
        is_helper_module = is_unit_test and not Path(change.path).name.startswith(
            "test_"
        )
        if selection.all_lines or change.status == "A":
            base_new_counts = base_sys_fakes = base_rlinf_patches = None
        else:
            base_new_counts, base_sys_fakes, base_rlinf_patches = (
                _base_test_ratchet_counts(selection.base, change.path)
            )
        for sev, rule, lineno, msg in scan_test_hygiene(
            source,
            tree,
            lines,
            is_unit_test=is_unit_test,
            is_helper_module=is_helper_module,
            base_new_counts=base_new_counts,
            base_sys_modules_fakes=base_sys_fakes,
            base_rlinf_public_patches=base_rlinf_patches,
        ):
            findings.append(route.Finding(sev, change.path, lineno, rule, msg))
    return findings


def main() -> int:
    parser = route.check_parser(__doc__.splitlines()[0])
    parser.add_argument(
        "--no-pre-commit",
        action="store_true",
        help="skip pre-commit (used when CI runs pre-commit in a separate job)",
    )
    args = parser.parse_args()
    selection = route.select("code", args)
    changes = list(selection.changes)
    present = [c for c in changes if c.status != "D"]
    findings = (
        check_pre_commit([c.path for c in present])
        if (present and not args.no_pre_commit)
        else []
    )
    if any(c.path.startswith("rlinf/") for c in changes):
        findings += check_init()
    for change in present:
        if change.status == "A" and change.path.endswith(".py"):
            findings += check_header(change.path)
        if change.status == "A" and re.fullmatch(
            r"tests/unit_tests/test_\w+\.py", change.path
        ):
            is_bad_name = bool(BAD_TEST_FILE_RE.match(change.path))
            findings.append(
                route.Finding(
                    "major" if is_bad_name else "minor",
                    change.path,
                    None,
                    "code/test-layout",
                    "new test file named after a fix/bug/PR; add these cases to the "
                    "owning component's file in tests/unit_tests/"
                    if is_bad_name
                    else "new test file; tests/unit_tests holds one file per component, "
                    "so add these cases to the component's file unless this is a new component",
                )
            )
    findings += check_defensive_attr_probes(selection)
    findings += check_brittle_hacks(selection)
    findings += check_test_hygiene(selection)
    findings += check_ci_filters(changes)
    return route.report("code", findings)


if __name__ == "__main__":
    raise SystemExit(main())
