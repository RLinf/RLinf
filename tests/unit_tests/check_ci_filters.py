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

"""Validate CI path-filter coverage and reusable-workflow job routing.

Invoked by ``filter-coverage-test`` in ``.github/workflows/ci-tests.yml`` and
runnable locally with ``python3 tests/unit_tests/check_ci_filters.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"

SUITE_WORKFLOWS: dict[str, tuple[str, str]] = {
    "docker-build.yml": ("docker_filter", "docker_filters"),
    "unit-tests.yml": ("unit_test_filter", "unit_filters"),
    "agent-e2e-tests.yml": ("agent_reason_filter", "agent_filters"),
    "sft-e2e-tests.yml": ("sft_filter", "sft_filters"),
    "embodied-e2e-tests.yml": ("embodied_filter", "embodied_filters"),
    "scheduler-tests.yml": ("scheduler_test_filter", "scheduler_filters"),
}

E2E_SELF_TRIGGER_WORKFLOWS = (
    "agent-e2e-tests.yml",
    "embodied-e2e-tests.yml",
    "sft-e2e-tests.yml",
    "scheduler-tests.yml",
)


def _flatten_patterns(item: object) -> list[str]:
    if isinstance(item, str):
        return [item]
    if isinstance(item, list):
        out: list[str] = []
        for elem in item:
            out.extend(_flatten_patterns(elem))
        return out
    if isinstance(item, dict):
        out = []
        for val in item.values():
            out.extend(_flatten_patterns(val))
        return out
    return []


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a dorny/paths-filter picomatch glob to a Python regex."""
    i = 0
    n = len(pattern)
    parts = ["^"]
    while i < n:
        ch = pattern[i]
        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
                    parts.append("(?:.*/)?")
                    i += 3
                else:
                    parts.append(".*")
                    i += 2
            else:
                parts.append("[^/]*")
                i += 1
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(ch))
            i += 1
    parts.append("$")
    return re.compile("".join(parts))


def _load_workflows() -> tuple[dict[str, dict], dict[str, list[re.Pattern[str]]], dict]:
    parsed: dict[str, dict] = {}
    for name in ("ci-tests.yml", *SUITE_WORKFLOWS):
        doc = yaml.safe_load((WORKFLOW_DIR / name).read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise RuntimeError(f"{name}: failed to parse YAML mapping")
        on_block = doc.get(True) or doc.get("on") or {}
        if isinstance(on_block, dict) and "workflow_call" in on_block:
            wc = on_block["workflow_call"] or {}
            inputs = wc.get("inputs") or {}
            if len(inputs) > 10:
                raise RuntimeError(
                    f"{name}: workflow_call defines {len(inputs)} inputs (GitHub limit is 10)"
                )
        parsed[name] = doc

    check_steps = parsed["ci-tests.yml"]["jobs"]["check-changes"]["steps"]
    filter_step = next(s for s in check_steps if s.get("id") == "filter")
    changed_step = next(s for s in check_steps if s.get("id") == "changed_files")
    payload_step = next(s for s in check_steps if s.get("id") == "payloads")

    raw_filters = yaml.safe_load(filter_step["with"]["filters"])
    raw_changed = yaml.safe_load(changed_step["with"]["filters"])
    if _flatten_patterns(raw_filters["all_changes_filter"]) != _flatten_patterns(
        raw_changed["all_changes_filter"]
    ):
        raise RuntimeError(
            "ci-tests.yml: all_changes_filter differs between filter and changed_files steps"
        )
    raw_filters.update(raw_changed)

    compiled = {
        key: [_glob_to_regex(pat) for pat in _flatten_patterns(val)]
        for key, val in raw_filters.items()
    }
    return parsed, compiled, payload_step


def _match(compiled: dict[str, list[re.Pattern[str]]], name: str, path: str) -> bool:
    return any(rx.match(path) for rx in compiled[name])


def _extract_payload_runner(
    payload_step: dict, compiled: dict[str, list[re.Pattern[str]]]
) -> tuple[dict[str, str], str]:
    env_to_filter: dict[str, str] = {}
    for env_key, expr in payload_step["env"].items():
        if env_key == "FORCE_ALL":
            continue
        m = re.match(r"^\$\{\{\s*steps\.filter\.outputs\.([a-z0-9_]+)\s*\}\}$", expr)
        if not m:
            raise RuntimeError(f"Invalid payload env expression for {env_key}: {expr}")
        filter_name = m.group(1)
        if filter_name not in compiled:
            raise RuntimeError(
                f"Payload env {env_key} references unknown filter '{filter_name}'"
            )
        env_to_filter[env_key] = filter_name

    script_body = textwrap.dedent(
        payload_step["run"].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    )
    return env_to_filter, script_body


def _run_payload_script(
    script_body: str,
    env_to_filter: dict[str, str],
    matched: dict[str, bool],
) -> dict[str, dict[str, str]]:
    env = {
        env_key: ("true" if matched[filter_name] else "false")
        for env_key, filter_name in env_to_filter.items()
    }
    env["FORCE_ALL"] = "false"
    with tempfile.NamedTemporaryFile("w+", delete=False) as tf:
        out_path = tf.name
    try:
        env["GITHUB_OUTPUT"] = out_path
        subprocess.run(
            [sys.executable, "-c", script_body],
            env={**os.environ, **env},
            check=True,
            stdout=subprocess.DEVNULL,
        )
        payloads: dict[str, dict[str, str]] = {}
        for line in Path(out_path).read_text(encoding="utf-8").splitlines():
            key, val = line.split("=", 1)
            if key.endswith("_filters"):
                payloads[key] = json.loads(val)
        return payloads
    finally:
        Path(out_path).unlink(missing_ok=True)


def _build_fast_payloads(
    env_to_filter: dict[str, str], matched: dict[str, bool]
) -> dict[str, dict[str, str]]:
    def fl(env_key: str) -> str:
        return "true" if matched[env_to_filter[env_key]] else "false"

    def by_prefix(prefix: str) -> dict[str, str]:
        return {
            key[len(prefix) :].lower(): fl(key)
            for key in env_to_filter
            if key.startswith(prefix) and not key.endswith("_FILTER")
        }

    return {
        "docker_filters": by_prefix("DOCKER_"),
        "unit_filters": {
            "all": fl("UNIT_ALL"),
            "cpu": (
                "true"
                if any(
                    matched[env_to_filter[k]]
                    for k in (
                        "UNIT_ALL",
                        "UNIT_ACCEL",
                        "UNIT_CPU_ONLY",
                        "UNIT_OPENVLA",
                        "UNIT_OPENVLAOFT",
                    )
                )
                else "false"
            ),
            "accel": fl("UNIT_ACCEL"),
            "openvla": fl("UNIT_OPENVLA"),
            "openvlaoft": fl("UNIT_OPENVLAOFT"),
            "ascend": fl("UNIT_ASCEND"),
            "package_build": fl("UNIT_PACKAGE_BUILD"),
        },
        "agent_filters": {
            "all": fl("AGENT_ALL"),
            "megatron": fl("AGENT_MEGATRON"),
            "fsdp": fl("AGENT_FSDP"),
            "vllm": fl("AGENT_VLLM"),
            "reasoning": fl("AGENT_REASONING"),
            "vlm": fl("AGENT_VLM"),
            "agent_common": fl("AGENT_COMMON"),
            "rstar2": fl("AGENT_RSTAR2"),
            "searchr1": fl("AGENT_SEARCHR1"),
            "wideseek": fl("AGENT_WIDESEEK"),
            "agentlightning": fl("AGENT_AGENTLIGHTNING"),
            "session_unit": fl("AGENT_SESSION_UNIT"),
            "mbridge_unit": fl("AGENT_MBRIDGE_UNIT"),
        },
        "sft_filters": by_prefix("SFT_"),
        "embodied_filters": by_prefix("EMBODIED_"),
        "scheduler_filters": by_prefix("SCHEDULER_"),
    }


def _extract_job_predicates(
    parsed: dict[str, dict], sample_payloads: dict[str, dict[str, str]]
) -> dict[str, dict[str, list[str] | None]]:
    predicates: dict[str, dict[str, list[str] | None]] = {}
    for wf_name, (_, payload_key) in SUITE_WORKFLOWS.items():
        valid_keys = set(sample_payloads[payload_key].keys())
        wf_preds: dict[str, list[str] | None] = {}
        for job_name, job_def in parsed[wf_name]["jobs"].items():
            cond = job_def.get("if")
            if cond is None:
                wf_preds[job_name] = None
                continue
            keys = re.findall(
                r"fromJSON\(inputs\.filters\)\.([a-z0-9_]+)\s*==\s*'true'", cond
            )
            if not keys:
                raise RuntimeError(
                    f"{wf_name}:{job_name}: unrecognized if condition: {cond}"
                )
            unknown = set(keys) - valid_keys
            if unknown:
                raise RuntimeError(
                    f"{wf_name}:{job_name}: references unknown filter keys {sorted(unknown)}"
                )
            wf_preds[job_name] = keys
        predicates[wf_name] = wf_preds
    return predicates


def _job_runs(keys: list[str] | None, payload: dict[str, str]) -> bool:
    return keys is None or any(payload.get(k) == "true" for k in keys)


def _extract_e2e_referenced_files(job_def: dict) -> set[str]:
    """Extract repo-relative tests/e2e_tests script/config paths referenced by a job."""
    refs: set[str] = set()
    for step in job_def.get("steps") or []:
        run_cmd = step.get("run") or ""
        for m in re.finditer(
            r"bash\s+(tests/e2e_tests/[\w/.-]+\.sh)(?:\s+([\w.-]+))?", run_cmd
        ):
            script_rel = m.group(1)
            if (REPO_ROOT / script_rel).is_file():
                refs.add(script_rel)
            arg = m.group(2)
            if arg and not arg.startswith(("-", "$")):
                cfg_name = arg if arg.endswith(".yaml") else f"{arg}.yaml"
                cfg_rel = str(Path(script_rel).parent / cfg_name)
                if (REPO_ROOT / cfg_rel).is_file():
                    refs.add(cfg_rel)
    return refs


def main() -> int:
    """Run CI filter coverage and routing consistency checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--changed-files-json",
        default=None,
        help="JSON array of changed files from all_changes_no_delete_filter_files.",
    )
    args = parser.parse_args()

    parsed, compiled, payload_step = _load_workflows()
    env_to_filter, script_body = _extract_payload_runner(payload_step, compiled)

    all_matched = dict.fromkeys(compiled, True)
    sample_payloads = _run_payload_script(script_body, env_to_filter, all_matched)
    fast_sample = _build_fast_payloads(env_to_filter, all_matched)
    if sample_payloads != fast_sample:
        raise RuntimeError(
            "Payload schema mismatch between ci-tests.yml and check_ci_filters.py"
        )

    predicates = _extract_job_predicates(parsed, sample_payloads)
    errors: list[str] = []

    # 1. Check changed files passed by filter-coverage-test (if provided).
    if args.changed_files_json is not None:
        changed_files = json.loads(args.changed_files_json)
        missing_changed = [
            path
            for path in changed_files
            if not _match(compiled, "checked_files_filter", path)
        ]
        if missing_changed:
            errors.append(
                "Changed files not covered by checked_files_filter:\n  "
                + "\n  ".join(missing_changed)
            )

    # 2. Check all tracked repository files for coverage and non-empty workflow calls.
    tracked_files = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files"], text=True
    ).splitlines()

    uncovered_tracked: list[str] = []
    empty_calls: list[str] = []
    for rel_path in tracked_files:
        matched = {k: _match(compiled, k, rel_path) for k in compiled}
        if matched["all_changes_filter"] and not matched["checked_files_filter"]:
            uncovered_tracked.append(rel_path)

        payloads = _build_fast_payloads(env_to_filter, matched)
        for wf_name, (suite_filter, payload_key) in SUITE_WORKFLOWS.items():
            if matched[suite_filter]:
                if not any(
                    _job_runs(keys, payloads[payload_key])
                    for keys in predicates[wf_name].values()
                ):
                    empty_calls.append(f"{rel_path} -> {wf_name}")

    if uncovered_tracked:
        errors.append(
            f"{len(uncovered_tracked)} tracked file(s) matched all_changes_filter but "
            f"not checked_files_filter:\n  " + "\n  ".join(uncovered_tracked[:30])
        )
    if empty_calls:
        errors.append(
            f"{len(empty_calls)} file(s) trigger a workflow with 0 matching jobs:\n  "
            + "\n  ".join(empty_calls[:30])
        )

    # 3. Verify every E2E job's referenced scripts & config YAMLs trigger that exact job.
    broken_self_triggers: list[str] = []
    for wf_name in E2E_SELF_TRIGGER_WORKFLOWS:
        suite_filter, payload_key = SUITE_WORKFLOWS[wf_name]
        for job_name, job_def in parsed[wf_name]["jobs"].items():
            keys = predicates[wf_name][job_name]
            for ref_file in sorted(_extract_e2e_referenced_files(job_def)):
                matched = {k: _match(compiled, k, ref_file) for k in compiled}
                payloads = _build_fast_payloads(env_to_filter, matched)
                if not matched[suite_filter] or not _job_runs(
                    keys, payloads[payload_key]
                ):
                    broken_self_triggers.append(
                        f"{wf_name}:{job_name} is NOT triggered by its own ref {ref_file}"
                    )

    if broken_self_triggers:
        errors.append(
            "E2E self-trigger mismatches:\n  " + "\n  ".join(broken_self_triggers)
        )

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"OK: verified {len(tracked_files)} tracked files, {len(SUITE_WORKFLOWS)} "
        "reusable workflows, and all E2E self-triggers."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
