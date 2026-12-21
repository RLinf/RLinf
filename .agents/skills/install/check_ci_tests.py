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

"""Check CI test workflows and e2e YAML configs against RLinf conventions.

Uses only the Python standard library and preserves 1-based line numbers so
``route.Selection.relevant()`` reports only findings introduced by a change
while ``--all-lines`` audits whole files.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import route

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from rlinf.cli.catalog import RUNNER_SPECS  # noqa: E402

# --------------------------------------------------------------------------- #
# Patterns shared by workflow and e2e config checks.
# --------------------------------------------------------------------------- #

WORKFLOW_TEST_RE = re.compile(r"^\.github/workflows/(?!ci-tests\.yml$).*-tests\.yml$")
VARS_OR_SECRETS_RE = re.compile(r"\b(?:vars|secrets)\.[A-Za-z0-9_]+")
ALWAYS_ONLY_RE = re.compile(r"^(?:\$\{\{\s*)?always\(\s*\)(?:\s*\}\})?$")
E2E_CALL_RE = re.compile(
    r"tests/e2e_tests/((?:[^\s/]+/)*[^\s/]+)/([^\s/]+\.sh)(?:\s+(\S+))?(.*)"
)
RLINF_E2E_CALL_RE = re.compile(
    r"\brlinf\s+(train|eval|collect)\b[^\n]*?\b(tests/e2e_tests/((?:[^\s/]+/)*[^\s/]+)/([^\s/]+\.ya?ml))(.*)"
)
ALLOWED_NON_CLI_E2E_SCRIPTS = frozenset(
    {
        "tests/e2e_tests/auto_placement/run.sh",
        "tests/e2e_tests/elastic_scaling/run.sh",
        "tests/e2e_tests/offline_rl/run_steam_compute_advantages.sh",
    }
)
ALLOWED_NON_CLI_E2E_CONFIGS = frozenset(
    {
        "tests/e2e_tests/auto_placement/qwen2.5-1.5b-grpo.yaml",
        "tests/e2e_tests/offline_rl/steam_compute_advantages_ensemble_libero.yaml",
    }
)
REMOVED_CLI_FLAG_RE = re.compile(r"\s--(?:family|subgroup)(?:=|\s|$)")
CLI_MODULE_BYPASS_RE = re.compile(r"\bpython3?\s+-m\s+rlinf\.cli\b")
INSTALL_SH_BYPASS_RE = re.compile(r"\brequirements/install\.sh\b")
RLINF_CLI_INSTALL_RE = re.compile(
    r"\b(?:pip3?|python3?\s+-m\s+pip|uv\s+tool)\s+install\b[^\n]*\brlinf-cli\b"
)
TOPLEVEL_VENV_ACTIVATE_RE = re.compile(r"^source\s+\S*\.venv[^\s/]*/bin/activate\b")
PATH_OVERRIDE_RE = re.compile(
    r"(?:^|\s)[\"']?[\w.]*(?:checkpoint|ckpt|tokenizer|model_path|pretrained|"
    r"data_path|dataset_path|weights?_path|lora_path)[\w.]*=",
    re.IGNORECASE,
)
PATH_GUARD_RE = re.compile(r"(?:^|[;&|]\s*)(?:test|\[\[?)\s+-[def]\s")
STRICT_UNSET_RE = re.compile(r"(?:^|[;&|]\s*)set\s+-[a-zA-Z]*u[a-zA-Z]*\b")
UV_CACHE_PRUNE_RE = re.compile(r"\buv\s+cache\s+prune\b")
PYTEST_RE = re.compile(r"(?:^|[;&|]\s*)pytest\b")

PLACEHOLDER_VALUE_RE = re.compile(
    r"/path/to(?:/|$)|/your/|/path_to_|\b(?:TODO|FIXME|TBD)\b"
)
NON_CI_ABS_PREFIX_RE = re.compile(r"^/(?:home|root|Users|mnt|data)/")
CI_SAFE_ABS_PREFIXES = ("/workspace/", "/tmp/", "/opt/", "/dev/", "/usr/")
CI_SAFE_LOG_PREFIXES = ("../results", "/workspace/results", "/tmp/")
PATH_KEY_RE = re.compile(
    r"(?:model_path|ckpt|checkpoint|pretrained|tokenizer|processor|lora|"
    r"weights?|_path$|_dir$)",
    re.IGNORECASE,
)
OUTPUT_KEY_RE = re.compile(r"(?:log_path|output|save|video|results?)", re.IGNORECASE)
EXTERNAL_LOGGER_RE = re.compile(r"\b(?:wandb|swanlab)\b", re.IGNORECASE)
YAML_KV_RE = re.compile(r"^([A-Za-z0-9_.,/\-]+)\s*:(?:\s*(.*))?$")

SELF_HOSTED_EXEMPT_PREFIXES = ("ubuntu-", "macos-", "windows-")


# --------------------------------------------------------------------------- #
# Line-aware YAML helpers (zero external dependencies).
# --------------------------------------------------------------------------- #


def _strip_inline_comment(text: str) -> str:
    """Strip an unquoted trailing ``# ...`` YAML comment."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or text[idx - 1].isspace():
                return text[:idx].rstrip()
    return text.rstrip()


def _unquote(value: str) -> str:
    """Remove matching outer single or double quotes from a YAML scalar."""
    val = value.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


def _is_block_scalar(value: str) -> bool:
    """Return True if a YAML value starts a block scalar (``|``, ``>``, etc.)."""
    stripped = _strip_inline_comment(value).strip()
    return bool(re.fullmatch(r"[|>][+-]?\d*", stripped))


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


@dataclass(frozen=True)
class YamlEntry:
    """One key-value entry in a YAML config with its nested dot path."""

    line: int
    path: str
    key: str
    raw_value: str

    @property
    def value(self) -> str:
        return _unquote(_strip_inline_comment(self.raw_value))


def parse_yaml_entries(
    lines: list[str],
) -> tuple[list[YamlEntry], dict[str, list[tuple[int, str]]]]:
    """Parse key-value entries and block list items from a YAML config file.

    Returns ``(entries, list_items)`` where ``list_items`` maps a dot-joined
    mapping key path (e.g. ``runner.logger.logger_backends``) to its block
    list ``(line_number, item_value)`` pairs.
    """
    entries: list[YamlEntry] = []
    list_items: dict[str, list[tuple[int, str]]] = {}
    stack: list[tuple[int, str]] = []
    block_indent: int | None = None

    for lineno, raw in enumerate(lines, 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        ind = _indent(raw)

        if block_indent is not None:
            if ind > block_indent:
                continue
            block_indent = None

        if stripped.startswith("- "):
            # Pop keys deeper than this list item, keeping its owning key.
            while stack and stack[-1][0] > ind:
                stack.pop()
            if stack:
                owner = ".".join(k for _, k in stack)
                item_val = _unquote(_strip_inline_comment(stripped[2:]))
                list_items.setdefault(owner, []).append((lineno, item_val))
            continue

        match = YAML_KV_RE.match(stripped)
        if not match:
            continue
        key, rest = match.group(1), (match.group(2) or "").strip()

        while stack and stack[-1][0] >= ind:
            stack.pop()
        stack.append((ind, key))
        path = ".".join(k for _, k in stack)

        if _is_block_scalar(rest):
            block_indent = ind
            entries.append(YamlEntry(lineno, path, key, ""))
            continue

        entries.append(YamlEntry(lineno, path, key, rest))

    return entries, list_items


# --------------------------------------------------------------------------- #
# Workflow parser.
# --------------------------------------------------------------------------- #

_INSTALL_MARKERS: tuple[str, ...] = (
    "requirements/install.sh",
    "rlinf.cli install",
    "rlinf install",
)


@dataclass
class WorkflowStep:
    """One step inside a GitHub Actions workflow job."""

    name: str = ""
    line: int = 0
    end_line: int = 0
    uses: tuple[int, str] | None = None
    if_expr: tuple[int, str] | None = None
    timeout_minutes: tuple[int, str] | None = None
    continue_on_error: tuple[int, str] | None = None
    env_lines: list[tuple[int, str]] = field(default_factory=list)
    run_lines: list[tuple[int, str]] = field(default_factory=list)

    @property
    def run_text(self) -> str:
        return "\n".join(text for _, text in self.run_lines)

    @property
    def is_cleanup(self) -> bool:
        if "clean" in self.name.lower():
            return True
        text = self.run_text
        return bool(
            re.search(r"\brm\s+-rf\b|ascend_ci_workspace\.sh[\"']?\s+cleanup", text)
            and "tests/e2e_tests/" not in text
            and not any(marker in text for marker in _INSTALL_MARKERS)
        )

    def joined_run_lines(self) -> list[tuple[int, str]]:
        """Join backslash-continued shell commands, keeping each command's start line."""
        joined: list[tuple[int, str]] = []
        buf_line: int | None = None
        buf_parts: list[str] = []
        for lineno, text in self.run_lines:
            code = text.rstrip()
            if buf_line is None:
                buf_line = lineno
            if code.endswith("\\"):
                buf_parts.append(code[:-1].strip())
            else:
                buf_parts.append(code.strip())
                joined.append((buf_line, " ".join(p for p in buf_parts if p)))
                buf_line = None
                buf_parts = []
        if buf_line is not None and buf_parts:
            joined.append((buf_line, " ".join(p for p in buf_parts if p)))
        return joined


@dataclass
class WorkflowJob:
    """One job inside a GitHub Actions workflow."""

    name: str
    line: int
    end_line: int = 0
    runs_on: str | None = None
    if_expr: tuple[int, str] | None = None
    timeout_minutes: tuple[int, str] | None = None
    continue_on_error: tuple[int, str] | None = None
    steps: list[WorkflowStep] = field(default_factory=list)


def parse_workflow(lines: list[str]) -> list[WorkflowJob]:
    """Parse jobs and steps from a GitHub Actions workflow YAML file."""
    jobs: list[WorkflowJob] = []
    in_jobs = False
    jobs_indent = -1
    job_indent: int | None = None
    steps_indent: int | None = None
    step_item_indent: int | None = None

    cur_job: WorkflowJob | None = None
    cur_step: WorkflowStep | None = None
    in_run_block: int | None = None
    in_env_block: int | None = None

    def _record_step_kv(
        step: WorkflowStep, lineno: int, key: str, rest: str, ind: int
    ) -> None:
        nonlocal in_run_block, in_env_block
        val = _unquote(_strip_inline_comment(rest))
        if key == "name":
            step.name = val
        elif key == "uses":
            step.uses = (lineno, val)
        elif key == "if":
            step.if_expr = (lineno, val)
        elif key == "timeout-minutes":
            step.timeout_minutes = (lineno, val)
        elif key == "continue-on-error":
            step.continue_on_error = (lineno, val)
        elif key == "env":
            in_env_block = ind
        elif key == "run":
            if _is_block_scalar(rest):
                in_run_block = ind
            elif rest:
                step.run_lines.append((lineno, val))

    for lineno, raw in enumerate(lines, 1):
        stripped = raw.strip()
        ind = _indent(raw)

        # Stay inside a multiline `run: |` block until a non-blank line dedents.
        if in_run_block is not None:
            if not stripped:
                continue
            if ind > in_run_block:
                assert cur_step is not None
                cur_step.run_lines.append((lineno, raw.rstrip()))
                cur_step.end_line = lineno
                if cur_job is not None:
                    cur_job.end_line = lineno
                continue
            in_run_block = None

        if not stripped or stripped.startswith("#"):
            continue

        if in_env_block is not None:
            if ind > in_env_block:
                assert cur_step is not None
                cur_step.env_lines.append((lineno, stripped))
                cur_step.end_line = lineno
                if cur_job is not None:
                    cur_job.end_line = lineno
                continue
            in_env_block = None

        if not in_jobs:
            if re.match(r"^jobs\s*:", raw):
                in_jobs = True
                jobs_indent = ind
            continue

        # Left the top-level `jobs:` mapping.
        if ind <= jobs_indent:
            break

        # Detect a new job header directly under `jobs:`.
        if job_indent is None:
            job_indent = ind
        if ind == job_indent and not stripped.startswith("-"):
            m = YAML_KV_RE.match(stripped)
            if m:
                cur_job = WorkflowJob(name=m.group(1), line=lineno, end_line=lineno)
                jobs.append(cur_job)
                cur_step = None
                steps_indent = None
                step_item_indent = None
                continue

        if cur_job is None:
            continue
        cur_job.end_line = lineno

        # Inside a job: check job-level keys vs `steps:`.
        if (
            steps_indent is not None
            and ind <= steps_indent
            and not (
                step_item_indent is not None
                and ind == step_item_indent
                and stripped.startswith("- ")
            )
        ):
            steps_indent = None
            step_item_indent = None
            cur_step = None

        if steps_indent is None:
            m = YAML_KV_RE.match(stripped)
            if m:
                key, rest = m.group(1), (m.group(2) or "").strip()
                val = _unquote(_strip_inline_comment(rest))
                if key == "runs-on":
                    cur_job.runs_on = val
                elif key == "if":
                    cur_job.if_expr = (lineno, val)
                elif key == "timeout-minutes":
                    cur_job.timeout_minutes = (lineno, val)
                elif key == "continue-on-error":
                    cur_job.continue_on_error = (lineno, val)
                elif key == "steps":
                    steps_indent = ind
            continue

        # Inside `steps:`.
        if stripped.startswith("- "):
            if step_item_indent is None:
                step_item_indent = ind
            if ind == step_item_indent:
                cur_step = WorkflowStep(line=lineno, end_line=lineno)
                cur_job.steps.append(cur_step)
                after_dash = stripped[2:].strip()
                m = YAML_KV_RE.match(after_dash)
                if m:
                    _record_step_kv(
                        cur_step,
                        lineno,
                        m.group(1),
                        (m.group(2) or "").strip(),
                        ind + 2,
                    )
                continue

        if (
            cur_step is not None
            and step_item_indent is not None
            and ind > step_item_indent
        ):
            cur_step.end_line = lineno
            if ind == step_item_indent + 2:
                m = YAML_KV_RE.match(stripped)
                if m:
                    _record_step_kv(
                        cur_step, lineno, m.group(1), (m.group(2) or "").strip(), ind
                    )

    return jobs


# --------------------------------------------------------------------------- #
# E2E config checks.
# --------------------------------------------------------------------------- #


def _config_output_dirs(lines: list[str]) -> list[tuple[int, str, str]]:
    """Return ``(line, key_path, resolved_value)`` for log/output paths in an e2e YAML."""
    entries, _ = parse_yaml_entries(lines)
    by_path = {e.path: e.value for e in entries}
    output_dir = by_path.get("runner.output_dir", "")
    log_path = by_path.get("runner.logger.log_path", "")
    results: list[tuple[int, str, str]] = []
    for entry in entries:
        if (
            entry.path != "runner.logger.log_path"
            and entry.key != "log_dir"
            and not entry.key.endswith("_log_dir")
        ):
            continue
        val = entry.value
        if not val or val.lower() in ("null", "~", "none"):
            continue
        resolved = val
        if output_dir and "${runner.output_dir}" in resolved:
            resolved = resolved.replace("${runner.output_dir}", output_dir)
        if log_path and "${runner.logger.log_path}" in resolved:
            resolved = resolved.replace("${runner.logger.log_path}", log_path)
        results.append((entry.line, entry.path, resolved))
    return results


def _is_ci_safe_log_path(value: str) -> bool:
    """Return True if a resolved log path writes under a CI-cleaned directory."""
    if value.startswith("${"):
        return True
    return value.startswith(CI_SAFE_LOG_PREFIXES)


def _parse_int(value: str) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None


def check_e2e_config(path: str, lines: list[str]) -> list[route.Finding]:
    """Check one ``tests/e2e_tests/**/*.yaml`` config against CI conventions."""
    findings: list[route.Finding] = []
    entries, list_items = parse_yaml_entries(lines)
    by_path: dict[str, YamlEntry] = {e.path: e for e in entries}

    # 0. Explicit runner.type on CLI-launched e2e YAMLs.
    if path not in ALLOWED_NON_CLI_E2E_CONFIGS:
        runner_type_entry = by_path.get("runner.type")
        if runner_type_entry is None or not runner_type_entry.value:
            runner_entry = by_path.get("runner")
            findings.append(
                route.Finding(
                    "major",
                    path,
                    runner_entry.line if runner_entry is not None else 1,
                    "install/e2e-runner-type",
                    "e2e YAML is missing 'runner.type'; declare an explicit runner "
                    f"(e.g. 'embodied', 'embodied/async', 'reasoning', 'sft/vla'; "
                    f"supported: {', '.join(RUNNER_SPECS)})",
                )
            )
        elif runner_type_entry.value not in RUNNER_SPECS:
            findings.append(
                route.Finding(
                    "major",
                    path,
                    runner_type_entry.line,
                    "install/e2e-runner-type",
                    f"unknown runner.type '{runner_type_entry.value}'; "
                    f"supported runners: {', '.join(RUNNER_SPECS)}",
                )
            )

    # 1. Path placeholders and non-CI machine-specific absolute paths.
    for entry in entries:
        val = entry.value
        if not val:
            continue
        if PLACEHOLDER_VALUE_RE.search(val):
            findings.append(
                route.Finding(
                    "major",
                    path,
                    entry.line,
                    "install/e2e-path",
                    f"placeholder value in CI e2e config ({entry.path}: {val}); "
                    "use the staged /workspace/dataset/... path directly",
                )
            )
            continue
        if NON_CI_ABS_PREFIX_RE.match(val) or (
            val.startswith("/")
            and not val.startswith(CI_SAFE_ABS_PREFIXES)
            and PATH_KEY_RE.search(entry.key)
            and not OUTPUT_KEY_RE.search(entry.key)
        ):
            findings.append(
                route.Finding(
                    "major",
                    path,
                    entry.line,
                    "install/e2e-path",
                    f"non-CI absolute path ({entry.path}: {val}); CI e2e configs "
                    "must reference staged assets under /workspace/...",
                )
            )

    # 2. Output / log paths and logger_backends.
    for lineno, key_path, resolved in _config_output_dirs(lines):
        if not _is_ci_safe_log_path(resolved):
            findings.append(
                route.Finding(
                    "major",
                    path,
                    lineno,
                    "install/e2e-log-path",
                    f"{key_path} writes to '{resolved}' outside CI-cleaned dirs "
                    "(../results or /workspace/results); set log_path under "
                    "../results/<name> (and derive sub-dirs from ${runner.logger.log_path})",
                )
            )

    lb_entry = by_path.get("runner.logger.logger_backends")
    if lb_entry is not None:
        lb_val = lb_entry.value
        if EXTERNAL_LOGGER_RE.search(lb_val):
            findings.append(
                route.Finding(
                    "major",
                    path,
                    lb_entry.line,
                    "install/e2e-log-path",
                    f"external logger backend in CI config ({lb_val}); "
                    "use logger_backends: null in CI e2e configs",
                )
            )
        elif lb_val == "[]":
            findings.append(
                route.Finding(
                    "minor",
                    path,
                    lb_entry.line,
                    "install/e2e-log-path",
                    "use 'logger_backends: null' rather than '[]' to match sibling CI configs",
                )
            )
    for lineno, item in list_items.get("runner.logger.logger_backends", []):
        if EXTERNAL_LOGGER_RE.search(item):
            findings.append(
                route.Finding(
                    "major",
                    path,
                    lineno,
                    "install/e2e-log-path",
                    f"external logger backend '{item}' in CI config; "
                    "use logger_backends: null in CI e2e configs",
                )
            )

    # 3. Explicit GPU placement on embodied / evaluation CI configs.
    is_embodied_or_eval = path.startswith(
        ("tests/e2e_tests/evaluations/", "tests/e2e_tests/embodied/")
    )
    if is_embodied_or_eval:
        for entry in entries:
            if (
                entry.path.startswith("cluster.component_placement.")
                and entry.value == "all"
            ):
                findings.append(
                    route.Finding(
                        "major",
                        path,
                        entry.line,
                        "install/e2e-placement",
                        f"unpinned GPU placement ({entry.key}: all); pin explicit "
                        "GPU rank(s) such as '0' or '0-1' in embodied/evaluation CI configs",
                    )
                )

    # 4. Bounded CI evaluation workload.
    if path.startswith("tests/e2e_tests/evaluations/"):
        steps_entry = by_path.get("env.eval.max_steps_per_rollout_epoch")
        envs_entry = by_path.get("env.eval.total_num_envs")
        epochs_entry = by_path.get("env.eval.rollout_epoch")
        chunks_entry = by_path.get("rollout.model.num_action_chunks")

        steps = _parse_int(steps_entry.value) if steps_entry else None
        n_envs = _parse_int(envs_entry.value) if envs_entry else None
        epochs = _parse_int(epochs_entry.value) if epochs_entry else None
        chunks = _parse_int(chunks_entry.value) if chunks_entry else None

        if epochs is not None and epochs > 2 and epochs_entry is not None:
            findings.append(
                route.Finding(
                    "minor",
                    path,
                    epochs_entry.line,
                    "install/e2e-workload",
                    f"heavy CI eval workload (rollout_epoch={epochs}); "
                    "sibling evaluation CI configs use rollout_epoch: 1",
                )
            )
        if steps is not None and steps_entry is not None:
            if chunks is not None and chunks > 0 and steps > 2 * chunks:
                n_chunks = steps // chunks
                findings.append(
                    route.Finding(
                        "minor",
                        path,
                        steps_entry.line,
                        "install/e2e-workload",
                        f"heavy CI eval workload (max_steps_per_rollout_epoch={steps}, "
                        f"{n_chunks} action chunks of {chunks}); sibling CI eval configs "
                        "run 1-2 action chunks",
                    )
                )
            elif chunks is None and steps > 64:
                findings.append(
                    route.Finding(
                        "minor",
                        path,
                        steps_entry.line,
                        "install/e2e-workload",
                        f"heavy CI eval workload (max_steps_per_rollout_epoch={steps}); "
                        "sibling CI eval configs run <= 64 steps",
                    )
                )
        if (
            n_envs is not None
            and n_envs > 4
            and steps is not None
            and steps > 32
            and envs_entry is not None
        ):
            findings.append(
                route.Finding(
                    "minor",
                    path,
                    envs_entry.line,
                    "install/e2e-workload",
                    f"heavy CI eval workload (total_num_envs={n_envs} with {steps} steps); "
                    "sibling CI eval configs typically use total_num_envs: 1-2",
                )
            )

    return findings


# --------------------------------------------------------------------------- #
# Workflow checks.
# --------------------------------------------------------------------------- #


def _find_e2e_config(repo_root: Path, subdir: str, cfg_arg: str) -> Path | None:
    """Locate ``<cfg_arg>.yaml`` under ``tests/e2e_tests/<subdir>/``."""
    stem = cfg_arg.removesuffix(".yaml")
    base = repo_root / "tests" / "e2e_tests" / subdir
    direct = base / f"{stem}.yaml"
    if direct.is_file():
        return direct
    for candidate in base.rglob(f"{stem}.yaml"):
        if candidate.is_file():
            return candidate
    return None


def _is_self_hosted(runs_on: str | None) -> bool:
    if not runs_on:
        return False
    lower = runs_on.lower()
    return not lower.startswith(SELF_HOSTED_EXEMPT_PREFIXES)


def check_workflow(path: str, lines: list[str], repo_root: Path) -> list[route.Finding]:
    """Check one ``.github/workflows/*-tests.yml`` file against CI conventions."""
    findings: list[route.Finding] = []
    jobs = parse_workflow(lines)
    self_hosted_venv_jobs = 0
    matched_install_jobs = 0

    for job in jobs:
        # Job-level gating or error suppression.
        if job.if_expr is not None:
            lineno, expr = job.if_expr
            findings.append(
                route.Finding(
                    "major",
                    path,
                    lineno,
                    "install/ci-step-gate",
                    f"job '{job.name}' uses conditional 'if: {expr}'; "
                    "CI test jobs must run unconditionally when triggered by ci-tests.yml",
                )
            )
        if (
            job.continue_on_error is not None
            and job.continue_on_error[1].lower() == "true"
        ):
            findings.append(
                route.Finding(
                    "major",
                    path,
                    job.continue_on_error[0],
                    "install/ci-step-gate",
                    f"job '{job.name}' sets continue-on-error: true, which hides CI failures",
                )
            )

        has_install = any(
            any(marker in step.run_text for marker in _INSTALL_MARKERS)
            or "uv venv" in step.run_text
            for step in job.steps
        )
        has_rlinf_install = any("rlinf install" in step.run_text for step in job.steps)
        has_cli_pkg_install = any(
            RLINF_CLI_INSTALL_RE.search(step.run_text) for step in job.steps
        )
        if has_rlinf_install and not has_cli_pkg_install:
            first_install_line = next(
                (
                    ln
                    for step in job.steps
                    for ln, raw in step.run_lines
                    if "rlinf install" in raw and not raw.strip().startswith("#")
                ),
                job.line,
            )
            findings.append(
                route.Finding(
                    "major",
                    path,
                    first_install_line,
                    "install/ci-cli-bypass",
                    f"job '{job.name}' runs 'rlinf install' without installing "
                    "'rlinf-cli' first (add 'pip install -U --pre rlinf-cli')",
                )
            )
        if _is_self_hosted(job.runs_on):
            if any(".venv" in step.run_text for step in job.steps):
                self_hosted_venv_jobs += 1
            if has_install:
                matched_install_jobs += 1
        always_cleanups = [
            step
            for step in job.steps
            if step.if_expr is not None
            and ALWAYS_ONLY_RE.match(step.if_expr[1])
            and step.is_cleanup
        ]
        cleanup_text = "\n".join(step.run_text for step in always_cleanups)

        # Self-hosted jobs that create a venv must clean up unconditionally.
        if _is_self_hosted(job.runs_on) and has_install:
            if not always_cleanups:
                findings.append(
                    route.Finding(
                        "major",
                        path,
                        job.line,
                        "install/ci-cleanup",
                        f"self-hosted job '{job.name}' installs a venv but has no "
                        "'if: always()' Clean up step",
                    )
                )
            elif (
                ".venv" not in cleanup_text
                and "ascend_ci_workspace.sh" not in cleanup_text
            ):
                target_line = (
                    always_cleanups[0].run_lines[0][0]
                    if always_cleanups[0].run_lines
                    else always_cleanups[0].line
                )
                findings.append(
                    route.Finding(
                        "major",
                        path,
                        target_line,
                        "install/ci-cleanup",
                        f"Clean up step in '{job.name}' does not remove .venv",
                    )
                )

        for step in job.steps:
            # 1. Non-checkout actions (e.g. actions/upload-artifact).
            if step.uses is not None:
                lineno, action = step.uses
                if not action.startswith("actions/checkout@"):
                    findings.append(
                        route.Finding(
                            "major",
                            path,
                            lineno,
                            "install/ci-workflow-action",
                            f"non-standard action '{action}' in test job '{job.name}'; "
                            "RLinf test jobs only use actions/checkout",
                        )
                    )

            # 2. Conditional step gates, vars.*/secrets.*, and continue-on-error.
            if step.if_expr is not None:
                lineno, expr = step.if_expr
                if not (step.is_cleanup and ALWAYS_ONLY_RE.match(expr)):
                    findings.append(
                        route.Finding(
                            "major",
                            path,
                            lineno,
                            "install/ci-step-gate",
                            f"step '{step.name or '(unnamed)'}' uses 'if: {expr}'; "
                            "do not gate CI test steps (only 'if: always()' on Clean up is standard)",
                        )
                    )
            if (
                step.continue_on_error is not None
                and step.continue_on_error[1].lower() == "true"
            ):
                findings.append(
                    route.Finding(
                        "major",
                        path,
                        step.continue_on_error[0],
                        "install/ci-step-gate",
                        f"step '{step.name or '(unnamed)'}' sets continue-on-error: true, "
                        "which hides CI failures",
                    )
                )
            for lineno, env_line in step.env_lines:
                if VARS_OR_SECRETS_RE.search(env_line):
                    findings.append(
                        route.Finding(
                            "major",
                            path,
                            lineno,
                            "install/ci-step-gate",
                            "test step depends on GitHub vars/secrets; stage CI assets "
                            "under /workspace/dataset/ and put paths in the e2e YAML",
                        )
                    )

            # 3. Run-body checks: uv cache prune, vars/secrets, CLI bypasses, timeouts, runner calls.
            has_e2e_call = False
            has_pytest = False
            has_rlinf_launch = False
            for lineno, raw_line in step.run_lines:
                stripped = raw_line.strip()
                if stripped.startswith("#"):
                    continue
                if INSTALL_SH_BYPASS_RE.search(stripped):
                    findings.append(
                        route.Finding(
                            "major",
                            path,
                            lineno,
                            "install/ci-cli-bypass",
                            "CI test step calls 'requirements/install.sh' directly; "
                            "install 'rlinf-cli' ('pip install -U --pre rlinf-cli') and run 'rlinf install ...'",
                        )
                    )
                if CLI_MODULE_BYPASS_RE.search(stripped):
                    findings.append(
                        route.Finding(
                            "major",
                            path,
                            lineno,
                            "install/ci-cli-bypass",
                            "CI test step invokes 'python -m rlinf.cli' directly; "
                            "install 'rlinf-cli' ('pip install -U --pre rlinf-cli') and run 'rlinf ...'",
                        )
                    )
                if UV_CACHE_PRUNE_RE.search(stripped):
                    findings.append(
                        route.Finding(
                            "major",
                            path,
                            lineno,
                            "install/ci-cleanup",
                            "never run 'uv cache prune' against the shared runner cache",
                        )
                    )
                if VARS_OR_SECRETS_RE.search(stripped):
                    findings.append(
                        route.Finding(
                            "major",
                            path,
                            lineno,
                            "install/ci-step-gate",
                            "test step references GitHub vars/secrets; stage CI assets "
                            "under /workspace/dataset/ instead",
                        )
                    )
                if "tests/e2e_tests/" in stripped:
                    has_e2e_call = True
                if re.search(r"\brlinf\s+(?:train|eval|collect)\b", stripped):
                    has_rlinf_launch = True
                    has_e2e_call = True
                if PYTEST_RE.search(stripped):
                    has_pytest = True

            if has_rlinf_launch:
                for lineno, raw_line in step.run_lines:
                    stripped = raw_line.strip()
                    if stripped.startswith("#"):
                        continue
                    if TOPLEVEL_VENV_ACTIVATE_RE.match(stripped):
                        findings.append(
                            route.Finding(
                                "major",
                                path,
                                lineno,
                                "install/ci-cli-bypass",
                                "manual 'source .venv*/bin/activate' in an 'rlinf' launch step "
                                "bypasses rlinf-cli venv resolution; drop activation and pass "
                                "'--venv <dir>' when targeting a non-default venv",
                            )
                        )

            if (has_e2e_call or has_pytest) and (
                step.timeout_minutes is None and job.timeout_minutes is None
            ):
                findings.append(
                    route.Finding(
                        "major",
                        path,
                        step.line,
                        "install/ci-timeout",
                        f"test step '{step.name or '(unnamed)'}' has no timeout-minutes",
                    )
                )

            if not has_e2e_call:
                continue

            for lineno, raw_line in step.run_lines:
                stripped = raw_line.strip()
                if stripped.startswith("#"):
                    continue
                if PATH_GUARD_RE.search(stripped):
                    findings.append(
                        route.Finding(
                            "major",
                            path,
                            lineno,
                            "install/ci-runner-call",
                            "manual path existence check in e2e test step; put staged "
                            "/workspace/dataset/... paths in the e2e YAML and run 'rlinf' directly",
                        )
                    )
                if STRICT_UNSET_RE.search(stripped):
                    findings.append(
                        route.Finding(
                            "minor",
                            path,
                            lineno,
                            "install/ci-shell-pattern",
                            "avoid 'set -u' / 'set -euo pipefail' in e2e test steps; "
                            "GitHub Actions already uses 'bash -e' and '-u' diverges from sibling steps",
                        )
                    )

            for lineno, cmd in step.joined_run_lines():
                if cmd.startswith("#"):
                    continue

                cli_match = RLINF_E2E_CALL_RE.search(cmd)
                if cli_match:
                    if REMOVED_CLI_FLAG_RE.search(cmd):
                        findings.append(
                            route.Finding(
                                "major",
                                path,
                                lineno,
                                "install/ci-runner-call",
                                "removed CLI flag '--family' / '--subgroup' in e2e step; "
                                "declare 'runner.type' in the e2e YAML (or use '--runner' to override)",
                            )
                        )
                    rel_cfg_arg = cli_match.group(2)
                    extra = (cli_match.group(5) or "").strip()
                    if extra and PATH_OVERRIDE_RE.search(extra):
                        findings.append(
                            route.Finding(
                                "major",
                                path,
                                lineno,
                                "install/ci-runner-call",
                                "model/checkpoint/tokenizer path passed as CLI override; "
                                "put the staged /workspace/dataset/... path in the e2e YAML instead",
                            )
                        )
                    cfg_file = repo_root / rel_cfg_arg
                    if not cfg_file.is_file():
                        findings.append(
                            route.Finding(
                                "major",
                                path,
                                lineno,
                                "install/ci-runner-call",
                                f"e2e config '{rel_cfg_arg}' does not exist",
                            )
                        )
                        continue
                    cfg_lines = cfg_file.read_text(encoding="utf-8").splitlines()
                    for _, key_path, resolved in _config_output_dirs(cfg_lines):
                        if _is_ci_safe_log_path(resolved):
                            continue
                        top_dir = resolved.lstrip("./").split("/", 1)[0]
                        if top_dir and top_dir not in cleanup_text:
                            rel_cfg = cfg_file.relative_to(repo_root).as_posix()
                            findings.append(
                                route.Finding(
                                    "major",
                                    path,
                                    lineno,
                                    "install/ci-cleanup",
                                    f"{rel_cfg} writes {key_path}='{resolved}' which is not "
                                    f"removed by '{job.name}' Clean up step; write under ../results instead",
                                )
                            )
                    continue

                match = E2E_CALL_RE.search(cmd)
                if not match:
                    continue
                subdir, script, cfg_arg, extra = (
                    match.group(1),
                    match.group(2),
                    match.group(3),
                    (match.group(4) or "").strip(),
                )
                rel_script = f"tests/e2e_tests/{subdir}/{script}"
                if rel_script not in ALLOWED_NON_CLI_E2E_SCRIPTS:
                    findings.append(
                        route.Finding(
                            "major",
                            path,
                            lineno,
                            "install/ci-cli-bypass",
                            f"e2e step invokes wrapper script '{rel_script}' instead of "
                            "'rlinf train/eval/collect <config.yaml>'; call 'rlinf' directly",
                        )
                    )
                script_path = repo_root / rel_script
                if not script_path.is_file():
                    findings.append(
                        route.Finding(
                            "major",
                            path,
                            lineno,
                            "install/ci-runner-call",
                            f"e2e runner script '{rel_script}' does not exist",
                        )
                    )

                if extra and PATH_OVERRIDE_RE.search(extra):
                    findings.append(
                        route.Finding(
                            "major",
                            path,
                            lineno,
                            "install/ci-runner-call",
                            "model/checkpoint/tokenizer path passed as CLI override; "
                            "put the staged /workspace/dataset/... path in the e2e YAML instead",
                        )
                    )

                if not cfg_arg or cfg_arg.startswith(("$", "-")):
                    continue
                cfg_file = _find_e2e_config(repo_root, subdir, cfg_arg)
                if cfg_file is None:
                    findings.append(
                        route.Finding(
                            "major",
                            path,
                            lineno,
                            "install/ci-runner-call",
                            f"e2e config '{cfg_arg}' not found under tests/e2e_tests/{subdir}/",
                        )
                    )
                    continue

                # Cross-check: does the job's cleanup cover non-standard log dirs in this config?
                cfg_lines = cfg_file.read_text(encoding="utf-8").splitlines()
                for _, key_path, resolved in _config_output_dirs(cfg_lines):
                    if _is_ci_safe_log_path(resolved):
                        continue
                    top_dir = resolved.lstrip("./").split("/", 1)[0]
                    if top_dir and top_dir not in cleanup_text:
                        rel_cfg = cfg_file.relative_to(repo_root).as_posix()
                        findings.append(
                            route.Finding(
                                "major",
                                path,
                                lineno,
                                "install/ci-cleanup",
                                f"{rel_cfg} writes {key_path}='{resolved}' which is not "
                                f"removed by '{job.name}' Clean up step; write under ../results instead",
                            )
                        )

    if self_hosted_venv_jobs > 0 and matched_install_jobs == 0:
        findings.append(
            route.Finding(
                "major",
                path,
                1,
                "install/ci-checker-coverage",
                f"workflow has {self_hosted_venv_jobs} self-hosted job(s) referencing .venv "
                "but none matched _INSTALL_MARKERS; update check_ci_tests.py so "
                "install/ci-cleanup is not silently bypassed",
            )
        )

    return findings


def is_test_workflow(path: str) -> bool:
    """Return True if ``path`` is a CI test workflow checked by this harness."""
    return bool(WORKFLOW_TEST_RE.match(path))


def check_e2e_wiring(change: route.Change, repo_root: Path) -> list[route.Finding]:
    """Check that an e2e config YAML is referenced on a non-comment workflow line."""
    cfg_path = Path(change.path)
    name = cfg_path.stem
    pattern = re.compile(rf"\b{re.escape(name)}\b")
    workflow_code = "\n".join(
        line.split("#", 1)[0]
        for wf in (repo_root / ".github" / "workflows").glob("*-tests.yml")
        if wf.name != "ci-tests.yml"
        for line in wf.read_text(encoding="utf-8").splitlines()
    )
    if pattern.search(workflow_code):
        return []
    # Also accept configs hardcoded in a sibling runner script invoked by a test workflow.
    parent = repo_root / cfg_path.parent
    for script in parent.glob("*.sh"):
        rel_script = script.relative_to(repo_root).as_posix()
        if rel_script not in workflow_code:
            continue
        script_code = "\n".join(
            line.split("#", 1)[0]
            for line in script.read_text(encoding="utf-8").splitlines()
        )
        if pattern.search(script_code):
            return []
    return [
        route.Finding(
            "major",
            change.path,
            None,
            "install/e2e-wiring",
            "no test workflow under .github/workflows runs this config; "
            "add it to the job that tests it",
        )
    ]
