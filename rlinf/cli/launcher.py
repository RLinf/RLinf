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

"""Command assembly, environment preparation, and execution for ``rlinf``."""

from __future__ import annotations

import importlib.util
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence, TextIO

from .catalog import (
    RecipeMode,
    RecipeSpec,
    extract_component_placement,
    extract_required_env_vars,
)
from .shell import ACTIVATE_FILE_ENV

_KEY_ENV_KEYS: tuple[str, ...] = (
    "REPO_PATH",
    "EMBODIED_PATH",
    "EVALUATIONS_PATH",
    "DIFFUSION_PATH",
    "REWARD_PATH",
    "VLM_PATH",
    "PYTHONPATH",
    "MUJOCO_GL",
    "PYOPENGL_PLATFORM",
    "ROBOT_PLATFORM",
    "LIBERO_TYPE",
    "RLINF_NODE_RANK",
    "RLINF_COMM_NET_DEVICES",
    "RLINF_ROBOT_MOCKS",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_MAX_CONNECTIONS",
    "TOKENIZERS_PARALLELISM",
    "PYTORCH_CUDA_ALLOC_CONF",
    "NUMBA_DISABLE_JIT",
)


@dataclass(frozen=True)
class LaunchPlan:
    """Fully resolved subprocess invocation for an RLinf run."""

    recipe: RecipeSpec
    command: list[str]
    env: dict[str, str]
    log_dir: Path | None
    log_file: Path | None
    missing_searchpath_env: tuple[str, ...] = ()
    missing_body_env: tuple[str, ...] = ()


def _prepend_pythonpath(env: dict[str, str], paths: Sequence[str]) -> None:
    existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    ordered: list[str] = []
    for item in [*paths, *existing]:
        if item and item not in ordered:
            ordered.append(item)
    env["PYTHONPATH"] = os.pathsep.join(ordered)


def _append_pythonpath(env: dict[str, str], paths: Sequence[str]) -> None:
    existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    ordered: list[str] = []
    for item in [*existing, *paths]:
        if item and item not in ordered:
            ordered.append(item)
    env["PYTHONPATH"] = os.pathsep.join(ordered)


def _apply_sim_env(env: dict[str, str], repo_root: Path) -> None:
    """Apply the same non-destructive defaults as ``examples/embodiment/sim_env.sh``."""
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("PYOPENGL_PLATFORM", "egl")
    env.setdefault("OMNIGIBSON_NO_OMNI_LOGS", "1")
    env.setdefault("OMNIGIBSON_DEBUG", "0")
    env.setdefault("OMNIGIBSON_HEADLESS", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    og_data = env.get("OMNIGIBSON_DATA_PATH")
    if og_data:
        env.setdefault("OMNIGIBSON_DATASET_PATH", f"{og_data}/behavior-1k-assets/")
        env.setdefault("OMNIGIBSON_KEY_PATH", f"{og_data}/omnigibson.key")
        env.setdefault("OMNIGIBSON_ASSET_PATH", f"{og_data}/omnigibson-robot-assets/")

    isaac_path = env.get("ISAAC_PATH")
    if isaac_path:
        env.setdefault("EXP_PATH", f"{isaac_path}/apps")
        env.setdefault("CARB_APP_PATH", f"{isaac_path}/kit")

    extra_pythonpaths: list[str] = []
    if env.get("DREAMZERO_PATH"):
        extra_pythonpaths.append(env["DREAMZERO_PATH"])
    if env.get("ROBOTWIN_PATH"):
        extra_pythonpaths.extend([str(repo_root), env["ROBOTWIN_PATH"]])
    if extra_pythonpaths:
        _prepend_pythonpath(env, extra_pythonpaths)


def _build_env(
    recipe: RecipeSpec,
    repo_root: Path,
    base_env: Mapping[str, str],
) -> dict[str, str]:
    env = dict(base_env)
    env.pop(ACTIVATE_FILE_ENV, None)
    env.pop("_RLINF_CLI_DELEGATED", None)
    env.pop("_RLINF_DOCTOR_DELEGATED", None)
    env["REPO_PATH"] = str(repo_root)
    _prepend_pythonpath(env, [str(repo_root)])

    profile = recipe.env_profile
    if profile == "embodied_sim":
        env.setdefault("EMBODIED_PATH", str(repo_root / "examples/embodiment"))
        env.setdefault("EVALUATIONS_PATH", str(repo_root / "evaluations"))
        _apply_sim_env(env, repo_root)
        if recipe.subgroup == "robocasa365":
            env.setdefault("NUMBA_DISABLE_JIT", "1")
        if recipe.subgroup == "libero" or "libero" in recipe.name.lower():
            env.setdefault("ROBOT_PLATFORM", "LIBERO")
            libero_type = env.setdefault("LIBERO_TYPE", "standard")
            if libero_type == "pro":
                env.setdefault("LIBERO_PERTURBATION", "all")
            elif libero_type == "plus":
                env.setdefault("LIBERO_SUFFIX", "all")
        else:
            env.setdefault("ROBOT_PLATFORM", "LIBERO")
    elif profile == "embodied_real":
        env.setdefault("EMBODIED_PATH", str(repo_root / "examples/embodiment"))
        env.setdefault("EVALUATIONS_PATH", str(repo_root / "evaluations"))
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
    elif profile == "diffusion":
        env.setdefault("DIFFUSION_PATH", str(repo_root / "examples/diffusion"))
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    elif profile == "sft_vla":
        env.setdefault("EMBODIED_PATH", str(repo_root / "examples/sft"))
        env.setdefault("MUJOCO_GL", "egl")
        env.setdefault("PYOPENGL_PLATFORM", "egl")
        if env.get("DREAMZERO_PATH"):
            _prepend_pythonpath(env, [env["DREAMZERO_PATH"]])
    elif profile == "sft_vlm":
        env.setdefault("VLM_PATH", str(repo_root / "examples/sft"))
        env.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    elif profile == "agent_reason":
        env.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env.setdefault("RAY_DEDUP_LOGS", "0")
        _prepend_pythonpath(env, [str(repo_root / "examples")])
        megatron_path = Path("/opt/Megatron-LM")
        existing_pp = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        has_megatron = any("megatron-lm" in p.lower() for p in existing_pp)
        if megatron_path.is_dir() and not has_megatron:
            _append_pythonpath(env, [str(megatron_path)])
    elif profile == "reward":
        env.setdefault("REWARD_PATH", str(repo_root / "examples/reward"))
        env.setdefault("EMBODIED_PATH", str(repo_root / "examples/reward"))

    return env


def _has_override_key(overrides: Sequence[str], key: str) -> bool:
    prefixes = (f"{key}=", f"+{key}=", f"++{key}=")
    return any(item.startswith(prefixes) for item in overrides)


def _venv_python_path(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _prepend_path_env(env: dict[str, str], entry: str) -> None:
    existing = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    if existing and existing[0] == entry:
        return
    ordered = [entry, *(p for p in existing if p != entry)]
    env["PATH"] = os.pathsep.join(ordered)


def resolve_venv_python(
    repo_root: Path,
    *,
    venv: Path | None = None,
    base_env: Mapping[str, str] | None = None,
) -> tuple[str, Path | None]:
    """Resolve the target Python executable and optional venv directory.

    Resolution order:
    1. Explicit ``--venv`` path (fails with :class:`FileNotFoundError` if missing).
    2. Active ``VIRTUAL_ENV`` when it points to a valid Python interpreter.
    3. Current ``sys.executable`` when running inside an active environment
       (``CONDA_PREFIX`` or ``sys.prefix != sys.base_prefix``) that already has
       RLinf's runtime stack.
    4. Default ``<repo_root>/.venv`` when present.
    5. Current ``sys.executable`` as final fallback.

    Args:
        repo_root: RLinf repository root.
        venv: Optional explicit virtual environment directory.
        base_env: Environment mapping to inspect for ``VIRTUAL_ENV``.

    Returns:
        Tuple of ``(python_executable, resolved_venv_dir_or_none)``.

    Raises:
        FileNotFoundError: If an explicit ``venv`` does not contain a Python binary.
    """
    current_py_abs = os.path.abspath(sys.executable)

    if venv is not None:
        expanded = venv.expanduser()
        if expanded.is_absolute():
            candidate = expanded
        else:
            cwd_candidate = Path.cwd() / expanded
            repo_candidate = repo_root / expanded
            candidate = (
                cwd_candidate
                if _venv_python_path(cwd_candidate).is_file()
                or not _venv_python_path(repo_candidate).is_file()
                else repo_candidate
            )
        py_path = _venv_python_path(candidate)
        if not py_path.is_file():
            raise FileNotFoundError(
                f"Virtual environment not found at '{venv}' (expected '{py_path}'). "
                f"Run 'rlinf install ... --venv {venv}' first."
            )
        resolved_venv = candidate.resolve()
        py_abs = os.path.abspath(str(py_path))
        if current_py_abs == py_abs:
            return sys.executable, resolved_venv
        return py_abs, resolved_venv

    env_map = os.environ if base_env is None else base_env
    active_venv_raw = env_map.get("VIRTUAL_ENV")
    if active_venv_raw:
        active_venv = Path(active_venv_raw).expanduser()
        active_py = _venv_python_path(active_venv)
        if active_py.is_file():
            resolved_active = active_venv.resolve()
            active_py_abs = os.path.abspath(str(active_py))
            if current_py_abs == active_py_abs:
                return sys.executable, resolved_active
            return active_py_abs, resolved_active

    if (
        env_map.get("CONDA_PREFIX") or sys.prefix != sys.base_prefix
    ) and importlib.util.find_spec("hydra") is not None:
        return sys.executable, None

    default_venv = repo_root / ".venv"
    default_py = _venv_python_path(default_venv)
    if default_py.is_file():
        return os.path.abspath(str(default_py)), default_venv.resolve()

    return sys.executable, None


_BASH_INTERNAL_ENV_KEYS: frozenset[str] = frozenset(
    {"_", "SHLVL", "PWD", "OLDPWD", "PS1"}
)


def load_venv_activate_env(
    venv_dir: Path,
    base_env: Mapping[str, str],
) -> dict[str, str]:
    """Return a copy of ``base_env`` with ``<venv_dir>/bin/activate`` applied.

    Captures custom ``export`` and ``source`` hooks that ``requirements/install.sh``
    appends to ``bin/activate`` (e.g. ``LD_LIBRARY_PATH``, ``PYTHONPATH``,
    ``OMNI_KIT_ACCEPT_EULA``, vendor toolkits) so ``rlinf train`` / ``doctor``
    work directly right after ``rlinf install`` without manual ``source``.
    """
    env = dict(base_env)
    resolved_venv = venv_dir.resolve()
    bin_dir = str(resolved_venv / ("Scripts" if os.name == "nt" else "bin"))

    active_raw = env.get("VIRTUAL_ENV")
    if active_raw and Path(active_raw).expanduser().resolve() == resolved_venv:
        return env

    activate_script = resolved_venv / "bin" / "activate"
    bash_bin = shutil.which("bash")
    if activate_script.is_file() and bash_bin is not None:
        probe_env = dict(env)
        probe_env.setdefault("PATH", os.environ.get("PATH", "/usr/bin:/bin"))
        try:
            proc = subprocess.run(
                [
                    bash_bin,
                    "-c",
                    'source "$1" >/dev/null 2>&1 && env -0',
                    "_",
                    str(activate_script),
                ],
                env=probe_env,
                capture_output=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                parsed: dict[str, str] = {}
                for entry in proc.stdout.decode(
                    "utf-8", errors="surrogateescape"
                ).split("\x00"):
                    if "=" not in entry:
                        continue
                    key, val = entry.split("=", 1)
                    if key in _BASH_INTERNAL_ENV_KEYS:
                        continue
                    parsed[key] = val
                for key, val in parsed.items():
                    if base_env.get(key) != val:
                        env[key] = val
        except (OSError, subprocess.TimeoutExpired):
            pass

    env["VIRTUAL_ENV"] = str(resolved_venv)
    _prepend_path_env(env, bin_dir)
    return env


def _hydra_escape_key(key: str) -> str:
    return key.replace("\\", "\\\\").replace(",", "\\,").replace(":", "\\:")


def _hydra_format_value(val: object) -> str:
    if isinstance(val, dict):
        inner = ", ".join(
            f"{_hydra_escape_key(str(k))}: {_hydra_format_value(v)}"
            for k, v in val.items()
        )
        return "{" + inner + "}"
    if isinstance(val, list):
        return "[" + ", ".join(_hydra_format_value(v) for v in val) + "]"
    s = str(val)
    escaped = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _parse_placement_value(raw_value: str) -> str | dict[str, str]:
    """Parse ``<ranks>`` or ``<ranks>@<node_group>`` into a placement value."""
    spec = raw_value.strip()
    if "@" not in spec:
        if not spec:
            raise ValueError(
                "Empty placement rank specification. Expected e.g. '0', '0-3', or '0@4090'."
            )
        return spec

    ranks_part, ng_part = spec.split("@", 1)
    ranks = ranks_part.strip()
    if "@" in ng_part:
        raise ValueError(
            f"Invalid '--placement' spec '{raw_value}': multiple '@' separators are not allowed."
        )
    groups = [g.strip() for g in ng_part.split(",") if g.strip()]
    if not ranks or not groups:
        raise ValueError(
            f"Invalid '--placement' spec '{raw_value}'. "
            "Expected '<ranks>@<node_group>[,<node_group>...]' (e.g. '0@franka' or '0-15@a800,4090')."
        )
    return {"node_group": ",".join(groups), "placement": ranks}


def _build_placement_overrides(
    recipe: RecipeSpec,
    repo_root: Path,
    placements: Sequence[str],
    existing_overrides: Sequence[str],
) -> list[str]:
    """Translate ``--placement`` flags into valid Hydra ``cluster.component_placement`` overrides."""
    if not placements:
        return []

    if any(
        item.lstrip("+~").startswith("cluster.component_placement")
        for item in existing_overrides
    ):
        raise ValueError(
            "Cannot combine '--placement' with raw 'cluster.component_placement' Hydra overrides."
        )

    cleaned = [p.strip() for p in placements]
    if any(not p for p in cleaned):
        raise ValueError(
            "Empty '--placement' value. Expected e.g. '0', '0-3@a800', or 'actor=0-3'."
        )

    has_eq = ["=" in p for p in cleaned]
    if any(has_eq) and not all(has_eq):
        raise ValueError(
            "Cannot mix collocated '--placement <ranks>[@<node_group>]' with "
            "per-component '--placement <comp>=<ranks>[@<node_group>]'. "
            "Use one form consistently."
        )

    if importlib.util.find_spec("yaml") is None:
        raise ValueError(
            "PyYAML is required for '--placement' to inspect 'cluster.component_placement'. "
            "Install an environment first ('rlinf install ...') or pass '--venv <dir>'."
        )

    base_placement = extract_component_placement(recipe, repo_root) or {}

    if not any(has_eq):
        if len(cleaned) > 1:
            raise ValueError(
                f"Expected a single collocated '--placement <ranks>' value, got {cleaned}. "
                "Use '--placement 0,1' or '--placement 0-1' for multiple ranks."
            )
        placement_val = _parse_placement_value(cleaned[0])
        components: list[str] = []
        for raw_key in base_placement:
            for comp in str(raw_key).split(","):
                comp = comp.strip()
                if comp and comp not in components:
                    components.append(comp)
        if not components:
            raise ValueError(
                f"Recipe '{recipe.qualified_name}' does not declare 'cluster.component_placement'. "
                "Specify component names explicitly, e.g. '--placement actor,env,rollout=0'."
            )
        final_mapping: dict[str, object] = {",".join(components): placement_val}
    else:
        parsed_entries: list[tuple[list[str], str | dict[str, str]]] = []
        overridden_components: set[str] = set()
        for item in cleaned:
            raw_comps, raw_rank_spec = item.split("=", 1)
            comps = [c.strip() for c in raw_comps.split(",") if c.strip()]
            if not comps or not raw_rank_spec.strip():
                raise ValueError(
                    f"Invalid '--placement' spec '{item}'. "
                    "Expected '<component>[,<component>...]=<ranks>[@<node_group>]'."
                )
            placement_val = _parse_placement_value(raw_rank_spec)
            dups = [c for c in comps if c in overridden_components]
            if dups:
                raise ValueError(
                    f"Duplicate component(s) in '--placement': {', '.join(dups)}."
                )
            overridden_components.update(comps)
            parsed_entries.append((comps, placement_val))

        final_mapping = {}
        # Preserve untouched components from the recipe's base placement.
        for raw_key, raw_val in base_placement.items():
            remaining = [
                c.strip()
                for c in str(raw_key).split(",")
                if c.strip() and c.strip() not in overridden_components
            ]
            if remaining:
                final_mapping[",".join(remaining)] = raw_val
        for comps, placement_val in parsed_entries:
            final_mapping[",".join(comps)] = placement_val

    entries = ", ".join(
        f"{_hydra_escape_key(str(k))}: {_hydra_format_value(v)}"
        for k, v in final_mapping.items()
    )
    overrides_out: list[str] = []
    if base_placement:
        overrides_out.append("~cluster.component_placement")
    overrides_out.append(f"+cluster.component_placement={{{entries}}}")
    return overrides_out


def build_launch_plan(
    recipe: RecipeSpec,
    repo_root: Path,
    overrides: Sequence[str] = (),
    *,
    log_dir: Path | None = None,
    venv: Path | None = None,
    placements: Sequence[str] = (),
    base_env: Mapping[str, str] | None = None,
    python_executable: str | None = None,
) -> LaunchPlan:
    """Build the resolved subprocess command and environment for ``recipe``.

    Args:
        recipe: Resolved :class:`RecipeSpec`.
        repo_root: RLinf repository root.
        overrides: Raw Hydra overrides forwarded verbatim.
        log_dir: Optional explicit log directory (overrides default timestamped dir).
        venv: Optional virtual environment directory whose Python should launch the run.
        base_env: Base environment mapping (defaults to ``os.environ``).
        python_executable: Explicit Python interpreter path (takes precedence over ``venv``).

    Returns:
        A :class:`LaunchPlan` ready for execution or dry-run inspection.
    """
    raw_env: Mapping[str, str] = os.environ if base_env is None else base_env
    if python_executable is not None:
        py = python_executable
        effective_base: Mapping[str, str] = raw_env
    else:
        py, resolved_venv = resolve_venv_python(repo_root, venv=venv, base_env=raw_env)
        if resolved_venv is not None:
            effective_base = load_venv_activate_env(resolved_venv, raw_env)
        else:
            effective_base = raw_env
    env = _build_env(recipe, repo_root, effective_base)

    command: list[str] = [
        py,
        str(recipe.entry_script),
        "--config-path",
        str(recipe.config_dir),
        "--config-name",
        recipe.name,
    ]

    if len(recipe.searchpath) == 1:
        command.extend(["--config-dir", str(recipe.searchpath[0])])
    elif len(recipe.searchpath) > 1 and not _has_override_key(
        overrides, "hydra.searchpath"
    ):
        sp_entries = ",".join(f"file://{p}" for p in recipe.searchpath)
        command.append(f"hydra.searchpath=[{sp_entries}]")

    resolved_log_dir: Path | None = None
    resolved_log_file: Path | None = None
    env_log_dir = env.get("RLINF_LOG_DIR", "").strip()
    if log_dir is not None:
        resolved_log_dir = log_dir.expanduser().resolve()
    elif env_log_dir and not _has_override_key(overrides, "runner.logger.log_path"):
        resolved_log_dir = Path(env_log_dir).expanduser().resolve()
    elif recipe.inject_log_path and not _has_override_key(
        overrides, "runner.logger.log_path"
    ):
        timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
        resolved_log_dir = repo_root / "logs" / f"{timestamp}-{recipe.name}"

    if resolved_log_dir is not None:
        log_stem = (
            "eval_embodiment.log"
            if recipe.mode == RecipeMode.EVAL
            else f"run_{recipe.family.value}.log"
        )
        resolved_log_file = resolved_log_dir / log_stem
        if not _has_override_key(overrides, "runner.logger.log_path"):
            command.append(f"runner.logger.log_path={resolved_log_dir}")

    placement_overrides = _build_placement_overrides(
        recipe, repo_root, placements, overrides
    )
    command.extend(placement_overrides)
    command.extend(overrides)
    env_search_dirs = [
        recipe.config_dir,
        *recipe.searchpath,
        repo_root / "examples/embodiment/config",
    ]
    searchpath_vars, body_vars = extract_required_env_vars(
        recipe.config_file, search_dirs=env_search_dirs
    )
    missing_searchpath = tuple(v for v in searchpath_vars if not env.get(v))
    missing_body = tuple(v for v in body_vars if not env.get(v))
    return LaunchPlan(
        recipe=recipe,
        command=command,
        env=env,
        log_dir=resolved_log_dir,
        log_file=resolved_log_file,
        missing_searchpath_env=missing_searchpath,
        missing_body_env=missing_body,
    )


def format_dry_run(plan: LaunchPlan) -> str:
    """Format a human-readable shell preview of ``plan``."""
    lines = [
        f"# recipe: {plan.recipe.family.value}/{plan.recipe.mode.value} ({plan.recipe.qualified_name})",
        f"# config: {plan.recipe.config_file}",
    ]
    if plan.missing_searchpath_env:
        lines.append(
            f"# error: missing required searchpath env var(s): {', '.join(plan.missing_searchpath_env)}"
        )
    if plan.missing_body_env:
        lines.append(
            f"# warning: unset env var(s) referenced in YAML: {', '.join(plan.missing_body_env)}"
        )
    for key in _KEY_ENV_KEYS:
        if key in plan.env:
            lines.append(f"export {key}={shlex.quote(plan.env[key])}")
    lines.append(shlex.join(plan.command))
    return "\n".join(lines) + "\n"


def _normalize_returncode(rc: int) -> int:
    """Convert negative POSIX signal return codes to ``128 + signum``."""
    return 128 + (-rc) if rc < 0 else rc


def _same_foreground_pgrp() -> bool:
    """Return ``True`` when the current process shares the terminal foreground pgrp."""
    if not hasattr(os, "tcgetpgrp") or not hasattr(os, "getpgrp"):
        return False
    try:
        return sys.stdin.isatty() and os.tcgetpgrp(sys.stdin.fileno()) == os.getpgrp()
    except (OSError, ValueError, AttributeError):
        return False


def _format_duration(seconds: float) -> str:
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}h{mins:02d}m{secs:02d}s"
    if mins:
        return f"{mins}m{secs:02d}s"
    return f"{seconds:.1f}s"


def check_launch_plan(
    plan: LaunchPlan,
    *,
    stream: TextIO | None = None,
    err_stream: TextIO | None = None,
) -> int:
    """Validate Hydra config composition and overrides via ``--cfg job`` without launching Ray.

    Args:
        plan: Resolved :class:`LaunchPlan`.
        stream: Output stream for confirmation messages.
        err_stream: Error stream for validation failures.

    Returns:
        ``0`` if Hydra composes the configuration cleanly, otherwise non-zero.
    """
    out = sys.stdout if stream is None else stream
    err = sys.stderr if err_stream is None else err_stream

    if plan.missing_searchpath_env:
        missing = ", ".join(plan.missing_searchpath_env)
        err.write(
            f"error: recipe '{plan.recipe.qualified_name}' requires environment "
            f"variable(s) in hydra.searchpath: {missing}.\n"
        )
        err.flush()
        return 2

    check_cmd = [*plan.command, "--cfg", "job"]
    proc = subprocess.run(
        check_cmd,
        env=plan.env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        if proc.stderr:
            err.write(proc.stderr)
        elif proc.stdout:
            err.write(proc.stdout)
        err.flush()
        return proc.returncode

    out.write(
        f"[rlinf] Config OK: {plan.recipe.family.value}/{plan.recipe.mode.value} "
        f"({plan.recipe.qualified_name})\n"
    )
    if plan.missing_body_env:
        out.write(
            f"[rlinf] Note: YAML references unset env var(s): "
            f"{', '.join(plan.missing_body_env)}\n"
        )
    out.flush()
    return 0


def execute_launch_plan(
    plan: LaunchPlan,
    *,
    dry_run: bool = False,
    check_only: bool = False,
    stream: TextIO | None = None,
    err_stream: TextIO | None = None,
) -> int:
    """Execute ``plan``, validate config when ``check_only`` is set, or preview on ``dry_run``.

    Forwards ``SIGINT`` and ``SIGTERM`` to the child process so Ray workers and
    accelerator resources run their shutdown handlers before the CLI exits.

    Args:
        plan: Resolved :class:`LaunchPlan`.
        dry_run: When ``True``, print the resolved command and exit ``0``.
        check_only: When ``True``, run Hydra ``--cfg job`` validation without starting Ray.
        stream: Output stream (defaults to ``sys.stdout``).
        err_stream: Error stream (defaults to ``sys.stderr``).

    Returns:
        Subprocess exit code (``0`` on dry run or successful validation).
    """
    out = sys.stdout if stream is None else stream
    err = sys.stderr if err_stream is None else err_stream
    if dry_run:
        out.write(format_dry_run(plan))
        out.flush()
        return 0
    if check_only:
        return check_launch_plan(plan, stream=out, err_stream=err)

    if plan.missing_searchpath_env:
        missing = ", ".join(plan.missing_searchpath_env)
        err.write(
            f"error: recipe '{plan.recipe.qualified_name}' requires environment "
            f"variable(s) in hydra.searchpath: {missing}. Export them before running.\n"
        )
        err.flush()
        return 2

    if plan.missing_body_env:
        err.write(
            f"[rlinf] warning: YAML references unset env var(s): "
            f"{', '.join(plan.missing_body_env)}\n"
        )
        err.flush()

    log_note = f" | Logs: {plan.log_file}" if plan.log_file is not None else ""
    out.write(
        f"[rlinf] Launching {plan.recipe.family.value}/{plan.recipe.mode.value}: "
        f"{plan.recipe.qualified_name}{log_note}\n"
    )
    out.flush()

    log_handle = None
    if plan.log_dir is not None and plan.log_file is not None:
        plan.log_dir.mkdir(parents=True, exist_ok=True)
        log_handle = plan.log_file.open("a", encoding="utf-8")
        log_handle.write(shlex.join(plan.command) + "\n")
        log_handle.flush()

    start_time = time.monotonic()
    proc = subprocess.Popen(
        plan.command,
        env=plan.env,
        stdout=subprocess.PIPE if log_handle is not None else None,
        stderr=subprocess.STDOUT if log_handle is not None else None,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    prev_sigterm = None
    if threading.current_thread() is threading.main_thread():

        def _forward_sigterm(_signum, _frame) -> None:
            if proc.poll() is None:
                proc.terminate()

        prev_sigterm = signal.signal(signal.SIGTERM, _forward_sigterm)

    def _drain_stdout() -> None:
        if log_handle is None or proc.stdout is None:
            return
        for line in proc.stdout:
            out.write(line)
            out.flush()
            log_handle.write(line)
            log_handle.flush()

    rc = 1
    interrupted = False
    try:
        while True:
            try:
                _drain_stdout()
                rc = proc.wait()
                break
            except KeyboardInterrupt:
                if not interrupted:
                    interrupted = True
                    if proc.poll() is None and not _same_foreground_pgrp():
                        proc.send_signal(signal.SIGINT)
                else:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            rc = proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            rc = proc.wait()
                    else:
                        rc = proc.returncode
                    break
    finally:
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()
        if log_handle is not None:
            log_handle.close()

    rc = _normalize_returncode(rc)
    elapsed = _format_duration(time.monotonic() - start_time)
    status_word = "Finished" if rc == 0 else f"Failed (exit {rc})"
    out.write(f"[rlinf] {status_word} in {elapsed}{log_note}\n")
    out.flush()
    return rc
