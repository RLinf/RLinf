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

from .catalog import RecipeCatalog, RecipeMode, RecipeSpec
from .shell import ShellHookManager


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


class VenvResolver:
    """Resolves the target Python interpreter and loads ``bin/activate`` exports."""

    _BASH_INTERNAL_ENV_KEYS: frozenset[str] = frozenset(
        {"_", "SHLVL", "PWD", "OLDPWD", "PS1"}
    )

    @staticmethod
    def venv_python_path(venv_dir: Path) -> Path:
        if os.name == "nt":
            return venv_dir / "Scripts" / "python.exe"
        return venv_dir / "bin" / "python"

    @staticmethod
    def _activate_script_path(venv_dir: Path) -> Path:
        if os.name == "nt":
            return venv_dir / "Scripts" / "activate"
        return venv_dir / "bin" / "activate"

    @staticmethod
    def _prepend_path_env(env: dict[str, str], entry: str) -> None:
        existing = [p for p in env.get("PATH", "").split(os.pathsep) if p]
        if existing and existing[0] == entry:
            return
        env["PATH"] = os.pathsep.join([entry, *(p for p in existing if p != entry)])

    @staticmethod
    def python_env_identity(exe: str | Path) -> Path:
        """Return a venv's root path (or executable path) without dereferencing python symlinks."""
        path = Path(exe)
        resolved_dir = path.parent.resolve()
        venv_root = resolved_dir.parent
        if (venv_root / "pyvenv.cfg").is_file():
            return venv_root
        return resolved_dir / path.name

    @staticmethod
    def _is_within(path: Path, parent: Path) -> bool:
        try:
            path.resolve().relative_to(parent.resolve())
            return True
        except ValueError:
            return False

    @classmethod
    def resolve_python(
        cls,
        repo_root: Path,
        *,
        venv: Path | None = None,
        base_env: Mapping[str, str] | None = None,
    ) -> tuple[str, Path | None]:
        """Resolve the target Python executable and optional venv directory.

        Resolution order:
        1. Explicit ``--venv`` path (raises ``FileNotFoundError`` if missing).
        2. Active ``VIRTUAL_ENV`` inside ``repo_root`` (e.g. ``.venv-openpi``
           selected via ``rlinf use`` or ``source``).
        3. Repository default ``<repo_root>/.venv`` or ``<repo_root>/.rlinf/venv``
           when present (takes precedence over external/container-default venvs
           such as ``/opt/venv/openvla`` or the venv where ``rlinf-cli`` is
           installed).
        4. External active ``VIRTUAL_ENV`` when it points to a valid Python
           interpreter (e.g. Docker ``switch_env`` when no repo ``.venv`` exists).
        5. Current ``sys.executable`` when running inside an active environment
           (``CONDA_PREFIX`` or ``sys.prefix != sys.base_prefix``) that already
           has RLinf's runtime stack; returns ``Path(sys.prefix).resolve()``
           when ``VIRTUAL_ENV`` is unset so ``bin/activate`` exports still load.
        6. Current ``sys.executable`` as final fallback.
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
                    if cls.venv_python_path(cwd_candidate).is_file()
                    or not cls.venv_python_path(repo_candidate).is_file()
                    else repo_candidate
                )
            py_path = cls.venv_python_path(candidate)
            if not py_path.is_file():
                raise FileNotFoundError(
                    f"Virtual environment not found at '{venv}' (expected '{py_path}'). "
                    f"Run 'rlinf install ... --venv {venv}' first."
                )
            resolved_venv = candidate.resolve()
            py_abs = os.path.abspath(str(py_path))
            return (
                (sys.executable if current_py_abs == py_abs else py_abs),
                resolved_venv,
            )

        env_map = os.environ if base_env is None else base_env
        active_venv_raw = env_map.get("VIRTUAL_ENV")
        external_active: tuple[str, Path] | None = None
        if active_venv_raw:
            active_venv = Path(active_venv_raw).expanduser()
            active_py = cls.venv_python_path(active_venv)
            if active_py.is_file():
                resolved_active = active_venv.resolve()
                active_py_abs = os.path.abspath(str(active_py))
                active_pair = (
                    (
                        sys.executable
                        if current_py_abs == active_py_abs
                        else active_py_abs
                    ),
                    resolved_active,
                )
                if cls._is_within(resolved_active, repo_root):
                    return active_pair
                external_active = active_pair

        for default_venv in (repo_root / ".venv", repo_root / ".rlinf" / "venv"):
            default_py = cls.venv_python_path(default_venv)
            if default_py.is_file():
                default_py_abs = os.path.abspath(str(default_py))
                return (
                    (
                        sys.executable
                        if current_py_abs == default_py_abs
                        else default_py_abs
                    ),
                    default_venv.resolve(),
                )

        if external_active is not None:
            return external_active

        if (
            env_map.get("CONDA_PREFIX") or sys.prefix != sys.base_prefix
        ) and importlib.util.find_spec("hydra") is not None:
            if not env_map.get("CONDA_PREFIX") and sys.prefix != sys.base_prefix:
                prefix_dir = Path(sys.prefix).resolve()
                if cls._activate_script_path(prefix_dir).is_file():
                    return sys.executable, prefix_dir
            return sys.executable, None

        if not env_map.get("CONDA_PREFIX") and sys.prefix != sys.base_prefix:
            prefix_dir = Path(sys.prefix).resolve()
            if cls._activate_script_path(prefix_dir).is_file():
                return sys.executable, prefix_dir

        return sys.executable, None

    @classmethod
    def load_activate_env(
        cls,
        venv_dir: Path,
        base_env: Mapping[str, str],
    ) -> dict[str, str]:
        """Return a copy of ``base_env`` with ``<venv_dir>/bin/activate`` applied."""
        env = dict(base_env)
        resolved_venv = venv_dir.resolve()
        bin_dir = str(resolved_venv / ("Scripts" if os.name == "nt" else "bin"))

        active_raw = env.get("VIRTUAL_ENV")
        if active_raw and Path(active_raw).expanduser().resolve() == resolved_venv:
            return env
        if active_raw:
            old_bin = str(
                Path(active_raw).expanduser().resolve()
                / ("Scripts" if os.name == "nt" else "bin")
            )
            env["PATH"] = os.pathsep.join(
                p for p in env.get("PATH", "").split(os.pathsep) if p and p != old_bin
            )
            env.pop("VIRTUAL_ENV", None)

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
                        if key in cls._BASH_INTERNAL_ENV_KEYS:
                            continue
                        parsed[key] = val
                    for key, val in parsed.items():
                        if base_env.get(key) == val:
                            continue
                        if key == "PYTHONPATH" and base_env.get("PYTHONPATH"):
                            # Keep caller-specified PYTHONPATH entries ahead of
                            # entries prepended by bin/activate (e.g. MEGATRON_PATH).
                            caller_entries = [
                                p for p in base_env["PYTHONPATH"].split(os.pathsep) if p
                            ]
                            activate_entries = [p for p in val.split(os.pathsep) if p]
                            merged: list[str] = []
                            for entry in [*caller_entries, *activate_entries]:
                                if entry not in merged:
                                    merged.append(entry)
                            env[key] = os.pathsep.join(merged)
                        else:
                            env[key] = val
            except (OSError, subprocess.TimeoutExpired):
                pass

        env["VIRTUAL_ENV"] = str(resolved_venv)
        cls._prepend_path_env(env, bin_dir)
        return env


class LaunchPlanner:
    """Builds, formats, validates, and executes RLinf launch plans."""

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

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.catalog = RecipeCatalog(repo_root)

    @staticmethod
    def _prepend_pythonpath(env: dict[str, str], paths: Sequence[str]) -> None:
        existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        ordered: list[str] = []
        for item in [*paths, *existing]:
            if item and item not in ordered:
                ordered.append(item)
        env["PYTHONPATH"] = os.pathsep.join(ordered)

    @staticmethod
    def _append_pythonpath(env: dict[str, str], paths: Sequence[str]) -> None:
        existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        ordered: list[str] = []
        for item in [*existing, *paths]:
            if item and item not in ordered:
                ordered.append(item)
        env["PYTHONPATH"] = os.pathsep.join(ordered)

    def _apply_embodied_sim_env(self, env: dict[str, str], recipe: RecipeSpec) -> None:
        env.setdefault("EMBODIED_PATH", str(self.repo_root / "examples/embodiment"))
        env.setdefault("EVALUATIONS_PATH", str(self.repo_root / "evaluations"))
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
            env.setdefault(
                "OMNIGIBSON_ASSET_PATH", f"{og_data}/omnigibson-robot-assets/"
            )

        isaac_path = env.get("ISAAC_PATH")
        if isaac_path:
            env.setdefault("EXP_PATH", f"{isaac_path}/apps")
            env.setdefault("CARB_APP_PATH", f"{isaac_path}/kit")

        extra_pp: list[str] = []
        if env.get("DREAMZERO_PATH"):
            extra_pp.append(env["DREAMZERO_PATH"])
        if env.get("ROBOTWIN_PATH"):
            extra_pp.extend([str(self.repo_root), env["ROBOTWIN_PATH"]])
        if extra_pp:
            self._prepend_pythonpath(env, extra_pp)

        if recipe.scope == "robocasa365" or "robocasa365" in recipe.name.lower():
            env.setdefault("NUMBA_DISABLE_JIT", "1")
        env.setdefault("ROBOT_PLATFORM", "LIBERO")
        if recipe.scope == "libero" or "libero" in recipe.name.lower():
            libero_type = env.setdefault("LIBERO_TYPE", "standard")
            if libero_type == "pro":
                env.setdefault("LIBERO_PERTURBATION", "all")
            elif libero_type == "plus":
                env.setdefault("LIBERO_SUFFIX", "all")

    def _apply_embodied_real_env(
        self, env: dict[str, str], _recipe: RecipeSpec
    ) -> None:
        env.setdefault("EMBODIED_PATH", str(self.repo_root / "examples/embodiment"))
        env.setdefault("EVALUATIONS_PATH", str(self.repo_root / "evaluations"))
        env.setdefault("TOKENIZERS_PARALLELISM", "false")

    def _apply_diffusion_env(self, env: dict[str, str], _recipe: RecipeSpec) -> None:
        env.setdefault("DIFFUSION_PATH", str(self.repo_root / "examples/diffusion"))
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    def _apply_sft_vla_env(self, env: dict[str, str], _recipe: RecipeSpec) -> None:
        env.setdefault("EMBODIED_PATH", str(self.repo_root / "examples/sft"))
        env.setdefault("MUJOCO_GL", "egl")
        env.setdefault("PYOPENGL_PLATFORM", "egl")
        if env.get("DREAMZERO_PATH"):
            self._prepend_pythonpath(env, [env["DREAMZERO_PATH"]])

    def _apply_sft_vlm_env(self, env: dict[str, str], _recipe: RecipeSpec) -> None:
        env.setdefault("VLM_PATH", str(self.repo_root / "examples/sft"))
        env.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")

    def _apply_agent_reason_env(self, env: dict[str, str], _recipe: RecipeSpec) -> None:
        env.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env.setdefault("RAY_DEDUP_LOGS", "0")
        self._prepend_pythonpath(env, [str(self.repo_root / "examples")])
        megatron_path = Path("/opt/Megatron-LM")
        existing_pp = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        has_megatron = any("megatron-lm" in p.lower() for p in existing_pp)
        if megatron_path.is_dir() and not has_megatron:
            self._append_pythonpath(env, [str(megatron_path)])

    def _apply_reward_env(self, env: dict[str, str], _recipe: RecipeSpec) -> None:
        env.setdefault("REWARD_PATH", str(self.repo_root / "examples/reward"))
        env.setdefault("EMBODIED_PATH", str(self.repo_root / "examples/reward"))

    def _build_env(
        self,
        recipe: RecipeSpec,
        base_env: Mapping[str, str],
    ) -> dict[str, str]:
        env = dict(base_env)
        env.pop(ShellHookManager.ACTIVATE_FILE_ENV, None)
        env.pop("_RLINF_CLI_DELEGATED", None)
        env.pop("_RLINF_DOCTOR_DELEGATED", None)
        env["REPO_PATH"] = str(self.repo_root)
        env.setdefault("HYDRA_FULL_ERROR", "1")
        base_pythonpath = [str(self.repo_root)]
        if env.get("RLINF_ROBOT_MOCKS"):
            for mock_dir in (
                self.repo_root / "tests",
                self.repo_root / "tests/robot_mocks",
            ):
                if mock_dir.is_dir():
                    base_pythonpath.append(str(mock_dir))
        self._prepend_pythonpath(env, base_pythonpath)

        handlers = {
            "embodied_sim": self._apply_embodied_sim_env,
            "embodied_real": self._apply_embodied_real_env,
            "diffusion": self._apply_diffusion_env,
            "sft_vla": self._apply_sft_vla_env,
            "sft_vlm": self._apply_sft_vlm_env,
            "agent_reason": self._apply_agent_reason_env,
            "reward": self._apply_reward_env,
        }
        handler = handlers.get(recipe.env_profile)
        if handler is not None:
            handler(env, recipe)
        return env

    @staticmethod
    def _has_override_key(overrides: Sequence[str], key: str) -> bool:
        prefixes = (f"{key}=", f"+{key}=", f"++{key}=")
        return any(item.startswith(prefixes) for item in overrides)

    @staticmethod
    def _hydra_escape_key(key: str) -> str:
        return key.replace("\\", "\\\\").replace(",", "\\,").replace(":", "\\:")

    @staticmethod
    def _hydra_quote_path(path_str: str) -> str:
        """Quote a Hydra path override only when it contains Hydra syntax characters."""
        if not path_str or any(
            ch.isspace() or ch in "=,[]{}()'\"\\#$~+" for ch in path_str
        ):
            escaped = path_str.replace("\\", "\\\\").replace('"', '\\"')
            return f'"{escaped}"'
        return path_str

    @classmethod
    def _hydra_format_value(cls, val: object) -> str:
        if isinstance(val, dict):
            inner = ", ".join(
                f"{cls._hydra_escape_key(str(k))}: {cls._hydra_format_value(v)}"
                for k, v in val.items()
            )
            return "{" + inner + "}"
        if isinstance(val, list):
            return "[" + ", ".join(cls._hydra_format_value(v) for v in val) + "]"
        s = str(val)
        escaped = s.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'

    @staticmethod
    def _parse_placement_value(raw_value: str) -> str | dict[str, str]:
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
        self,
        recipe: RecipeSpec,
        placements: Sequence[str],
        existing_overrides: Sequence[str],
    ) -> list[str]:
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

        base_placement = self.catalog.extract_component_placement(recipe) or {}

        if not any(has_eq):
            if len(cleaned) > 1:
                raise ValueError(
                    f"Expected a single collocated '--placement <ranks>' value, got {cleaned}. "
                    "Use '--placement 0,1' or '--placement 0-1' for multiple ranks."
                )
            placement_val = self._parse_placement_value(cleaned[0])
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
                placement_val = self._parse_placement_value(raw_rank_spec)
                dups = [c for c in comps if c in overridden_components]
                if dups:
                    raise ValueError(
                        f"Duplicate component(s) in '--placement': {', '.join(dups)}."
                    )
                overridden_components.update(comps)
                parsed_entries.append((comps, placement_val))

            final_mapping = {}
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
            f"{self._hydra_escape_key(str(k))}: {self._hydra_format_value(v)}"
            for k, v in final_mapping.items()
        )
        overrides_out: list[str] = []
        if base_placement:
            overrides_out.append("~cluster.component_placement")
        overrides_out.append(f"+cluster.component_placement={{{entries}}}")
        return overrides_out

    def build_plan(
        self,
        recipe: RecipeSpec,
        overrides: Sequence[str] = (),
        *,
        log_dir: Path | None = None,
        venv: Path | None = None,
        placements: Sequence[str] = (),
        base_env: Mapping[str, str] | None = None,
        python_executable: str | None = None,
    ) -> LaunchPlan:
        """Build the resolved subprocess command and environment for ``recipe``."""
        raw_env: Mapping[str, str] = os.environ if base_env is None else base_env
        if python_executable is not None:
            py = python_executable
            effective_base: Mapping[str, str] = raw_env
        else:
            py, resolved_venv = VenvResolver.resolve_python(
                self.repo_root, venv=venv, base_env=raw_env
            )
            effective_base = (
                VenvResolver.load_activate_env(resolved_venv, raw_env)
                if resolved_venv is not None
                else raw_env
            )
        env = self._build_env(recipe, effective_base)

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
        elif len(recipe.searchpath) > 1 and not self._has_override_key(
            overrides, "hydra.searchpath"
        ):
            sp_entries = ",".join(
                self._hydra_quote_path(f"file://{p}") for p in recipe.searchpath
            )
            command.append(f"hydra.searchpath=[{sp_entries}]")

        resolved_log_dir: Path | None = None
        resolved_log_file: Path | None = None
        env_log_dir = env.get("RLINF_LOG_DIR", "").strip()
        if log_dir is not None:
            resolved_log_dir = log_dir.expanduser().resolve()
        elif env_log_dir and not self._has_override_key(
            overrides, "runner.logger.log_path"
        ):
            resolved_log_dir = Path(env_log_dir).expanduser().resolve()
        elif recipe.inject_log_path and not self._has_override_key(
            overrides, "runner.logger.log_path"
        ):
            timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
            resolved_log_dir = self.repo_root / "logs" / f"{timestamp}-{recipe.name}"

        if resolved_log_dir is not None:
            log_stem = (
                "eval_embodiment.log"
                if recipe.mode == RecipeMode.EVAL
                else f"run_{recipe.runner.replace('/', '_')}.log"
            )
            resolved_log_file = resolved_log_dir / log_stem
            if not self._has_override_key(overrides, "runner.logger.log_path"):
                command.append(
                    f"runner.logger.log_path={self._hydra_quote_path(str(resolved_log_dir))}"
                )

        command.extend(self._build_placement_overrides(recipe, placements, overrides))
        command.extend(overrides)
        env_search_dirs = [
            recipe.config_dir,
            *recipe.searchpath,
            self.repo_root / "examples/embodiment/config",
        ]
        searchpath_vars, body_vars = RecipeCatalog.extract_required_env_vars(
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

    @classmethod
    def format_dry_run(cls, plan: LaunchPlan) -> str:
        """Format a human-readable shell preview of ``plan``."""
        lines = [
            f"# recipe: {plan.recipe.runner} ({plan.recipe.mode.value}: {plan.recipe.qualified_name})",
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
        for key in cls._KEY_ENV_KEYS:
            if key in plan.env:
                lines.append(f"export {key}={shlex.quote(plan.env[key])}")
        lines.append(shlex.join(plan.command))
        return "\n".join(lines) + "\n"

    @staticmethod
    def normalize_returncode(rc: int) -> int:
        """Convert negative POSIX signal return codes to ``128 + signum``."""
        return 128 + (-rc) if rc < 0 else rc

    @staticmethod
    def same_foreground_pgrp() -> bool:
        """Return ``True`` when the current process shares the terminal foreground pgrp."""
        if not hasattr(os, "tcgetpgrp") or not hasattr(os, "getpgrp"):
            return False
        try:
            return (
                sys.stdin.isatty() and os.tcgetpgrp(sys.stdin.fileno()) == os.getpgrp()
            )
        except (OSError, ValueError, AttributeError):
            return False

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total = int(round(seconds))
        mins, secs = divmod(total, 60)
        hours, mins = divmod(mins, 60)
        if hours:
            return f"{hours}h{mins:02d}m{secs:02d}s"
        if mins:
            return f"{mins}m{secs:02d}s"
        return f"{seconds:.1f}s"

    @staticmethod
    def check(
        plan: LaunchPlan,
        *,
        stream: TextIO | None = None,
        err_stream: TextIO | None = None,
    ) -> int:
        """Validate Hydra config composition via ``--cfg job`` without launching Ray."""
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

        proc = subprocess.run(
            [*plan.command, "--cfg", "job"],
            env=plan.env,
            capture_output=True,
            text=True,
            check=False,
        )
        if (
            proc.returncode == 0
            and plan.recipe.mode == RecipeMode.TRAIN
            and plan.recipe.runner == "embodied"
            and "dsrl_architecture:" in proc.stdout
        ):
            # --cfg job skips validate_cfg. Use the same interpreter as Hydra,
            # since the launcher itself does not require the training packages.
            proc = subprocess.run(
                [
                    plan.command[0],
                    "-c",
                    "import sys\n"
                    "from omegaconf import OmegaConf\n"
                    "from rlinf.config import validate_sac_cfg\n"
                    "cfg = OmegaConf.load(sys.stdin)\n"
                    "try:\n"
                    "    if cfg.algorithm.loss_type == 'embodied_sac':\n"
                    "        validate_sac_cfg(cfg)\n"
                    "except ValueError as exc:\n"
                    "    sys.stderr.write(f'error: {exc}\\n')\n"
                    "    sys.exit(2)",
                ],
                input=proc.stdout,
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
            f"[rlinf] Config OK: {plan.recipe.runner} ({plan.recipe.mode.value}) "
            f"({plan.recipe.qualified_name})\n"
        )
        if plan.missing_body_env:
            out.write(
                f"[rlinf] Note: YAML references unset env var(s): "
                f"{', '.join(plan.missing_body_env)}\n"
            )
        out.flush()
        return 0

    @classmethod
    def execute(
        cls,
        plan: LaunchPlan,
        *,
        dry_run: bool = False,
        check_only: bool = False,
        stream: TextIO | None = None,
        err_stream: TextIO | None = None,
    ) -> int:
        """Execute ``plan``, validate on ``check_only``, or preview on ``dry_run``."""
        out = sys.stdout if stream is None else stream
        err = sys.stderr if err_stream is None else err_stream
        if dry_run:
            out.write(cls.format_dry_run(plan))
            out.flush()
            return 0
        if check_only:
            return cls.check(plan, stream=out, err_stream=err)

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
            f"[rlinf] Launching {plan.recipe.runner} ({plan.recipe.mode.value}): "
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
                        if proc.poll() is None and not cls.same_foreground_pgrp():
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

        rc = cls.normalize_returncode(rc)
        elapsed = cls._format_duration(time.monotonic() - start_time)
        status_word = "Finished" if rc == 0 else f"Failed (exit {rc})"
        out.write(f"[rlinf] {status_word} in {elapsed}{log_note}\n")
        out.flush()
        return rc
