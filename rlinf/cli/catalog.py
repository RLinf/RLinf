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

"""Recipe discovery, runner registry, metadata inspection, and target resolution."""

from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable


class RecipeMode(str, Enum):
    """Execution mode selected by the CLI subcommand."""

    TRAIN = "train"
    EVAL = "eval"
    COLLECT = "collect"


@dataclass(frozen=True)
class RunnerSpec:
    """Declarative contract for one runnable RLinf runner entry."""

    name: str
    entries: dict[RecipeMode, str]
    env_profile: str
    searchpath: tuple[str, ...] = ()
    inject_log_path: bool = True


RUNNER_SPECS: dict[str, RunnerSpec] = {
    "embodied": RunnerSpec(
        name="embodied",
        entries={
            RecipeMode.TRAIN: "examples/embodiment/train_embodied_agent.py",
            RecipeMode.EVAL: "evaluations/eval_embodied_agent.py",
            RecipeMode.COLLECT: "examples/embodiment/collect_real_data.py",
        },
        env_profile="embodied_sim",
        searchpath=("examples/embodiment/config",),
        inject_log_path=True,
    ),
    "embodied/async": RunnerSpec(
        name="embodied/async",
        entries={
            RecipeMode.TRAIN: "examples/embodiment/train_async.py",
        },
        env_profile="embodied_sim",
        searchpath=("examples/embodiment/config",),
        inject_log_path=True,
    ),
    "embodied/rua": RunnerSpec(
        name="embodied/rua",
        entries={
            RecipeMode.TRAIN: "examples/embodiment/train_rua_agent.py",
        },
        env_profile="embodied_sim",
        searchpath=("examples/embodiment/config",),
        inject_log_path=True,
    ),
    "sft/vla": RunnerSpec(
        name="sft/vla",
        entries={
            RecipeMode.TRAIN: "examples/sft/train_vla_sft.py",
        },
        env_profile="sft_vla",
        searchpath=("examples/sft/config",),
        inject_log_path=True,
    ),
    "sft/vlm": RunnerSpec(
        name="sft/vlm",
        entries={
            RecipeMode.TRAIN: "examples/sft/train_vlm_sft.py",
        },
        env_profile="sft_vlm",
        searchpath=("examples/sft/config",),
        inject_log_path=True,
    ),
    "offline_rl/embodied": RunnerSpec(
        name="offline_rl/embodied",
        entries={
            RecipeMode.TRAIN: "examples/embodiment/train_offline_rl.py",
        },
        env_profile="embodied_sim",
        searchpath=("examples/offline_rl/config", "examples/embodiment/config"),
        inject_log_path=True,
    ),
    "offline_rl/cfg_rl": RunnerSpec(
        name="offline_rl/cfg_rl",
        entries={
            RecipeMode.TRAIN: "examples/offline_rl/policy_optimization/cfg_rl/train_cfg.py",
        },
        env_profile="embodied_sim",
        searchpath=("examples/offline_rl/config", "examples/embodiment/config"),
        inject_log_path=True,
    ),
    "offline_rl/recap": RunnerSpec(
        name="offline_rl/recap",
        entries={
            RecipeMode.TRAIN: "examples/offline_rl/advantage_labeling/recap/train_value.py",
        },
        env_profile="embodied_sim",
        searchpath=("examples/offline_rl/config", "examples/embodiment/config"),
        inject_log_path=True,
    ),
    "offline_rl/steam": RunnerSpec(
        name="offline_rl/steam",
        entries={
            RecipeMode.TRAIN: "examples/offline_rl/advantage_labeling/steam/train_steam.py",
        },
        env_profile="embodied_sim",
        searchpath=("examples/offline_rl/config", "examples/embodiment/config"),
        inject_log_path=True,
    ),
    "diffusion": RunnerSpec(
        name="diffusion",
        entries={
            RecipeMode.TRAIN: "examples/embodiment/train_embodied_agent.py",
        },
        env_profile="diffusion",
        searchpath=("examples/diffusion/config",),
        inject_log_path=True,
    ),
    "reasoning": RunnerSpec(
        name="reasoning",
        entries={
            RecipeMode.TRAIN: "examples/reasoning/main_grpo.py",
        },
        env_profile="agent_reason",
        searchpath=(),
        inject_log_path=False,
    ),
    "reward": RunnerSpec(
        name="reward",
        entries={
            RecipeMode.TRAIN: "examples/reward/train_reward_model.py",
            RecipeMode.EVAL: "examples/reward/eval_realworld_teleop.py",
            RecipeMode.COLLECT: "examples/reward/realworld_collect_process_dataset.py",
        },
        env_profile="reward",
        searchpath=("examples/reward/config",),
        inject_log_path=True,
    ),
    "agent/searchr1": RunnerSpec(
        name="agent/searchr1",
        entries={
            RecipeMode.TRAIN: "examples/agent/searchr1/train.py",
            RecipeMode.EVAL: "examples/agent/searchr1/eval.py",
        },
        env_profile="agent_reason",
        searchpath=(),
        inject_log_path=False,
    ),
    "agent/wideseek_r1": RunnerSpec(
        name="agent/wideseek_r1",
        entries={
            RecipeMode.TRAIN: "examples/agent/wideseek_r1/train.py",
            RecipeMode.EVAL: "examples/agent/wideseek_r1/eval.py",
        },
        env_profile="agent_reason",
        searchpath=(),
        inject_log_path=False,
    ),
    "agent/rstar2": RunnerSpec(
        name="agent/rstar2",
        entries={
            RecipeMode.TRAIN: "examples/agent/rstar2/main_rstar2.py",
        },
        env_profile="agent_reason",
        searchpath=(),
        inject_log_path=False,
    ),
    "agent/coding_online_rl": RunnerSpec(
        name="agent/coding_online_rl",
        entries={
            RecipeMode.TRAIN: "examples/agent/coding_online_rl/main_coding_online_rl.py",
        },
        env_profile="agent_reason",
        searchpath=(),
        inject_log_path=False,
    ),
    "agent/coding_online_rl_llm_judge": RunnerSpec(
        name="agent/coding_online_rl_llm_judge",
        entries={
            RecipeMode.TRAIN: "examples/agent/coding_online_rl/main_coding_rl_llm_judge.py",
        },
        env_profile="agent_reason",
        searchpath=(),
        inject_log_path=False,
    ),
    "agent/calc_x": RunnerSpec(
        name="agent/calc_x",
        entries={
            RecipeMode.TRAIN: "examples/agent/agentlightning/calc_x/main.py",
        },
        env_profile="agent_reason",
        searchpath=(),
        inject_log_path=False,
    ),
}


@dataclass(frozen=True)
class RecipeSpec:
    """Resolved launch target for a single Hydra configuration file."""

    name: str
    runner: str
    mode: RecipeMode
    config_file: Path
    config_dir: Path
    entry_script: Path
    scope: str = ""
    env_profile: str = "embodied_sim"
    inject_log_path: bool = True
    searchpath: tuple[Path, ...] = ()
    is_external: bool = False

    @property
    def qualified_name(self) -> str:
        """Return ``scope/name`` when scoped to a directory, otherwise ``name``."""
        return f"{self.scope}/{self.name}" if self.scope else self.name


class RecipeCatalog:
    """Discovers, filters, inspects, and resolves runnable RLinf recipes."""

    SUPPORTED_RUNNERS: tuple[str, ...] = tuple(RUNNER_SPECS)
    RUNNER_GROUPS: frozenset[str] = frozenset(
        name.split("/", 1)[0] for name in RUNNER_SPECS
    )

    FEATURED_RECIPES: tuple[tuple[str, RecipeMode, str], ...] = (
        ("embodied", RecipeMode.TRAIN, "maniskill_ppo_mlp"),
        ("embodied", RecipeMode.TRAIN, "maniskill_ppo_openvla_quickstart"),
        ("embodied", RecipeMode.TRAIN, "maniskill_ppo_openvlaoft_quickstart"),
        ("embodied", RecipeMode.TRAIN, "libero_spatial_ppo_openpi_pi05"),
        ("embodied", RecipeMode.TRAIN, "robotwin_adjust_bottle_ppo_openpi_pi05"),
        ("embodied/async", RecipeMode.TRAIN, "realworld_charger_sac_cnn_async"),
        ("embodied", RecipeMode.EVAL, "libero_spatial_openpi_pi05_eval"),
        ("embodied", RecipeMode.COLLECT, "realworld_collect_data"),
        ("sft/vla", RecipeMode.TRAIN, "libero_sft_openpi"),
        ("offline_rl/embodied", RecipeMode.TRAIN, "d4rl_iql_mujoco"),
        ("diffusion", RecipeMode.TRAIN, "sd3_nft_ocr"),
        ("reasoning", RecipeMode.TRAIN, "qwen2.5-1.5b-grpo-megatron"),
        ("agent/searchr1", RecipeMode.TRAIN, "train_qwen2.5"),
        ("agent/wideseek_r1", RecipeMode.TRAIN, "train_qwen3_hybrid"),
        ("reward", RecipeMode.TRAIN, "reward_training"),
    )

    _OC_ENV_RE = re.compile(r"\$\{oc\.env:([A-Za-z_][A-Za-z0-9_]*)(,[^}]*)?\}")
    _ENV_TYPE_REAL_RE = re.compile(
        r"^\s*env_type\s*:\s*['\"]?real['\"]?\s*(?:#.*)?$",
        re.MULTILINE,
    )
    _ENV_DEFAULT_RE = re.compile(r"\benv/([A-Za-z0-9_./-]+)")
    _EVAL_TOKEN_RE = re.compile(r"(?:^|[_-])eval(?:$|[_-])")
    _NO_EVAL_TOKEN_RE = re.compile(r"no[_-]eval")

    _AUTO_MANAGED_ENV_VARS: frozenset[str] = frozenset(
        {
            "REPO_PATH",
            "EMBODIED_PATH",
            "EVALUATIONS_PATH",
            "DIFFUSION_PATH",
            "REWARD_PATH",
            "VLM_PATH",
        }
    )

    _SCOPE_ALIASES: dict[str, str] = {
        "wideseek": "wideseek_r1",
        "agentlightning": "calc_x",
        "mani-ood": "maniskill",
    }

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root

    @classmethod
    def from_env(cls, start: Path | None = None) -> RecipeCatalog:
        """Build a catalog rooted at the discovered RLinf checkout."""
        return cls(cls.find_repo_root(start))

    @staticmethod
    def find_repo_root(start: Path | None = None) -> Path:
        """Locate the RLinf checkout root containing ``examples/`` and ``rlinf/``."""
        candidates: list[Path] = []
        if start is not None:
            resolved = start.resolve()
            candidates.append(resolved)
            candidates.extend(resolved.parents)
        else:
            for env_key in ("RLINF_REPO_PATH", "REPO_PATH"):
                env_root = os.environ.get(env_key)
                if env_root:
                    candidates.append(Path(env_root).expanduser().resolve())
            cwd = Path.cwd().resolve()
            candidates.append(cwd)
            candidates.extend(cwd.parents)
            candidates.append(Path(__file__).resolve().parents[2])

        seen: set[Path] = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            if (candidate / "examples").is_dir() and (candidate / "rlinf").is_dir():
                return candidate

        searched = ", ".join(str(p) for p in candidates[:4])
        raise FileNotFoundError(
            "Could not locate an RLinf repository root containing 'examples/' and "
            f"'rlinf/'. Searched: {searched}. Set RLINF_REPO_PATH / REPO_PATH or "
            "run inside an RLinf checkout."
        )

    @classmethod
    def runner_matches(cls, spec_runner: str, filter_runner: str) -> bool:
        """Return True if ``spec_runner`` equals or belongs to ``filter_runner``."""
        return spec_runner == filter_runner or spec_runner.startswith(
            f"{filter_runner}/"
        )

    @classmethod
    def validate_runner_filter(cls, runner: str) -> str:
        """Validate a ``--runner`` filter (exact runner or top-level runner group)."""
        normalized = runner.strip()
        if normalized in RUNNER_SPECS or normalized in cls.RUNNER_GROUPS:
            return normalized
        valid = sorted(set(RUNNER_SPECS) | cls.RUNNER_GROUPS)
        close = difflib.get_close_matches(normalized, valid, n=4, cutoff=0.45)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ValueError(
            f"Unknown runner '{runner}'.{hint} "
            f"Supported runners: {', '.join(cls.SUPPORTED_RUNNERS)}."
        )

    @classmethod
    def validate_concrete_runner(cls, runner: str) -> RunnerSpec:
        """Resolve an exact runner name to its :class:`RunnerSpec`."""
        normalized = runner.strip()
        spec = RUNNER_SPECS.get(normalized)
        if spec is not None:
            return spec
        variants = [
            name for name in cls.SUPPORTED_RUNNERS if name.startswith(f"{normalized}/")
        ]
        if variants:
            raise ValueError(
                f"Runner '{runner}' requires a specific variant: {', '.join(variants)}."
            )
        close = difflib.get_close_matches(
            normalized, cls.SUPPORTED_RUNNERS, n=4, cutoff=0.45
        )
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ValueError(
            f"Unknown runner '{runner}'.{hint} "
            f"Supported runners: {', '.join(cls.SUPPORTED_RUNNERS)}."
        )

    @staticmethod
    def _strip_yaml_suffix(name: str) -> str:
        if name.endswith(".yaml"):
            return name[:-5]
        if name.endswith(".yml"):
            return name[:-4]
        return name

    @staticmethod
    def _read_yaml_dict(yaml_path: Path) -> dict[str, Any]:
        try:
            import yaml
        except ImportError:
            return {}
        try:
            parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return {}
        return parsed if isinstance(parsed, dict) else {}

    @staticmethod
    def _read_runner_type_from_text(text: str) -> str | None:
        """Stdlib fallback for reading ``runner.type`` when PyYAML is unavailable."""
        in_runner = False
        runner_indent = -1
        child_indent: int | None = None
        for raw in text.splitlines():
            code = raw.split("#", 1)[0].rstrip()
            if not code.strip():
                continue
            indent = len(code) - len(code.lstrip(" "))
            stripped = code.strip()
            if not in_runner:
                if indent == 0 and re.match(r"^runner\s*:\s*$", stripped):
                    in_runner = True
                    runner_indent = indent
                    child_indent = None
                continue
            if indent <= runner_indent:
                in_runner = False
                child_indent = None
                if indent == 0 and re.match(r"^runner\s*:\s*$", stripped):
                    in_runner = True
                    runner_indent = indent
                continue
            if child_indent is None:
                child_indent = indent
            if indent == child_indent:
                match = re.match(r"^type\s*:\s*['\"]?([^'\"\s]+)['\"]?$", stripped)
                if match:
                    return match.group(1)
        return None

    @classmethod
    def read_yaml_runner_type(
        cls,
        yaml_path: Path,
        *,
        _seen: set[Path] | None = None,
    ) -> str | None:
        """Read explicit ``runner.type`` from ``yaml_path`` (or its local ``defaults``)."""
        resolved = yaml_path.resolve()
        seen = set() if _seen is None else _seen
        if resolved in seen or not resolved.is_file():
            return None
        seen.add(resolved)

        parsed = cls._read_yaml_dict(resolved)
        if parsed:
            runner_cfg = parsed.get("runner")
            if isinstance(runner_cfg, dict):
                raw_type = runner_cfg.get("type")
                if isinstance(raw_type, str) and raw_type.strip():
                    return raw_type.strip()
            for default_file in cls._collect_default_yaml_files(
                resolved, [resolved.parent]
            ):
                nested = cls.read_yaml_runner_type(default_file, _seen=seen)
                if nested:
                    return nested
            return None

        try:
            text = resolved.read_text(encoding="utf-8")
        except OSError:
            return None
        return cls._read_runner_type_from_text(text)

    @staticmethod
    def _yaml_declares_searchpath(parsed: dict[str, Any]) -> bool:
        hydra_cfg = parsed.get("hydra")
        return isinstance(hydra_cfg, dict) and bool(hydra_cfg.get("searchpath"))

    @classmethod
    def _is_eval_stem(cls, stem: str) -> bool:
        lower = stem.lower()
        return bool(
            cls._EVAL_TOKEN_RE.search(lower) and not cls._NO_EVAL_TOKEN_RE.search(lower)
        )

    @staticmethod
    def _iter_yaml_files(directory: Path) -> list[Path]:
        if not directory.is_dir():
            return []
        return sorted(
            p
            for p in directory.iterdir()
            if p.is_file()
            and p.suffix in {".yaml", ".yml"}
            and not p.stem.startswith("base_")
            and p.stem != "tp_comm_overlap_cfg"
        )

    @classmethod
    def _is_real_env_config(cls, cfg_file: Path, search_dirs: list[Path]) -> bool:
        try:
            text = cfg_file.read_text(encoding="utf-8")
        except OSError:
            return False
        if cls._ENV_TYPE_REAL_RE.search(text):
            return True
        for raw_name in cls._ENV_DEFAULT_RE.findall(text):
            rel = raw_name.split("@", 1)[0].strip()
            rel_file = rel if rel.endswith((".yaml", ".yml")) else f"{rel}.yaml"
            for base_dir in search_dirs:
                cand = base_dir / "env" / rel_file
                if cand.is_file():
                    try:
                        if cls._ENV_TYPE_REAL_RE.search(
                            cand.read_text(encoding="utf-8")
                        ):
                            return True
                    except OSError:
                        pass
                    break
        return False

    @staticmethod
    def _is_eval_only_embodied_yaml(parsed: dict[str, Any]) -> bool:
        if not parsed or "actor" in parsed:
            return False
        env_cfg = parsed.get("env")
        has_eval_env = (
            isinstance(env_cfg, dict) and "eval" in env_cfg and "train" not in env_cfg
        )
        has_rollout = isinstance(parsed.get("rollout"), dict)
        raw_defaults = parsed.get("defaults")
        if isinstance(raw_defaults, list):
            default_strs = [str(d) for d in raw_defaults]
            has_eval_env = has_eval_env or (
                any("@env.eval" in d for d in default_strs)
                and not any("@env.train" in d for d in default_strs)
            )
            has_rollout = has_rollout or any("@rollout." in d for d in default_strs)
            if any("@actor." in d for d in default_strs):
                return False
        return has_eval_env and has_rollout

    @classmethod
    def _is_eval_only_embodied_config(cls, cfg_file: Path) -> bool:
        if cls._is_eval_stem(cfg_file.stem):
            return True
        return cls._is_eval_only_embodied_yaml(cls._read_yaml_dict(cfg_file))

    @classmethod
    def _is_rua_embodied_config(
        cls,
        cfg_file: Path,
        *,
        _seen: set[Path] | None = None,
    ) -> bool:
        """Return True if ``cfg_file`` (or its local ``defaults``) configures RUA."""
        resolved = cfg_file.resolve()
        seen = set() if _seen is None else _seen
        if resolved in seen or not resolved.is_file():
            return False
        seen.add(resolved)

        parsed = cls._read_yaml_dict(resolved)
        if parsed:
            agentloop_cfg = parsed.get("agentloop")
            if isinstance(agentloop_cfg, dict) and (
                str(agentloop_cfg.get("task_name") or "").strip().lower() == "rua"
            ):
                return True
            reward_cfg = parsed.get("reward")
            if isinstance(reward_cfg, dict) and (
                str(reward_cfg.get("reward_type") or "").strip().lower() == "rua"
            ):
                return True
            for default_file in cls._collect_default_yaml_files(
                resolved, [resolved.parent]
            ):
                if cls._is_rua_embodied_config(default_file, _seen=seen):
                    return True
            return False

        try:
            text = resolved.read_text(encoding="utf-8")
        except OSError:
            return False
        return bool(
            re.search(
                r"^\s*(?:task_name|reward_type)\s*:\s*['\"]?rua['\"]?\s*(?:#.*)?$",
                text,
                re.MULTILINE,
            )
        )

    def _classify_embodied_config(self, cfg_file: Path) -> RecipeSpec:
        stem = cfg_file.stem
        lower = stem.lower()
        is_realworld = self._is_real_env_config(
            cfg_file, [cfg_file.parent, self.repo_root / "examples/embodiment/config"]
        )
        env_profile = "embodied_real" if is_realworld else "embodied_sim"

        if "collect" in lower:
            if "collect_dataset" in lower:
                return RecipeSpec(
                    name=stem,
                    runner="reward",
                    mode=RecipeMode.COLLECT,
                    config_file=cfg_file,
                    config_dir=cfg_file.parent,
                    entry_script=self.repo_root
                    / RUNNER_SPECS["reward"].entries[RecipeMode.COLLECT],
                    env_profile="reward",
                    inject_log_path=True,
                )
            if "collect_data" in lower or is_realworld:
                entry = self.repo_root / "examples/embodiment/collect_real_data.py"
                env_profile = "embodied_real"
            else:
                entry = self.repo_root / "examples/embodiment/train_embodied_agent.py"
            return RecipeSpec(
                name=stem,
                runner="embodied",
                mode=RecipeMode.COLLECT,
                config_file=cfg_file,
                config_dir=cfg_file.parent,
                entry_script=entry,
                env_profile=env_profile,
                inject_log_path=True,
            )

        if "d4rl" in lower or "offline" in lower:
            return RecipeSpec(
                name=stem,
                runner="offline_rl/embodied",
                mode=RecipeMode.TRAIN,
                config_file=cfg_file,
                config_dir=cfg_file.parent,
                entry_script=self.repo_root
                / RUNNER_SPECS["offline_rl/embodied"].entries[RecipeMode.TRAIN],
                env_profile=env_profile,
                inject_log_path=True,
            )

        if self._is_eval_only_embodied_config(cfg_file):
            return RecipeSpec(
                name=stem,
                runner="embodied",
                mode=RecipeMode.EVAL,
                config_file=cfg_file,
                config_dir=cfg_file.parent,
                entry_script=self.repo_root
                / RUNNER_SPECS["embodied"].entries[RecipeMode.EVAL],
                env_profile=env_profile,
                inject_log_path=True,
            )

        if self._is_rua_embodied_config(cfg_file):
            return RecipeSpec(
                name=stem,
                runner="embodied/rua",
                mode=RecipeMode.TRAIN,
                config_file=cfg_file,
                config_dir=cfg_file.parent,
                entry_script=self.repo_root
                / RUNNER_SPECS["embodied/rua"].entries[RecipeMode.TRAIN],
                env_profile=env_profile,
                inject_log_path=True,
            )

        if "async" in lower:
            return RecipeSpec(
                name=stem,
                runner="embodied/async",
                mode=RecipeMode.TRAIN,
                config_file=cfg_file,
                config_dir=cfg_file.parent,
                entry_script=self.repo_root
                / RUNNER_SPECS["embodied/async"].entries[RecipeMode.TRAIN],
                env_profile=env_profile,
                inject_log_path=True,
            )

        return RecipeSpec(
            name=stem,
            runner="embodied",
            mode=RecipeMode.TRAIN,
            config_file=cfg_file,
            config_dir=cfg_file.parent,
            entry_script=self.repo_root
            / RUNNER_SPECS["embodied"].entries[RecipeMode.TRAIN],
            env_profile=env_profile,
            inject_log_path=True,
        )

    def _discover_agent_specs(self) -> list[RecipeSpec]:
        agent_sources: tuple[
            tuple[str, str, Callable[[str], tuple[str, RecipeMode]]], ...
        ] = (
            (
                "searchr1",
                "examples/agent/searchr1/config",
                lambda s: (
                    "agent/searchr1",
                    RecipeMode.EVAL if self._is_eval_stem(s) else RecipeMode.TRAIN,
                ),
            ),
            (
                "wideseek_r1",
                "examples/agent/wideseek_r1/config",
                lambda s: (
                    "agent/wideseek_r1",
                    RecipeMode.EVAL if self._is_eval_stem(s) else RecipeMode.TRAIN,
                ),
            ),
            (
                "rstar2",
                "examples/agent/rstar2/config",
                lambda _s: ("agent/rstar2", RecipeMode.TRAIN),
            ),
            (
                "coding_online_rl",
                "examples/agent/coding_online_rl/config",
                lambda s: (
                    (
                        "agent/coding_online_rl_llm_judge"
                        if "llm_judge" in s.lower()
                        else "agent/coding_online_rl"
                    ),
                    RecipeMode.TRAIN,
                ),
            ),
            (
                "calc_x",
                "examples/agent/agentlightning/calc_x/config",
                lambda _s: ("agent/calc_x", RecipeMode.TRAIN),
            ),
        )
        specs: list[RecipeSpec] = []
        for scope, config_rel, classify in agent_sources:
            cfg_dir = self.repo_root / config_rel
            for cfg_file in self._iter_yaml_files(cfg_dir):
                runner_name, mode = classify(cfg_file.stem)
                r_spec = RUNNER_SPECS[runner_name]
                specs.append(
                    RecipeSpec(
                        name=cfg_file.stem,
                        runner=runner_name,
                        mode=mode,
                        config_file=cfg_file,
                        config_dir=cfg_dir,
                        entry_script=self.repo_root / r_spec.entries[mode],
                        scope=scope,
                        env_profile=r_spec.env_profile,
                        inject_log_path=r_spec.inject_log_path,
                    )
                )
        return specs

    def _discover_offline_specs(self) -> list[RecipeSpec]:
        offline_dir = self.repo_root / "examples/offline_rl/config"
        matchers: tuple[tuple[Callable[[str], bool], str], ...] = (
            (lambda s: s.startswith("cfg_rl"), "offline_rl/cfg_rl"),
            (lambda s: "recap_value" in s, "offline_rl/recap"),
            (lambda s: "steam_value" in s, "offline_rl/steam"),
        )
        specs: list[RecipeSpec] = []
        for cfg_file in self._iter_yaml_files(offline_dir):
            lower = cfg_file.stem.lower()
            runner_name = next((name for pred, name in matchers if pred(lower)), None)
            if runner_name is None:
                continue
            r_spec = RUNNER_SPECS[runner_name]
            specs.append(
                RecipeSpec(
                    name=cfg_file.stem,
                    runner=runner_name,
                    mode=RecipeMode.TRAIN,
                    config_file=cfg_file,
                    config_dir=offline_dir,
                    entry_script=self.repo_root / r_spec.entries[RecipeMode.TRAIN],
                    env_profile=r_spec.env_profile,
                    inject_log_path=r_spec.inject_log_path,
                )
            )
        return specs

    def discover(self) -> list[RecipeSpec]:
        """Discover all runnable recipe YAML configs across the checkout."""
        specs: list[RecipeSpec] = []

        for cfg_file in self._iter_yaml_files(
            self.repo_root / "examples/embodiment/config"
        ):
            specs.append(self._classify_embodied_config(cfg_file))

        eval_root = self.repo_root / "evaluations"
        if eval_root.is_dir():
            for bench_dir in sorted(p for p in eval_root.iterdir() if p.is_dir()):
                benchmark = bench_dir.name
                env_profile = (
                    "embodied_real" if benchmark == "realworld" else "embodied_sim"
                )
                for cfg_file in self._iter_yaml_files(bench_dir):
                    specs.append(
                        RecipeSpec(
                            name=cfg_file.stem,
                            runner="embodied",
                            mode=RecipeMode.EVAL,
                            config_file=cfg_file,
                            config_dir=bench_dir,
                            entry_script=self.repo_root
                            / RUNNER_SPECS["embodied"].entries[RecipeMode.EVAL],
                            scope=benchmark,
                            env_profile=env_profile,
                            inject_log_path=True,
                        )
                    )

        sft_dir = self.repo_root / "examples/sft/config"
        for cfg_file in self._iter_yaml_files(sft_dir):
            runner_name = "sft/vlm" if "vlm" in cfg_file.stem.lower() else "sft/vla"
            r_spec = RUNNER_SPECS[runner_name]
            specs.append(
                RecipeSpec(
                    name=cfg_file.stem,
                    runner=runner_name,
                    mode=RecipeMode.TRAIN,
                    config_file=cfg_file,
                    config_dir=sft_dir,
                    entry_script=self.repo_root / r_spec.entries[RecipeMode.TRAIN],
                    env_profile=r_spec.env_profile,
                    inject_log_path=r_spec.inject_log_path,
                )
            )

        specs.extend(self._discover_offline_specs())

        diffusion_dir = self.repo_root / "examples/diffusion/config"
        diff_spec = RUNNER_SPECS["diffusion"]
        for cfg_file in self._iter_yaml_files(diffusion_dir):
            specs.append(
                RecipeSpec(
                    name=cfg_file.stem,
                    runner="diffusion",
                    mode=RecipeMode.TRAIN,
                    config_file=cfg_file,
                    config_dir=diffusion_dir,
                    entry_script=self.repo_root / diff_spec.entries[RecipeMode.TRAIN],
                    env_profile=diff_spec.env_profile,
                    inject_log_path=diff_spec.inject_log_path,
                )
            )

        reason_spec = RUNNER_SPECS["reasoning"]
        for scope in ("math", "vqa"):
            reason_dir = self.repo_root / "examples/reasoning/config" / scope
            for cfg_file in self._iter_yaml_files(reason_dir):
                specs.append(
                    RecipeSpec(
                        name=cfg_file.stem,
                        runner="reasoning",
                        mode=RecipeMode.TRAIN,
                        config_file=cfg_file,
                        config_dir=reason_dir,
                        entry_script=self.repo_root
                        / reason_spec.entries[RecipeMode.TRAIN],
                        scope=scope,
                        env_profile=reason_spec.env_profile,
                        inject_log_path=reason_spec.inject_log_path,
                    )
                )

        specs.extend(self._discover_agent_specs())

        reward_dir = self.repo_root / "examples/reward/config"
        reward_spec = RUNNER_SPECS["reward"]
        for cfg_file in self._iter_yaml_files(reward_dir):
            lower = cfg_file.stem.lower()
            if "teleop" in lower:
                reward_mode = RecipeMode.EVAL
            elif "collect" in lower:
                reward_mode = RecipeMode.COLLECT
            else:
                reward_mode = RecipeMode.TRAIN
            specs.append(
                RecipeSpec(
                    name=cfg_file.stem,
                    runner="reward",
                    mode=reward_mode,
                    config_file=cfg_file,
                    config_dir=reward_dir,
                    entry_script=self.repo_root / reward_spec.entries[reward_mode],
                    env_profile=reward_spec.env_profile,
                    inject_log_path=reward_spec.inject_log_path,
                )
            )

        return sorted(
            specs,
            key=lambda s: (s.runner, s.mode.value, s.scope, s.name),
        )

    @classmethod
    def filter_recipes(
        cls,
        recipes: list[RecipeSpec],
        *,
        featured_only: bool = False,
        runner: str | None = None,
        mode: RecipeMode | None = None,
        env: str | None = None,
        model: str | None = None,
        search: str | None = None,
    ) -> list[RecipeSpec]:
        """Filter discovered recipes by curated set, runner, mode, or tokens."""
        filtered = recipes
        if runner is not None:
            valid_runner = cls.validate_runner_filter(runner)
            filtered = [
                r for r in filtered if cls.runner_matches(r.runner, valid_runner)
            ]
        if mode is not None:
            filtered = [r for r in filtered if r.mode == mode]
        if env:
            token = env.lower()
            filtered = [
                r
                for r in filtered
                if token in r.name.lower() or token in r.scope.lower()
            ]
        if model:
            token = model.lower()
            filtered = [r for r in filtered if token in r.name.lower()]
        if search:
            tokens = [t for t in search.lower().split() if t]
            filtered = [
                r
                for r in filtered
                if all(
                    token in r.name.lower()
                    or token in r.scope.lower()
                    or token in r.runner.lower()
                    or token in r.mode.value
                    for token in tokens
                )
            ]
        if featured_only:
            order = {key: idx for idx, key in enumerate(cls.FEATURED_RECIPES)}
            featured = [r for r in filtered if (r.runner, r.mode, r.name) in order]
            featured.sort(key=lambda r: order[(r.runner, r.mode, r.name)])
            return featured
        return filtered

    @classmethod
    def _collect_default_yaml_files(
        cls, yaml_path: Path, search_dirs: list[Path]
    ) -> list[Path]:
        parsed = cls._read_yaml_dict(yaml_path)
        raw_defaults = parsed.get("defaults")
        if not isinstance(raw_defaults, list):
            return []

        found: list[Path] = []
        seen: set[Path] = set()
        for item in raw_defaults:
            rel_candidates: list[str] = []
            if isinstance(item, str):
                if item.startswith("override ") or item == "_self_":
                    continue
                rel_candidates.append(item.split("@", 1)[0].strip())
            elif isinstance(item, dict):
                for key, val in item.items():
                    key_str = str(key).split("@", 1)[0].strip()
                    if key_str.startswith("override ") or not isinstance(val, str):
                        continue
                    rel_candidates.append(f"{key_str}/{val}")

            for rel in rel_candidates:
                rel_path = rel if rel.endswith((".yaml", ".yml")) else f"{rel}.yaml"
                for base_dir in search_dirs:
                    candidate = (base_dir / rel_path).resolve()
                    if candidate.is_file() and candidate not in seen:
                        seen.add(candidate)
                        found.append(candidate)
                        break
        return found

    @classmethod
    def extract_required_env_vars(
        cls,
        yaml_path: Path,
        search_dirs: list[Path] | None = None,
    ) -> tuple[list[str], list[str]]:
        """Return ``(searchpath_vars, body_vars)`` referenced via ``${oc.env:VAR}``."""
        try:
            raw = yaml_path.read_text(encoding="utf-8")
        except OSError:
            return [], []

        parsed = cls._read_yaml_dict(yaml_path)
        searchpath_vars: set[str] = set()
        hydra_cfg = parsed.get("hydra")
        if isinstance(hydra_cfg, dict):
            sp = hydra_cfg.get("searchpath")
            if isinstance(sp, list):
                for entry in sp:
                    if isinstance(entry, str):
                        for match in cls._OC_ENV_RE.finditer(entry):
                            if match.group(2) is None:
                                searchpath_vars.add(match.group(1))

        body_vars: set[str] = set()
        files_to_scan = [yaml_path]
        if search_dirs:
            files_to_scan.extend(
                cls._collect_default_yaml_files(yaml_path, search_dirs)
            )

        for cfg_file in files_to_scan:
            try:
                content = (
                    raw
                    if cfg_file == yaml_path
                    else cfg_file.read_text(encoding="utf-8")
                )
            except OSError:
                continue
            for line in content.splitlines():
                code_part = line.split("#", 1)[0]
                for match in cls._OC_ENV_RE.finditer(code_part):
                    if match.group(2) is None and match.group(1) not in searchpath_vars:
                        body_vars.add(match.group(1))

        return sorted(searchpath_vars), sorted(body_vars)

    def _runner_search_dirs(self, spec: RecipeSpec) -> list[Path]:
        dirs = [spec.config_dir, *spec.searchpath]
        r_spec = RUNNER_SPECS.get(spec.runner)
        if r_spec is not None:
            dirs.extend(self.repo_root / p for p in r_spec.searchpath)
        return dirs

    def extract_component_placement(self, spec: RecipeSpec) -> dict[str, Any] | None:
        """Resolve ``cluster.component_placement`` for ``spec`` walking ``defaults:``."""
        search_dirs = [
            *self._runner_search_dirs(spec),
            self.repo_root / "examples/embodiment/config",
        ]
        return self._extract_placement_from_yaml(
            spec.config_file, search_dirs, seen=set()
        )

    @classmethod
    def _extract_placement_from_yaml(
        cls,
        yaml_path: Path,
        search_dirs: list[Path],
        *,
        seen: set[Path],
    ) -> dict[str, Any] | None:
        resolved = yaml_path.resolve()
        if resolved in seen or not resolved.is_file():
            return None
        seen.add(resolved)

        parsed = cls._read_yaml_dict(resolved)
        if not parsed:
            return None

        cluster = parsed.get("cluster")
        if isinstance(cluster, dict) and isinstance(
            cluster.get("component_placement"), dict
        ):
            return dict(cluster["component_placement"])

        raw_defaults = parsed.get("defaults")
        if not isinstance(raw_defaults, list):
            return None

        for item in reversed(raw_defaults):
            candidates: list[tuple[str, str | None]] = []
            if isinstance(item, str):
                if item.startswith("override ") or item == "_self_":
                    continue
                if "@" in item:
                    rel_part, pkg_part = item.split("@", 1)
                    candidates.append((rel_part.strip().lstrip("/"), pkg_part.strip()))
                else:
                    candidates.append((item.strip().lstrip("/"), None))
            elif isinstance(item, dict):
                for key, val in item.items():
                    key_str = str(key).strip()
                    if key_str.startswith("override ") or not isinstance(val, str):
                        continue
                    if "@" in key_str:
                        k_rel, pkg_part = key_str.split("@", 1)
                        pkg: str | None = pkg_part.strip()
                    else:
                        k_rel, pkg = key_str, None
                    candidates.append(
                        (f"{k_rel.strip().lstrip('/')}/{val.strip()}", pkg)
                    )

            for rel, target_pkg in candidates:
                rel_file = rel if rel.endswith((".yaml", ".yml")) else f"{rel}.yaml"
                for base_dir in search_dirs:
                    cand = (base_dir / rel_file).resolve()
                    if not cand.is_file():
                        continue
                    if target_pkg == "cluster":
                        pkg_parsed = cls._read_yaml_dict(cand)
                        if isinstance(pkg_parsed.get("component_placement"), dict):
                            return dict(pkg_parsed["component_placement"])
                    nested = cls._extract_placement_from_yaml(
                        cand, search_dirs, seen=seen
                    )
                    if nested is not None:
                        return nested
                    break
        return None

    def inspect(self, spec: RecipeSpec) -> dict[str, Any]:
        """Extract metadata summary for ``rlinf show``."""
        parsed = self._read_yaml_dict(spec.config_file)
        search_dirs = self._runner_search_dirs(spec)
        searchpath_vars, body_vars = self.extract_required_env_vars(
            spec.config_file, search_dirs=search_dirs
        )
        user_env_vars = sorted(
            (set(searchpath_vars) | set(body_vars)) - self._AUTO_MANAGED_ENV_VARS
        )

        def _rel(path: Path) -> str:
            try:
                return str(path.resolve().relative_to(self.repo_root.resolve()))
            except ValueError:
                return str(path)

        defaults_list: list[str] = []
        raw_defaults = parsed.get("defaults")
        if isinstance(raw_defaults, list):
            for item in raw_defaults:
                if (
                    isinstance(item, str)
                    and not item.startswith("override ")
                    and item != "_self_"
                ):
                    defaults_list.append(item)
                elif isinstance(item, dict):
                    for k, v in item.items():
                        if not str(k).startswith("override "):
                            defaults_list.append(f"{k}: {v}")

        cluster = (
            parsed.get("cluster") if isinstance(parsed.get("cluster"), dict) else {}
        )
        runner = parsed.get("runner") if isinstance(parsed.get("runner"), dict) else {}
        actor = parsed.get("actor") if isinstance(parsed.get("actor"), dict) else {}
        actor_model = actor.get("model") if isinstance(actor.get("model"), dict) else {}
        rollout = (
            parsed.get("rollout") if isinstance(parsed.get("rollout"), dict) else {}
        )
        rollout_model = (
            rollout.get("model") if isinstance(rollout.get("model"), dict) else {}
        )

        model_path = actor_model.get("model_path") or rollout_model.get("model_path")
        component_placement = cluster.get("component_placement")
        if component_placement is None:
            component_placement = self.extract_component_placement(spec)

        rel_cfg = _rel(spec.config_file)
        launch_target = rel_cfg if spec.is_external else spec.qualified_name
        runner_flag = ""
        if (
            spec.is_external
            and self.read_yaml_runner_type(spec.config_file) != spec.runner
        ):
            runner_flag = f"--runner {spec.runner} "
        return {
            "name": spec.name,
            "qualified_name": spec.qualified_name,
            "runner": spec.runner,
            "mode": spec.mode.value,
            "config_file": rel_cfg,
            "entry_script": _rel(spec.entry_script),
            "defaults": defaults_list,
            "num_nodes": cluster.get("num_nodes"),
            "component_placement": component_placement,
            "task_type": runner.get("task_type"),
            "max_epochs": runner.get("max_epochs"),
            "max_steps": runner.get("max_steps"),
            "model_path": model_path,
            "required_env_vars": user_env_vars,
            "launch_command": f"rlinf {spec.mode.value} {runner_flag}{launch_target}",
        }

    def _build_external_spec(
        self,
        yaml_path: Path,
        mode: RecipeMode,
        runner: str | None,
        use_async: bool,
    ) -> RecipeSpec:
        declared_runner = runner or self.read_yaml_runner_type(yaml_path)
        if not declared_runner:
            supported = ", ".join(self.SUPPORTED_RUNNERS)
            raise ValueError(
                f"Cannot determine runner for '{yaml_path}': set 'runner.type' in the "
                f"YAML or pass '--runner <name>'. Supported runners: {supported}."
            )

        r_spec = self.validate_concrete_runner(declared_runner)
        if use_async:
            if r_spec.name == "embodied" and mode == RecipeMode.TRAIN:
                r_spec = RUNNER_SPECS["embodied/async"]
            elif r_spec.name != "embodied/async" or mode != RecipeMode.TRAIN:
                raise ValueError(
                    f"'--async' is only supported for 'embodied' training, not "
                    f"runner '{r_spec.name}' in '{mode.value}' mode."
                )

        if mode not in r_spec.entries:
            supported_modes = ", ".join(m.value for m in r_spec.entries)
            raise ValueError(
                f"Runner '{r_spec.name}' does not support '{mode.value}' mode for "
                f"'{yaml_path}' (supported modes: {supported_modes})."
            )

        parsed = self._read_yaml_dict(yaml_path)
        has_searchpath = self._yaml_declares_searchpath(parsed)
        yaml_dir = yaml_path.parent.resolve()
        searchpath = (
            ()
            if has_searchpath
            else tuple(
                self.repo_root / p
                for p in r_spec.searchpath
                if (self.repo_root / p).resolve() != yaml_dir
            )
        )

        env_profile = r_spec.env_profile
        if r_spec.name in ("embodied", "embodied/async"):
            embodied_cfg = self.repo_root / "examples/embodiment/config"
            if self._is_real_env_config(yaml_path, [yaml_path.parent, embodied_cfg]):
                env_profile = "embodied_real"

        return RecipeSpec(
            name=yaml_path.stem,
            runner=r_spec.name,
            mode=mode,
            config_file=yaml_path,
            config_dir=yaml_path.parent,
            entry_script=self.repo_root / r_spec.entries[mode],
            env_profile=env_profile,
            inject_log_path=False,
            searchpath=searchpath,
            is_external=True,
        )

    def _apply_mode_overrides(
        self,
        spec: RecipeSpec,
        mode: RecipeMode,
        use_async: bool,
    ) -> RecipeSpec:
        entry = spec.entry_script
        resolved_mode = spec.mode
        resolved_runner = spec.runner
        if (
            mode == RecipeMode.EVAL
            and spec.runner in ("embodied", "embodied/async")
            and spec.mode == RecipeMode.TRAIN
        ):
            entry = self.repo_root / RUNNER_SPECS["embodied"].entries[RecipeMode.EVAL]
            resolved_mode = RecipeMode.EVAL
            resolved_runner = "embodied"
        elif use_async:
            if (
                spec.runner in ("embodied", "embodied/async")
                and mode == RecipeMode.TRAIN
                and spec.mode == RecipeMode.TRAIN
            ):
                entry = (
                    self.repo_root
                    / RUNNER_SPECS["embodied/async"].entries[RecipeMode.TRAIN]
                )
                resolved_runner = "embodied/async"
            else:
                raise ValueError(
                    f"'--async' is only supported for 'embodied' training, not "
                    f"runner '{spec.runner}' in '{mode.value}' mode."
                )

        if resolved_mode != mode:
            raise ValueError(
                f"Recipe '{spec.qualified_name}' is a {spec.mode.value} recipe, not "
                f"{mode.value}. Did you mean 'rlinf {spec.mode.value} {spec.qualified_name}'?"
            )
        if (
            entry == spec.entry_script
            and resolved_mode == spec.mode
            and resolved_runner == spec.runner
        ):
            return spec
        return RecipeSpec(
            name=spec.name,
            runner=resolved_runner,
            mode=resolved_mode,
            config_file=spec.config_file,
            config_dir=spec.config_dir,
            entry_script=entry,
            scope=spec.scope,
            env_profile=spec.env_profile,
            inject_log_path=spec.inject_log_path,
            searchpath=spec.searchpath,
            is_external=spec.is_external,
        )

    def _is_in_catalog_tree(self, resolved_path: Path) -> bool:
        repo_resolved = self.repo_root.resolve()
        for sub in ("examples", "evaluations"):
            try:
                resolved_path.relative_to(repo_resolved / sub)
                return True
            except ValueError:
                continue
        return False

    def resolve(
        self,
        target: str,
        mode: RecipeMode,
        *,
        runner: str | None = None,
        benchmark: str | None = None,
        use_async: bool = False,
    ) -> RecipeSpec:
        """Resolve a recipe name or local YAML path to a concrete :class:`RecipeSpec`."""
        candidate_path = Path(target).expanduser()
        if candidate_path.is_file():
            resolved_path = candidate_path.resolve()
            if self._is_in_catalog_tree(resolved_path):
                for spec in self.discover():
                    if spec.config_file.resolve() == resolved_path:
                        if runner is None or spec.runner == runner.strip():
                            return self._apply_mode_overrides(spec, mode, use_async)
                        if (
                            runner.strip() == "embodied/async"
                            and spec.runner == "embodied"
                            and mode == RecipeMode.TRAIN
                        ):
                            return self._apply_mode_overrides(
                                spec, mode, use_async=True
                            )
                        break
            return self._build_external_spec(resolved_path, mode, runner, use_async)

        all_recipes = self.discover()

        if target.endswith((".yaml", ".yml")) and (
            os.sep in target or target.startswith(".")
        ):
            raise FileNotFoundError(
                f"Config file not found: '{target}'. Expected an existing YAML file "
                "or a recipe name from 'rlinf list'."
            )

        valid_runner = (
            self.validate_runner_filter(runner) if runner is not None else None
        )

        normalized = self._strip_yaml_suffix(target)
        lookup_scope = benchmark
        lookup_name = normalized
        if "/" in normalized:
            lookup_scope, lookup_name = normalized.split("/", 1)
        if lookup_scope is not None:
            lookup_scope = self._SCOPE_ALIASES.get(lookup_scope.lower(), lookup_scope)

        pool = [r for r in all_recipes if r.mode == mode]
        if valid_runner is not None:
            pool = [r for r in pool if self.runner_matches(r.runner, valid_runner)]
        if lookup_scope is not None:
            pool = [r for r in pool if r.scope == lookup_scope]

        matches = [r for r in pool if r.name == lookup_name]

        if (
            not matches
            and mode == RecipeMode.EVAL
            and valid_runner in (None, "embodied")
        ):
            embodied_pool = [
                r
                for r in all_recipes
                if r.runner in ("embodied", "embodied/async")
                and r.config_dir == self.repo_root / "examples/embodiment/config"
                and r.name == lookup_name
            ]
            if embodied_pool:
                base = embodied_pool[0]
                return RecipeSpec(
                    name=base.name,
                    runner="embodied",
                    mode=RecipeMode.EVAL,
                    config_file=base.config_file,
                    config_dir=base.config_dir,
                    entry_script=self.repo_root
                    / RUNNER_SPECS["embodied"].entries[RecipeMode.EVAL],
                    scope=lookup_scope or "",
                    env_profile=base.env_profile,
                    inject_log_path=True,
                )

        if (
            not matches
            and mode == RecipeMode.TRAIN
            and valid_runner == "embodied/async"
            and lookup_scope is None
        ):
            sync_matches = [
                r
                for r in all_recipes
                if r.mode == RecipeMode.TRAIN
                and r.runner == "embodied"
                and r.name == lookup_name
            ]
            if len(sync_matches) == 1:
                return self._apply_mode_overrides(sync_matches[0], mode, use_async=True)

        if len(matches) == 1:
            return self._apply_mode_overrides(matches[0], mode, use_async)

        if len(matches) > 1:
            commands = ", ".join(
                f"'rlinf {mode.value} --runner {m.runner} {m.qualified_name}'"
                for m in matches
            )
            raise ValueError(
                f"Ambiguous recipe '{target}' for mode '{mode.value}'. "
                f"Disambiguate with one of: {commands}."
            )

        same_mode_other_filter = [
            r for r in all_recipes if r.name == lookup_name and r.mode == mode
        ]
        if same_mode_other_filter:
            suggestions = ", ".join(
                f"'rlinf {m.mode.value} --runner {m.runner} {m.qualified_name}'"
                for m in same_mode_other_filter
            )
            raise ValueError(
                f"Recipe '{target}' does not match the requested filter. "
                f"Did you mean: {suggestions}?"
            )

        other_matches = [
            r for r in all_recipes if r.name == lookup_name and r.mode != mode
        ]
        if other_matches:
            suggestions = ", ".join(
                f"'rlinf {m.mode.value} {m.qualified_name}'" for m in other_matches
            )
            raise ValueError(
                f"Recipe '{target}' is not a {mode.value} recipe. "
                f"Did you mean: {suggestions}?"
            )

        mode_names = sorted({r.name for r in all_recipes if r.mode == mode})
        close = difflib.get_close_matches(lookup_name, mode_names, n=5, cutoff=0.5)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ValueError(
            f"Unknown {mode.value} recipe '{target}'.{hint} "
            "Run 'rlinf list --all' to inspect available recipes."
        )

    def resolve_any_mode(
        self,
        target: str,
        *,
        mode: RecipeMode | None = None,
        runner: str | None = None,
    ) -> RecipeSpec:
        """Resolve ``target`` across modes (used by ``rlinf show``)."""
        if mode is not None:
            return self.resolve(target, mode, runner=runner)

        candidate_path = Path(target).expanduser()
        if candidate_path.is_file():
            resolved_path = candidate_path.resolve()
            if runner is None and self._is_in_catalog_tree(resolved_path):
                for spec in self.discover():
                    if spec.config_file.resolve() == resolved_path:
                        return spec
            declared_runner = runner or self.read_yaml_runner_type(resolved_path)
            if not declared_runner:
                supported = ", ".join(self.SUPPORTED_RUNNERS)
                raise ValueError(
                    f"Cannot determine runner for '{resolved_path}': set 'runner.type' "
                    f"in the YAML or pass '--runner <name>'. Supported runners: {supported}."
                )
            r_spec = self.validate_concrete_runner(declared_runner)
            if len(r_spec.entries) == 1:
                inferred_mode = next(iter(r_spec.entries))
            else:
                parsed = self._read_yaml_dict(resolved_path)
                runner_cfg = parsed.get("runner") if isinstance(parsed, dict) else {}
                task_type = (
                    runner_cfg.get("task_type")
                    if isinstance(runner_cfg, dict)
                    else None
                )
                only_eval = (
                    runner_cfg.get("only_eval")
                    if isinstance(runner_cfg, dict)
                    else False
                )
                if RecipeMode.EVAL in r_spec.entries and (
                    task_type == "embodied_eval"
                    or only_eval is True
                    or (
                        r_spec.name == "embodied"
                        and self._is_eval_only_embodied_yaml(parsed)
                    )
                ):
                    inferred_mode = RecipeMode.EVAL
                else:
                    inferred_mode = RecipeMode.TRAIN
            return self._build_external_spec(
                resolved_path, inferred_mode, r_spec.name, use_async=False
            )

        all_recipes = self.discover()

        if target.endswith((".yaml", ".yml")) and (
            os.sep in target or target.startswith(".")
        ):
            raise FileNotFoundError(
                f"Config file not found: '{target}'. Expected an existing YAML file "
                "or a recipe name from 'rlinf list'."
            )

        valid_runner = (
            self.validate_runner_filter(runner) if runner is not None else None
        )

        normalized = self._strip_yaml_suffix(target)
        lookup_scope = None
        lookup_name = normalized
        if "/" in normalized:
            lookup_scope, lookup_name = normalized.split("/", 1)
        if lookup_scope is not None:
            lookup_scope = self._SCOPE_ALIASES.get(lookup_scope.lower(), lookup_scope)

        pool = all_recipes
        if valid_runner is not None:
            pool = [r for r in pool if self.runner_matches(r.runner, valid_runner)]
        if lookup_scope is not None:
            pool = [r for r in pool if r.scope == lookup_scope]

        matches = [r for r in pool if r.name == lookup_name]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            options = ", ".join(
                f"--mode {m.mode.value} --runner {m.runner} {m.qualified_name}"
                for m in matches
            )
            raise ValueError(
                f"Ambiguous recipe '{target}'. Disambiguate with: {options}."
            )

        all_names = sorted({r.name for r in all_recipes})
        close = difflib.get_close_matches(lookup_name, all_names, n=5, cutoff=0.5)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ValueError(
            f"Unknown recipe '{target}'.{hint} Run 'rlinf list --all' to view available recipes."
        )
