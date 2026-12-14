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

"""Recipe discovery, metadata inspection, and target resolution for ``rlinf``."""

from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable


class RecipeFamily(str, Enum):
    """Top-level task families shipped under ``examples/`` and ``evaluations/``."""

    EMBODIED = "embodied"
    SFT = "sft"
    OFFLINE_RL = "offline_rl"
    DIFFUSION = "diffusion"
    REASONING = "reasoning"
    AGENT = "agent"
    REWARD = "reward"


class RecipeMode(str, Enum):
    """Execution mode selected by the CLI subcommand."""

    TRAIN = "train"
    EVAL = "eval"
    COLLECT = "collect"


@dataclass(frozen=True)
class RecipeSpec:
    """Resolved launch target for a single Hydra configuration file."""

    name: str
    family: RecipeFamily
    mode: RecipeMode
    config_file: Path
    config_dir: Path
    entry_script: Path
    subgroup: str = ""
    env_profile: str = "embodied_sim"
    inject_log_path: bool = True
    searchpath: tuple[Path, ...] = ()
    is_external: bool = False

    @property
    def qualified_name(self) -> str:
        """Return ``subgroup/name`` when scoped to a subgroup, otherwise ``name``."""
        return f"{self.subgroup}/{self.name}" if self.subgroup else self.name


class RecipeCatalog:
    """Discovers, filters, inspects, and resolves runnable RLinf recipes."""

    FEATURED_RECIPES: tuple[tuple[RecipeFamily, RecipeMode, str], ...] = (
        (RecipeFamily.EMBODIED, RecipeMode.TRAIN, "maniskill_ppo_mlp"),
        (RecipeFamily.EMBODIED, RecipeMode.TRAIN, "maniskill_ppo_openvla_quickstart"),
        (
            RecipeFamily.EMBODIED,
            RecipeMode.TRAIN,
            "maniskill_ppo_openvlaoft_quickstart",
        ),
        (RecipeFamily.EMBODIED, RecipeMode.TRAIN, "libero_spatial_ppo_openpi_pi05"),
        (
            RecipeFamily.EMBODIED,
            RecipeMode.TRAIN,
            "robotwin_adjust_bottle_ppo_openpi_pi05",
        ),
        (RecipeFamily.EMBODIED, RecipeMode.TRAIN, "realworld_charger_sac_cnn_async"),
        (RecipeFamily.EMBODIED, RecipeMode.EVAL, "libero_spatial_openpi_pi05_eval"),
        (RecipeFamily.EMBODIED, RecipeMode.COLLECT, "realworld_collect_data"),
        (RecipeFamily.SFT, RecipeMode.TRAIN, "libero_sft_openpi"),
        (RecipeFamily.OFFLINE_RL, RecipeMode.TRAIN, "d4rl_iql_mujoco"),
        (RecipeFamily.DIFFUSION, RecipeMode.TRAIN, "sd3_nft_ocr"),
        (RecipeFamily.REASONING, RecipeMode.TRAIN, "qwen2.5-1.5b-grpo-megatron"),
        (RecipeFamily.AGENT, RecipeMode.TRAIN, "train_qwen2.5"),
        (RecipeFamily.AGENT, RecipeMode.TRAIN, "train_qwen3_hybrid"),
        (RecipeFamily.REWARD, RecipeMode.TRAIN, "reward_training"),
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

    _FAMILY_CONFIG_ROOTS: dict[RecipeFamily, str] = {
        RecipeFamily.EMBODIED: "examples/embodiment/config",
        RecipeFamily.SFT: "examples/sft/config",
        RecipeFamily.OFFLINE_RL: "examples/offline_rl/config",
        RecipeFamily.DIFFUSION: "examples/diffusion/config",
        RecipeFamily.REASONING: "examples/reasoning/config/math",
        RecipeFamily.AGENT: "examples/agent/searchr1/config",
        RecipeFamily.REWARD: "examples/reward/config",
    }

    _TRAIN_ONLY_FAMILIES: frozenset[RecipeFamily] = frozenset(
        {
            RecipeFamily.SFT,
            RecipeFamily.OFFLINE_RL,
            RecipeFamily.DIFFUSION,
            RecipeFamily.REASONING,
        }
    )

    _AGENT_SUBGROUP_ALIASES: dict[str, str] = {
        "searchr1": "searchr1",
        "wideseek": "wideseek_r1",
        "wideseek_r1": "wideseek_r1",
        "rstar2": "rstar2",
        "coding_online_rl": "coding_online_rl",
        "agentlightning": "calc_x",
        "calc_x": "calc_x",
    }

    _SUBGROUP_ALIASES: dict[str, str] = {
        **_AGENT_SUBGROUP_ALIASES,
        "mani-ood": "maniskill",
    }

    _OFFLINE_SUBGROUP_ENTRIES: dict[str, str] = {
        "cfg_rl": "examples/offline_rl/policy_optimization/cfg_rl/train_cfg.py",
        "recap": "examples/offline_rl/advantage_labeling/recap/train_value.py",
        "steam": "examples/offline_rl/advantage_labeling/steam/train_steam.py",
        "embodied": "examples/embodiment/train_offline_rl.py",
    }

    _DIR_FAMILY_MAP: tuple[tuple[str, RecipeFamily], ...] = (
        ("offline_rl", RecipeFamily.OFFLINE_RL),
        ("reasoning", RecipeFamily.REASONING),
        ("dynamic_scheduler", RecipeFamily.REASONING),
        ("diffusion", RecipeFamily.DIFFUSION),
        ("reward", RecipeFamily.REWARD),
    )

    _TASK_TYPE_FAMILY_MAP: tuple[tuple[str, RecipeFamily], ...] = (
        ("sft", RecipeFamily.SFT),
        ("reasoning", RecipeFamily.REASONING),
        ("agent", RecipeFamily.AGENT),
        ("offline", RecipeFamily.OFFLINE_RL),
    )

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
        if "realworld" in cfg_file.stem.lower():
            return True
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

    @classmethod
    def _is_eval_only_embodied_config(cls, cfg_file: Path) -> bool:
        if cls._is_eval_stem(cfg_file.stem):
            return True
        parsed = cls._read_yaml_dict(cfg_file)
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

    def _classify_embodied_config(self, cfg_file: Path) -> RecipeSpec:
        stem = cfg_file.stem
        lower = stem.lower()
        is_realworld = self._is_real_env_config(
            cfg_file, [cfg_file.parent, self.repo_root / "examples/embodiment/config"]
        )
        env_profile = "embodied_real" if is_realworld else "embodied_sim"

        if "collect" in lower:
            if "collect_dataset" in lower:
                entry = (
                    self.repo_root
                    / "examples/reward/realworld_collect_process_dataset.py"
                )
            elif "collect_data" in lower or is_realworld:
                entry = self.repo_root / "examples/embodiment/collect_real_data.py"
                env_profile = "embodied_real"
            else:
                entry = self.repo_root / "examples/embodiment/train_embodied_agent.py"
            mode = RecipeMode.COLLECT
        elif "d4rl" in lower or "offline" in lower:
            return RecipeSpec(
                name=stem,
                family=RecipeFamily.OFFLINE_RL,
                mode=RecipeMode.TRAIN,
                config_file=cfg_file,
                config_dir=cfg_file.parent,
                entry_script=self.repo_root / "examples/embodiment/train_offline_rl.py",
                env_profile=env_profile,
                inject_log_path=True,
            )
        elif self._is_eval_only_embodied_config(cfg_file):
            entry = self.repo_root / "evaluations/eval_embodied_agent.py"
            mode = RecipeMode.EVAL
        elif "async" in lower:
            entry = self.repo_root / "examples/embodiment/train_async.py"
            mode = RecipeMode.TRAIN
        else:
            entry = self.repo_root / "examples/embodiment/train_embodied_agent.py"
            mode = RecipeMode.TRAIN

        return RecipeSpec(
            name=stem,
            family=RecipeFamily.EMBODIED,
            mode=mode,
            config_file=cfg_file,
            config_dir=cfg_file.parent,
            entry_script=entry,
            env_profile=env_profile,
            inject_log_path=True,
        )

    def _discover_agent_specs(self) -> list[RecipeSpec]:
        agent_sources: tuple[
            tuple[str, str, Callable[[str], tuple[RecipeMode, str]]], ...
        ] = (
            (
                "searchr1",
                "examples/agent/searchr1/config",
                lambda s: (
                    (RecipeMode.EVAL, "examples/agent/searchr1/eval.py")
                    if self._is_eval_stem(s)
                    else (RecipeMode.TRAIN, "examples/agent/searchr1/train.py")
                ),
            ),
            (
                "wideseek_r1",
                "examples/agent/wideseek_r1/config",
                lambda s: (
                    (RecipeMode.EVAL, "examples/agent/wideseek_r1/eval.py")
                    if self._is_eval_stem(s)
                    else (RecipeMode.TRAIN, "examples/agent/wideseek_r1/train.py")
                ),
            ),
            (
                "rstar2",
                "examples/agent/rstar2/config",
                lambda _s: (RecipeMode.TRAIN, "examples/agent/rstar2/main_rstar2.py"),
            ),
            (
                "coding_online_rl",
                "examples/agent/coding_online_rl/config",
                lambda s: (
                    RecipeMode.TRAIN,
                    "examples/agent/coding_online_rl/main_coding_rl_llm_judge.py"
                    if "llm_judge" in s.lower()
                    else "examples/agent/coding_online_rl/main_coding_online_rl.py",
                ),
            ),
            (
                "calc_x",
                "examples/agent/agentlightning/calc_x/config",
                lambda s: (
                    RecipeMode.EVAL if self._is_eval_stem(s) else RecipeMode.TRAIN,
                    "examples/agent/agentlightning/calc_x/main.py",
                ),
            ),
        )
        specs: list[RecipeSpec] = []
        for subgroup, config_rel, classify in agent_sources:
            cfg_dir = self.repo_root / config_rel
            for cfg_file in self._iter_yaml_files(cfg_dir):
                mode, entry_rel = classify(cfg_file.stem)
                specs.append(
                    RecipeSpec(
                        name=cfg_file.stem,
                        family=RecipeFamily.AGENT,
                        mode=mode,
                        config_file=cfg_file,
                        config_dir=cfg_dir,
                        entry_script=self.repo_root / entry_rel,
                        subgroup=subgroup,
                        env_profile="agent_reason",
                        inject_log_path=False,
                    )
                )
        return specs

    def _discover_offline_specs(self) -> list[RecipeSpec]:
        offline_dir = self.repo_root / "examples/offline_rl/config"
        matchers: tuple[tuple[Callable[[str], bool], str], ...] = (
            (
                lambda s: s.startswith("cfg_rl"),
                self._OFFLINE_SUBGROUP_ENTRIES["cfg_rl"],
            ),
            (lambda s: "recap_value" in s, self._OFFLINE_SUBGROUP_ENTRIES["recap"]),
            (lambda s: "steam_value" in s, self._OFFLINE_SUBGROUP_ENTRIES["steam"]),
        )
        specs: list[RecipeSpec] = []
        for cfg_file in self._iter_yaml_files(offline_dir):
            lower = cfg_file.stem.lower()
            entry_rel = next((rel for pred, rel in matchers if pred(lower)), None)
            if entry_rel is None:
                continue
            specs.append(
                RecipeSpec(
                    name=cfg_file.stem,
                    family=RecipeFamily.OFFLINE_RL,
                    mode=RecipeMode.TRAIN,
                    config_file=cfg_file,
                    config_dir=offline_dir,
                    entry_script=self.repo_root / entry_rel,
                    env_profile="embodied_sim",
                    inject_log_path=True,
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
                            family=RecipeFamily.EMBODIED,
                            mode=RecipeMode.EVAL,
                            config_file=cfg_file,
                            config_dir=bench_dir,
                            entry_script=self.repo_root
                            / "evaluations/eval_embodied_agent.py",
                            subgroup=benchmark,
                            env_profile=env_profile,
                            inject_log_path=True,
                        )
                    )

        sft_dir = self.repo_root / "examples/sft/config"
        for cfg_file in self._iter_yaml_files(sft_dir):
            is_vlm = "vlm" in cfg_file.stem.lower()
            specs.append(
                RecipeSpec(
                    name=cfg_file.stem,
                    family=RecipeFamily.SFT,
                    mode=RecipeMode.TRAIN,
                    config_file=cfg_file,
                    config_dir=sft_dir,
                    entry_script=self.repo_root
                    / (
                        "examples/sft/train_vlm_sft.py"
                        if is_vlm
                        else "examples/sft/train_vla_sft.py"
                    ),
                    env_profile="sft_vlm" if is_vlm else "sft_vla",
                    inject_log_path=True,
                )
            )

        specs.extend(self._discover_offline_specs())

        diffusion_dir = self.repo_root / "examples/diffusion/config"
        for cfg_file in self._iter_yaml_files(diffusion_dir):
            specs.append(
                RecipeSpec(
                    name=cfg_file.stem,
                    family=RecipeFamily.DIFFUSION,
                    mode=RecipeMode.TRAIN,
                    config_file=cfg_file,
                    config_dir=diffusion_dir,
                    entry_script=self.repo_root
                    / "examples/embodiment/train_embodied_agent.py",
                    env_profile="diffusion",
                    inject_log_path=True,
                )
            )

        for subgroup in ("math", "vqa"):
            reason_dir = self.repo_root / "examples/reasoning/config" / subgroup
            for cfg_file in self._iter_yaml_files(reason_dir):
                specs.append(
                    RecipeSpec(
                        name=cfg_file.stem,
                        family=RecipeFamily.REASONING,
                        mode=RecipeMode.TRAIN,
                        config_file=cfg_file,
                        config_dir=reason_dir,
                        entry_script=self.repo_root / "examples/reasoning/main_grpo.py",
                        subgroup=subgroup,
                        env_profile="agent_reason",
                        inject_log_path=False,
                    )
                )

        specs.extend(self._discover_agent_specs())

        reward_dir = self.repo_root / "examples/reward/config"
        for cfg_file in self._iter_yaml_files(reward_dir):
            lower = cfg_file.stem.lower()
            if "teleop" in lower:
                reward_mode = RecipeMode.EVAL
                reward_entry = (
                    self.repo_root / "examples/reward/eval_realworld_teleop.py"
                )
            elif "collect" in lower:
                reward_mode = RecipeMode.COLLECT
                reward_entry = (
                    self.repo_root
                    / "examples/reward/realworld_collect_process_dataset.py"
                )
            else:
                reward_mode = RecipeMode.TRAIN
                reward_entry = self.repo_root / "examples/reward/train_reward_model.py"
            specs.append(
                RecipeSpec(
                    name=cfg_file.stem,
                    family=RecipeFamily.REWARD,
                    mode=reward_mode,
                    config_file=cfg_file,
                    config_dir=reward_dir,
                    entry_script=reward_entry,
                    env_profile="reward",
                    inject_log_path=True,
                )
            )

        return sorted(
            specs,
            key=lambda s: (s.family.value, s.mode.value, s.subgroup, s.name),
        )

    @classmethod
    def filter_recipes(
        cls,
        recipes: list[RecipeSpec],
        *,
        featured_only: bool = False,
        family: RecipeFamily | None = None,
        mode: RecipeMode | None = None,
        env: str | None = None,
        model: str | None = None,
        search: str | None = None,
    ) -> list[RecipeSpec]:
        """Filter discovered recipes by curated set, family, mode, or tokens."""
        filtered = recipes
        if family is not None:
            filtered = [r for r in filtered if r.family == family]
        if mode is not None:
            filtered = [r for r in filtered if r.mode == mode]
        if env:
            token = env.lower()
            filtered = [
                r
                for r in filtered
                if token in r.name.lower() or token in r.subgroup.lower()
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
                    or token in r.subgroup.lower()
                    or token in r.family.value
                    or token in r.mode.value
                    for token in tokens
                )
            ]
        if featured_only:
            order = {key: idx for idx, key in enumerate(cls.FEATURED_RECIPES)}
            featured = [r for r in filtered if (r.family, r.mode, r.name) in order]
            featured.sort(key=lambda r: order[(r.family, r.mode, r.name)])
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

    def extract_component_placement(self, spec: RecipeSpec) -> dict[str, Any] | None:
        """Resolve ``cluster.component_placement`` for ``spec`` walking ``defaults:``."""
        search_dirs = [
            spec.config_dir,
            *spec.searchpath,
            self.repo_root / self._FAMILY_CONFIG_ROOTS[spec.family],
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
        search_dirs = [
            spec.config_dir,
            *spec.searchpath,
            self.repo_root / self._FAMILY_CONFIG_ROOTS[spec.family],
        ]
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
        return {
            "name": spec.name,
            "qualified_name": spec.qualified_name,
            "family": spec.family.value,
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
            "launch_command": f"rlinf {spec.mode.value} {launch_target}",
        }

    @classmethod
    def _infer_external_family_and_subgroup(
        cls, yaml_path: Path, parsed: dict[str, Any]
    ) -> tuple[RecipeFamily, str]:
        parent_parts = [p.lower() for p in yaml_path.parent.parts]
        for part in reversed(parent_parts):
            if part in cls._AGENT_SUBGROUP_ALIASES:
                return RecipeFamily.AGENT, cls._AGENT_SUBGROUP_ALIASES[part]
        if "sft" in parent_parts:
            return (
                (RecipeFamily.REWARD, "")
                if "reward" in yaml_path.stem.lower()
                else (RecipeFamily.SFT, "")
            )
        for token, fam in cls._DIR_FAMILY_MAP:
            if token in parent_parts:
                return fam, ""

        runner = parsed.get("runner")
        task_type = runner.get("task_type") if isinstance(runner, dict) else None
        if isinstance(task_type, str):
            lower_task = task_type.lower()
            for token, fam in cls._TASK_TYPE_FAMILY_MAP:
                if token in lower_task:
                    return fam, ""

        lower_name = yaml_path.stem.lower()
        if "sft" in lower_name:
            return RecipeFamily.SFT, ""
        if "d4rl" in lower_name or "offline" in lower_name:
            return RecipeFamily.OFFLINE_RL, ""
        return RecipeFamily.EMBODIED, ""

    def _resolve_agent_entry(self, subgroup: str, mode: RecipeMode, lower: str) -> Path:
        canonical = self._AGENT_SUBGROUP_ALIASES.get(subgroup.lower(), subgroup.lower())
        dispatch: dict[str, Callable[[], str]] = {
            "searchr1": lambda: (
                "examples/agent/searchr1/eval.py"
                if mode == RecipeMode.EVAL
                else "examples/agent/searchr1/train.py"
            ),
            "wideseek_r1": lambda: (
                "examples/agent/wideseek_r1/eval.py"
                if mode == RecipeMode.EVAL
                else "examples/agent/wideseek_r1/train.py"
            ),
            "rstar2": lambda: "examples/agent/rstar2/main_rstar2.py",
            "coding_online_rl": lambda: (
                "examples/agent/coding_online_rl/main_coding_rl_llm_judge.py"
                if "llm_judge" in lower
                else "examples/agent/coding_online_rl/main_coding_online_rl.py"
            ),
            "calc_x": lambda: "examples/agent/agentlightning/calc_x/main.py",
        }
        builder = dispatch.get(canonical)
        if builder is None:
            supported = ", ".join(sorted(set(self._AGENT_SUBGROUP_ALIASES.values())))
            raise ValueError(
                f"Unknown agent subgroup '{subgroup}'. Expected one of: {supported}."
            )
        return self.repo_root / builder()

    def _external_agent_spec(
        self,
        yaml_path: Path,
        mode: RecipeMode,
        subgroup: str,
        _has_sp: bool,
        _use_async: bool,
    ) -> tuple[Path, str, tuple[Path, ...]]:
        if not subgroup:
            supported = ", ".join(sorted(set(self._AGENT_SUBGROUP_ALIASES.values())))
            raise ValueError(
                f"Cannot determine agent entry script for '{yaml_path}'. "
                f"Pass '--subgroup' with one of: {supported}."
            )
        entry = self._resolve_agent_entry(subgroup, mode, yaml_path.stem.lower())
        return entry, "agent_reason", ()

    def _external_reward_spec(
        self,
        yaml_path: Path,
        mode: RecipeMode,
        _subgroup: str,
        has_sp: bool,
        _use_async: bool,
    ) -> tuple[Path, str, tuple[Path, ...]]:
        lower = yaml_path.stem.lower()
        if mode == RecipeMode.EVAL or "teleop" in lower:
            entry = self.repo_root / "examples/reward/eval_realworld_teleop.py"
        elif mode == RecipeMode.COLLECT or "collect" in lower:
            entry = (
                self.repo_root / "examples/reward/realworld_collect_process_dataset.py"
            )
        else:
            entry = self.repo_root / "examples/reward/train_reward_model.py"
        sp = (
            ()
            if has_sp
            else (self.repo_root / self._FAMILY_CONFIG_ROOTS[RecipeFamily.REWARD],)
        )
        return entry, "reward", sp

    def _external_sft_spec(
        self,
        yaml_path: Path,
        mode: RecipeMode,
        subgroup: str,
        has_sp: bool,
        _use_async: bool,
    ) -> tuple[Path, str, tuple[Path, ...]]:
        if mode != RecipeMode.TRAIN:
            raise ValueError(
                f"Family 'sft' does not support '{mode.value}' mode for '{yaml_path}'. "
                "Use 'rlinf train' instead."
            )
        lower = yaml_path.stem.lower()
        if subgroup:
            sub_l = subgroup.lower()
            if sub_l not in ("vla", "vlm"):
                raise ValueError(
                    f"Unknown SFT subgroup '{subgroup}'. Expected one of: vla, vlm."
                )
            is_vlm = sub_l == "vlm"
        else:
            is_vlm = "vlm" in lower
        entry = self.repo_root / (
            "examples/sft/train_vlm_sft.py"
            if is_vlm
            else "examples/sft/train_vla_sft.py"
        )
        sp = (
            ()
            if has_sp
            else (self.repo_root / self._FAMILY_CONFIG_ROOTS[RecipeFamily.SFT],)
        )
        return entry, ("sft_vlm" if is_vlm else "sft_vla"), sp

    def _external_offline_spec(
        self,
        yaml_path: Path,
        mode: RecipeMode,
        subgroup: str,
        has_sp: bool,
        _use_async: bool,
    ) -> tuple[Path, str, tuple[Path, ...]]:
        if mode != RecipeMode.TRAIN:
            raise ValueError(
                f"Family 'offline_rl' does not support '{mode.value}' mode for '{yaml_path}'. "
                "Use 'rlinf train' instead."
            )
        lower = yaml_path.stem.lower()
        if subgroup:
            sub_l = subgroup.lower()
            if sub_l not in self._OFFLINE_SUBGROUP_ENTRIES:
                supported = ", ".join(sorted(self._OFFLINE_SUBGROUP_ENTRIES))
                raise ValueError(
                    f"Unknown offline_rl subgroup '{subgroup}'. Expected one of: {supported}."
                )
            entry_rel = self._OFFLINE_SUBGROUP_ENTRIES[sub_l]
        else:
            token_map = (("cfg", "cfg_rl"), ("recap", "recap"), ("steam", "steam"))
            key = next((k for tok, k in token_map if tok in lower), "embodied")
            entry_rel = self._OFFLINE_SUBGROUP_ENTRIES[key]
        sp = (
            ()
            if has_sp
            else (
                self.repo_root / self._FAMILY_CONFIG_ROOTS[RecipeFamily.OFFLINE_RL],
                self.repo_root / "examples/embodiment/config",
            )
        )
        return self.repo_root / entry_rel, "embodied_sim", sp

    def _external_diffusion_spec(
        self,
        yaml_path: Path,
        mode: RecipeMode,
        _subgroup: str,
        has_sp: bool,
        _use_async: bool,
    ) -> tuple[Path, str, tuple[Path, ...]]:
        if mode != RecipeMode.TRAIN:
            raise ValueError(
                f"Family 'diffusion' does not support '{mode.value}' mode for '{yaml_path}'. "
                "Use 'rlinf train' instead."
            )
        sp = (
            ()
            if has_sp
            else (self.repo_root / self._FAMILY_CONFIG_ROOTS[RecipeFamily.DIFFUSION],)
        )
        return (
            self.repo_root / "examples/embodiment/train_embodied_agent.py",
            "diffusion",
            sp,
        )

    def _external_reasoning_spec(
        self,
        yaml_path: Path,
        mode: RecipeMode,
        _subgroup: str,
        _has_sp: bool,
        _use_async: bool,
    ) -> tuple[Path, str, tuple[Path, ...]]:
        if mode != RecipeMode.TRAIN:
            raise ValueError(
                f"Family 'reasoning' does not support '{mode.value}' mode for '{yaml_path}'. "
                "Use 'rlinf train' instead."
            )
        return self.repo_root / "examples/reasoning/main_grpo.py", "agent_reason", ()

    def _external_embodied_spec(
        self,
        yaml_path: Path,
        mode: RecipeMode,
        _subgroup: str,
        has_sp: bool,
        use_async: bool,
    ) -> tuple[Path, str, tuple[Path, ...]]:
        lower = yaml_path.stem.lower()
        embodied_cfg = self.repo_root / "examples/embodiment/config"
        is_real = self._is_real_env_config(yaml_path, [yaml_path.parent, embodied_cfg])
        env_profile = "embodied_real" if is_real else "embodied_sim"
        sp = () if has_sp else (embodied_cfg,)

        if mode == RecipeMode.EVAL:
            return (
                self.repo_root / "evaluations/eval_embodied_agent.py",
                env_profile,
                sp,
            )
        if mode == RecipeMode.COLLECT:
            if "collect_dataset" in lower:
                entry = (
                    self.repo_root
                    / "examples/reward/realworld_collect_process_dataset.py"
                )
            elif "collect_data" in lower or is_real:
                entry = self.repo_root / "examples/embodiment/collect_real_data.py"
                env_profile = "embodied_real"
            else:
                entry = self.repo_root / "examples/embodiment/train_embodied_agent.py"
                env_profile = "embodied_sim"
            return entry, env_profile, sp
        entry = (
            self.repo_root / "examples/embodiment/train_async.py"
            if use_async
            else self.repo_root / "examples/embodiment/train_embodied_agent.py"
        )
        return entry, env_profile, sp

    def _build_external_spec(
        self,
        yaml_path: Path,
        mode: RecipeMode,
        family: RecipeFamily | None,
        subgroup: str | None,
        use_async: bool,
    ) -> RecipeSpec:
        parsed = self._read_yaml_dict(yaml_path)
        inferred_family, inferred_subgroup = self._infer_external_family_and_subgroup(
            yaml_path, parsed
        )
        resolved_family = family or inferred_family
        resolved_subgroup = (
            self._AGENT_SUBGROUP_ALIASES.get(subgroup.lower(), subgroup)
            if subgroup
            else inferred_subgroup
        )
        has_searchpath = self._yaml_declares_searchpath(parsed)

        builders = {
            RecipeFamily.AGENT: self._external_agent_spec,
            RecipeFamily.REWARD: self._external_reward_spec,
            RecipeFamily.SFT: self._external_sft_spec,
            RecipeFamily.OFFLINE_RL: self._external_offline_spec,
            RecipeFamily.DIFFUSION: self._external_diffusion_spec,
            RecipeFamily.REASONING: self._external_reasoning_spec,
            RecipeFamily.EMBODIED: self._external_embodied_spec,
        }
        entry_script, env_profile, searchpath = builders[resolved_family](
            yaml_path, mode, resolved_subgroup, has_searchpath, use_async
        )
        return RecipeSpec(
            name=yaml_path.stem,
            family=resolved_family,
            mode=mode,
            config_file=yaml_path,
            config_dir=yaml_path.parent,
            entry_script=entry_script,
            subgroup=resolved_subgroup,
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
        if (
            mode == RecipeMode.EVAL
            and spec.family == RecipeFamily.EMBODIED
            and spec.mode == RecipeMode.TRAIN
        ):
            entry = self.repo_root / "evaluations/eval_embodied_agent.py"
            resolved_mode = RecipeMode.EVAL
        elif (
            use_async
            and spec.family == RecipeFamily.EMBODIED
            and mode == RecipeMode.TRAIN
            and spec.mode == RecipeMode.TRAIN
        ):
            entry = self.repo_root / "examples/embodiment/train_async.py"

        if resolved_mode != mode:
            raise ValueError(
                f"Recipe '{spec.qualified_name}' is a {spec.mode.value} recipe, not "
                f"{mode.value}. Did you mean 'rlinf {spec.mode.value} {spec.qualified_name}'?"
            )
        if entry == spec.entry_script and resolved_mode == spec.mode:
            return spec
        return RecipeSpec(
            name=spec.name,
            family=spec.family,
            mode=resolved_mode,
            config_file=spec.config_file,
            config_dir=spec.config_dir,
            entry_script=entry,
            subgroup=spec.subgroup,
            env_profile=spec.env_profile,
            inject_log_path=spec.inject_log_path,
            searchpath=spec.searchpath,
            is_external=spec.is_external,
        )

    def resolve(
        self,
        target: str,
        mode: RecipeMode,
        *,
        family: RecipeFamily | None = None,
        subgroup: str | None = None,
        benchmark: str | None = None,
        use_async: bool = False,
    ) -> RecipeSpec:
        """Resolve a recipe name or local YAML path to a concrete :class:`RecipeSpec`."""
        all_recipes = self.discover()
        effective_subgroup = benchmark or subgroup

        candidate_path = Path(target).expanduser()
        if candidate_path.is_file():
            resolved_path = candidate_path.resolve()
            for spec in all_recipes:
                if spec.config_file.resolve() == resolved_path:
                    return self._apply_mode_overrides(spec, mode, use_async)
            return self._build_external_spec(
                resolved_path, mode, family, effective_subgroup, use_async
            )

        if target.endswith((".yaml", ".yml")) and (
            os.sep in target or target.startswith(".")
        ):
            raise FileNotFoundError(
                f"Config file not found: '{target}'. Expected an existing YAML file "
                "or a recipe name from 'rlinf list'."
            )

        normalized = self._strip_yaml_suffix(target)
        lookup_subgroup = effective_subgroup
        lookup_name = normalized
        if "/" in normalized:
            lookup_subgroup, lookup_name = normalized.split("/", 1)
        if lookup_subgroup is not None:
            lookup_subgroup = self._SUBGROUP_ALIASES.get(
                lookup_subgroup.lower(), lookup_subgroup
            )

        pool = [r for r in all_recipes if r.mode == mode]
        if family is not None:
            pool = [r for r in pool if r.family == family]
        if lookup_subgroup is not None:
            pool = [r for r in pool if r.subgroup == lookup_subgroup]

        matches = [r for r in pool if r.name == lookup_name]

        if (
            not matches
            and mode == RecipeMode.EVAL
            and family in (None, RecipeFamily.EMBODIED)
        ):
            embodied_pool = [
                r
                for r in all_recipes
                if r.family == RecipeFamily.EMBODIED
                and r.config_dir == self.repo_root / "examples/embodiment/config"
                and r.name == lookup_name
            ]
            if embodied_pool:
                base = embodied_pool[0]
                return RecipeSpec(
                    name=base.name,
                    family=RecipeFamily.EMBODIED,
                    mode=RecipeMode.EVAL,
                    config_file=base.config_file,
                    config_dir=base.config_dir,
                    entry_script=self.repo_root / "evaluations/eval_embodied_agent.py",
                    subgroup=lookup_subgroup or "",
                    env_profile=base.env_profile,
                    inject_log_path=True,
                )

        if len(matches) == 1:
            return self._apply_mode_overrides(matches[0], mode, use_async)

        if len(matches) > 1:
            commands = ", ".join(
                f"'rlinf {mode.value} --family {m.family.value} {m.qualified_name}'"
                for m in matches
            )
            raise ValueError(
                f"Ambiguous recipe '{target}' for mode '{mode.value}'. "
                f"Disambiguate with one of: {commands}."
            )

        other_matches = [r for r in all_recipes if r.name == lookup_name]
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
        family: RecipeFamily | None = None,
        subgroup: str | None = None,
    ) -> RecipeSpec:
        """Resolve ``target`` across modes (used by ``rlinf show``)."""
        if mode is not None:
            return self.resolve(target, mode, family=family, subgroup=subgroup)

        all_recipes = self.discover()
        candidate_path = Path(target).expanduser()
        if candidate_path.is_file():
            resolved_path = candidate_path.resolve()
            for spec in all_recipes:
                if spec.config_file.resolve() == resolved_path:
                    return spec
            parsed = self._read_yaml_dict(resolved_path)
            inferred_family, _ = self._infer_external_family_and_subgroup(
                resolved_path, parsed
            )
            effective_family = family or inferred_family
            if effective_family in self._TRAIN_ONLY_FAMILIES:
                inferred_mode = RecipeMode.TRAIN
            elif self._is_eval_stem(resolved_path.stem) or (
                effective_family == RecipeFamily.EMBODIED
                and self._is_eval_only_embodied_config(resolved_path)
            ):
                inferred_mode = RecipeMode.EVAL
            elif "collect" in resolved_path.stem.lower():
                inferred_mode = RecipeMode.COLLECT
            else:
                inferred_mode = RecipeMode.TRAIN
            return self._build_external_spec(
                resolved_path, inferred_mode, family, subgroup, use_async=False
            )

        if target.endswith((".yaml", ".yml")) and (
            os.sep in target or target.startswith(".")
        ):
            raise FileNotFoundError(
                f"Config file not found: '{target}'. Expected an existing YAML file "
                "or a recipe name from 'rlinf list'."
            )

        normalized = self._strip_yaml_suffix(target)
        lookup_subgroup = subgroup
        lookup_name = normalized
        if "/" in normalized:
            lookup_subgroup, lookup_name = normalized.split("/", 1)
        if lookup_subgroup is not None:
            lookup_subgroup = self._SUBGROUP_ALIASES.get(
                lookup_subgroup.lower(), lookup_subgroup
            )

        pool = all_recipes
        if family is not None:
            pool = [r for r in pool if r.family == family]
        if lookup_subgroup is not None:
            pool = [r for r in pool if r.subgroup == lookup_subgroup]

        matches = [r for r in pool if r.name == lookup_name]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            options = ", ".join(
                f"--mode {m.mode.value} --family {m.family.value} {m.qualified_name}"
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
