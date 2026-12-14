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

"""LeRobot EnvHub protocol adapter (``envhub://`` + ``pyproject.toml`` + ``make_env``)."""

from __future__ import annotations

import importlib.util
import re
import sys
import tomllib
from pathlib import Path
from typing import Any, ClassVar

from ..install.manifest import EnvManifest


class EnvHubAdapter:
    """Load an EnvHub ``env.py`` (``make_env``) package and expose a vector env loader."""

    URI_RE: ClassVar[re.Pattern[str]] = re.compile(
        r"^envhub://(?P<repo>[A-Za-z0-9._-]+/[A-Za-z0-9._-]+)(?:@(?P<rev>[A-Za-z0-9._/-]+))?$"
    )

    @classmethod
    def parse_uri(cls, uri: str) -> tuple[str, str | None]:
        """Parse an ``envhub://<org>/<repo>[@rev]`` URI into ``(repo_id, revision)``."""
        match = cls.URI_RE.match(uri.strip())
        if not match:
            raise ValueError(
                f"Invalid EnvHub URI {uri!r}; expected 'envhub://<org>/<repo>[@rev]'."
            )
        return match.group("repo"), match.group("rev")

    @staticmethod
    def sanitize_name(raw_name: str) -> str:
        """Sanitize an arbitrary repository or package name into a valid env name."""
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("._-")
        return cleaned or "envhub_env"

    @classmethod
    def parse_pyproject(
        cls,
        path: str | Path,
        *,
        name_override: str | None = None,
    ) -> EnvManifest:
        """Convert an EnvHub ``pyproject.toml`` (or package dir) into an :class:`EnvManifest`."""
        p = Path(path).resolve()
        toml_path = p / "pyproject.toml" if p.is_dir() else p
        if not toml_path.is_file():
            raise FileNotFoundError(f"EnvHub pyproject.toml not found at {toml_path}.")

        raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        project = raw.get("project") if isinstance(raw.get("project"), dict) else {}
        raw_name = name_override or str(project.get("name") or toml_path.parent.name)
        name = cls.sanitize_name(raw_name)
        deps = tuple(str(d) for d in (project.get("dependencies") or ()))
        requires_py = project.get("requires-python")

        tool_rlinf = (raw.get("tool") or {}).get("rlinf") or {}
        verify_import = tool_rlinf.get("verify_import")
        env_vars = {
            "RLINF_ENVHUB_DIR": str(toml_path.parent),
            **{str(k): str(v) for k, v in (tool_rlinf.get("env_vars") or {}).items()},
        }
        return EnvManifest(
            name=name,
            mode="vector",
            sandbox="venv",
            deps=deps,
            env_vars=env_vars,
            python=str(requires_py) if requires_py else None,
            verify_import=str(verify_import) if verify_import else None,
        )

    @classmethod
    def fetch_repo(
        cls,
        uri: str,
        *,
        cache_dir: str | Path,
        fallback_cache_dir: str | Path | None = None,
    ) -> Path:
        """Download an ``envhub://<org>/<repo>[@rev]`` repository into ``cache_dir``.

        Checks for an already-populated cache entry first so read-only shared
        caches work offline without write permissions.
        """
        repo_id, revision = cls.parse_uri(uri)
        slug = repo_id.replace("/", "__")
        if revision:
            slug = f"{slug}@{cls.sanitize_name(revision)}"
        dest = Path(cache_dir).expanduser().resolve() / "envhub" / slug
        if dest.is_dir() and (
            (dest / "pyproject.toml").is_file() or (dest / "env.py").is_file()
        ):
            return dest

        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "Loading remote envhub:// repositories requires `huggingface_hub`."
            ) from exc

        target_dest = dest
        try:
            target_dest.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            if fallback_cache_dir is None:
                raise
            target_dest = (
                Path(fallback_cache_dir).expanduser().resolve() / "envhub" / slug
            )
            target_dest.parent.mkdir(parents=True, exist_ok=True)

        local_dir = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(target_dest),
        )
        return Path(local_dir)

    def __init__(
        self,
        source: str | Path,
        *,
        entry_file: str = "env.py",
        cache_dir: str | Path | None = None,
    ) -> None:
        self.source = str(source)
        self.entry_file = entry_file
        if self.source.startswith("envhub://"):
            if cache_dir is None:
                raise ValueError(
                    "Provide 'cache_dir' when loading a remote 'envhub://' URI."
                )
            self.local_dir = self.fetch_repo(self.source, cache_dir=cache_dir)
        else:
            self.local_dir = Path(source).expanduser().resolve()

    def load_make_env(self) -> Any:
        """Import ``env.py`` from :attr:`local_dir` and return its ``make_env`` callable."""
        module_path = self.local_dir / self.entry_file
        if not module_path.is_file():
            raise FileNotFoundError(
                f"EnvHub entry module {self.entry_file!r} not found in {self.local_dir}."
            )
        mod_name = f"_rlinf_envhub_{self.sanitize_name(self.local_dir.name)}"
        spec = importlib.util.spec_from_file_location(mod_name, str(module_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load EnvHub module from {module_path}.")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        dir_str = str(self.local_dir)
        if dir_str not in sys.path:
            sys.path.insert(0, dir_str)
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(mod_name, None)
            raise

        try:
            make_env = mod.make_env
        except AttributeError as exc:
            raise AttributeError(
                f"EnvHub module {module_path} does not define a callable 'make_env'."
            ) from exc
        if not callable(make_env):
            raise AttributeError(
                f"EnvHub module {module_path} does not define a callable 'make_env'."
            )
        return make_env

    def make_loader(self) -> Any:
        """Return an RLinf-compatible ``loader(num_envs=..., **env_cfg)`` factory."""
        make_env = self.load_make_env()
        dir_str = str(self.local_dir)

        def _loader(*, num_envs: int = 1, **env_cfg: Any) -> Any:
            if dir_str not in sys.path:
                sys.path.insert(0, dir_str)
            return make_env(n_envs=num_envs, **env_cfg)

        return _loader

    def to_manifest(self, *, name_override: str | None = None) -> EnvManifest:
        """Build an :class:`EnvManifest` bound directly to this adapter's loader."""
        toml_path = self.local_dir / "pyproject.toml"
        if toml_path.is_file():
            base = self.parse_pyproject(toml_path, name_override=name_override)
            return EnvManifest(
                name=base.name,
                mode="vector",
                sandbox="venv",
                loader=self.make_loader(),
                deps=base.deps,
                env_vars=base.env_vars,
                python=base.python,
                verify_import=base.verify_import,
            )
        name = self.sanitize_name(name_override or self.local_dir.name)
        return EnvManifest(
            name=name,
            mode="vector",
            sandbox="venv",
            loader=self.make_loader(),
            env_vars={"RLINF_ENVHUB_DIR": str(self.local_dir)},
        )


__all__ = ["EnvHubAdapter"]
