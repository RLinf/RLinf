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

"""Shared abstract base class and config helpers for Robot-Use environments.

Kept strictly free of ``torch``, ``ray``, ``omegaconf``, and simulator imports
so every Robot-Use backend can run inside minimal isolated simulator venvs.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

from rlinf.envs.env import Env

ACTION_TOOLS: tuple[str, ...] = ("move_to", "move_delta", "set_gripper")
QUERY_TOOLS: tuple[str, ...] = ("pixel_to_3d", "zoom_crop")

__all__ = [
    "ACTION_TOOLS",
    "QUERY_TOOLS",
    "RobotUseEnv",
    "cfg_get",
    "to_plain_dict",
]


def cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    """Read a key from a Mapping, OmegaConf DictConfig, or attribute object."""
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def to_plain_dict(cfg: Any) -> dict[str, Any]:
    """Convert a config object (dict, DictConfig, or namespace) into a plain dict."""
    if cfg is None:
        return {}
    if isinstance(cfg, Mapping):
        try:
            from omegaconf import DictConfig, OmegaConf

            if isinstance(cfg, DictConfig):
                out = OmegaConf.to_container(cfg, resolve=True)
                return dict(out) if isinstance(out, Mapping) else {}
        except ImportError:
            pass
        return dict(cfg)
    return dict(vars(cfg))


class RobotUseEnv(Env):
    """Unified session-mode ``Env`` contract for tool-driven Robot-Use agents.

    Subclasses (LIBERO, RoboDojo, ManiSkill, real-world robots, etc.) expose:

    - :meth:`static_spec` / :meth:`spec` advertising ``embodiment``,
      ``group_pinned``, ``cameras``, ``action_tools``, and ``query_tools``
      (respecting runtime config such as ``enable_depth_tools``).
    - :meth:`reset` returning clean Turn-0 ``(obs, info)`` where ``obs`` carries
      ``instruction``, ``state``, ``image_data``, ``cameras``, and
      ``budget_left_pct``.
    - :meth:`step` executing one structured motion tool command and returning
      ``(obs, reward, terminated, truncated, info)``.
    - :meth:`query` executing a zero-step read-only sensor/inspection query
      (e.g. ``pixel_to_3d``, ``zoom_crop``) exposed over ``EnvServer /rpc``.
    - :meth:`on_release` cleaning up active episode state when a lease ends
      while keeping warm simulator processes alive.
    """

    EMBODIMENT: ClassVar[str] = "generic"
    GROUP_PINNED: ClassVar[bool] = False
    DEFAULT_CAMERAS: ClassVar[tuple[str, ...]] = ()

    def __init__(self, cfg: Any = None) -> None:
        self._raw_cfg = to_plain_dict(cfg)

    @classmethod
    def enabled_query_tools(cls, cfg: Any = None) -> list[str]:
        """Return enabled zero-step query tools according to ``cfg``."""
        tools: list[str] = []
        if bool(cfg_get(cfg, "enable_depth_tools", True)):
            tools.append("pixel_to_3d")
        if bool(cfg_get(cfg, "enable_zoom_crop", True)):
            tools.append("zoom_crop")
        return tools

    @classmethod
    def static_spec(cls, cfg: Any = None) -> dict[str, Any]:
        """Return pre-instantiation metadata advertised on ``GET /health``."""
        return {
            "embodiment": cls.EMBODIMENT,
            "group_pinned": bool(cls.GROUP_PINNED),
            "cameras": list(cls.DEFAULT_CAMERAS),
            "action_tools": list(ACTION_TOOLS),
            "query_tools": cls.enabled_query_tools(cfg),
        }

    def spec(self) -> dict[str, Any]:
        """Return runtime metadata for this environment instance."""
        return self.static_spec(self._raw_cfg)

    @abstractmethod
    def query(self, request: dict[str, Any]) -> dict[str, Any]:
        """Execute a zero-step read-only query (e.g. ``pixel_to_3d``, ``zoom_crop``)."""

    def __deepcopy__(self, memo: Any) -> Any:
        del memo
        raise TypeError(
            f"{type(self).__name__} owns live simulator resources and does not support fork()."
        )
