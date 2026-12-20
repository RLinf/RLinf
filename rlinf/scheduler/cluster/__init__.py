# Copyright 2025 The RLinf Authors.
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

"""Cluster configuration, node topology, and Ray cluster bootstrap exports."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .cluster import Cluster, ClusterEnvVar
    from .config import ClusterConfig, NodeGroupConfig
    from .node import NodeGroupInfo, NodeInfo
    from .utils import (
        dataclass_arg_check,
        get_group_world_size,
        load_user_extension_module,
        parse_rank_config,
        resolve_colocation_node_rank,
        resolve_group_names,
        resolve_group_sizes,
        resolve_worker_names,
        without_http_proxies,
    )

_EXPORTS: dict[str, str] = {
    "Cluster": ".cluster",
    "ClusterEnvVar": ".cluster",
    "ClusterConfig": ".config",
    "NodeGroupConfig": ".config",
    "NodeGroupInfo": ".node",
    "NodeInfo": ".node",
    "dataclass_arg_check": ".utils",
    "get_group_world_size": ".utils",
    "load_user_extension_module": ".utils",
    "parse_rank_config": ".utils",
    "resolve_colocation_node_rank": ".utils",
    "resolve_group_names": ".utils",
    "resolve_group_sizes": ".utils",
    "resolve_worker_names": ".utils",
    "without_http_proxies": ".utils",
}

__all__ = [
    "Cluster",
    "ClusterEnvVar",
    "load_user_extension_module",
    "NodeGroupInfo",
    "NodeInfo",
    "ClusterConfig",
    "NodeGroupConfig",
    "dataclass_arg_check",
    "get_group_world_size",
    "resolve_colocation_node_rank",
    "resolve_group_names",
    "resolve_group_sizes",
    "resolve_worker_names",
    "parse_rank_config",
    "without_http_proxies",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve cluster exports so ``cluster.config`` imports stay Ray-free."""
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
