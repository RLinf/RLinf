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

"""Global cluster manager for connection specifications and HTTP endpoint discovery."""

from typing import Optional

from ..connection.spec import ConnectionSpec
from .manager import Manager


class ConnectionManager(Manager):
    """Global Ray manager storing :class:`ConnectionSpec` metadata and HTTP endpoints."""

    MANAGER_NAME = "ConnectionManager"

    def __init__(self) -> None:
        """Initialize the ConnectionManager."""
        self._name_spec_map: dict[str, ConnectionSpec] = {}
        self._epochs: dict[str, int] = {}
        self._http_endpoints: dict[str, str] = {}

    def register_connection(self, spec: ConnectionSpec) -> ConnectionSpec:
        """Register a :class:`ConnectionSpec` by name with a monotonic epoch.

        Raises:
            ValueError: If a different configuration is already registered under
                ``spec.name``.
        """
        existing = self._name_spec_map.get(spec.name)
        if existing is not None and not spec.same_configuration(existing):
            raise ValueError(
                f"Connection {spec.name!r} already exists with a different "
                f"configuration: old={existing}, new={spec}."
            )
        epoch = self._epochs.get(spec.name, 0) + 1
        self._epochs[spec.name] = epoch
        spec.epoch = epoch
        self._name_spec_map[spec.name] = spec
        return spec

    def get_connection(self, name: str) -> Optional[ConnectionSpec]:
        """Return the registered :class:`ConnectionSpec` for ``name``, or ``None``."""
        return self._name_spec_map.get(name)

    def get_connection_epoch(self, name: str) -> int:
        """Return the latest epoch assigned to connection ``name`` (0 if unseen)."""
        return self._epochs.get(name, 0)

    def unregister_connection(self, name: str) -> None:
        """Remove a registered connection entry if present."""
        self._name_spec_map.pop(name, None)

    def set_master_port(self, name: str, master_port: int) -> None:
        """Publish the bound ``TCPStore`` master port for connection ``name``."""
        spec = self._name_spec_map.get(name)
        if spec is None:
            raise ValueError(f"Connection {name!r} does not exist.")
        spec.master_port = master_port

    def get_master_port(self, name: str) -> Optional[int]:
        """Return the published master port for connection ``name``, or ``None``."""
        spec = self._name_spec_map.get(name)
        return spec.master_port if spec is not None else None

    def reset_master_port(self, name: str) -> None:
        """Clear the published master port for connection ``name``."""
        spec = self._name_spec_map.get(name)
        if spec is None:
            raise ValueError(f"Connection {name!r} does not exist.")
        spec.master_port = None

    def register_http_endpoint(self, name: str, url: str) -> None:
        """Register a named worker HTTP server URL for cluster-wide discovery."""
        self._http_endpoints[name] = url

    def get_http_endpoint(self, name: str) -> Optional[str]:
        """Look up a registered HTTP server URL by ``name``, or ``None``."""
        return self._http_endpoints.get(name)

    def unregister_http_endpoint(self, name: str) -> None:
        """Remove a registered HTTP server endpoint idempotently."""
        self._http_endpoints.pop(name, None)
