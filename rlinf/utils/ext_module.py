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

"""Zero-dependency loader for ``RLINF_EXT_MODULE`` user extension modules."""

from __future__ import annotations

import importlib
import logging
import os
import threading
import types
import weakref

_LOADED_EXT_MODULES: weakref.WeakSet[types.ModuleType] = weakref.WeakSet()
_EXT_MODULE_LOCK = threading.RLock()


def load_user_extension_module(
    logger: logging.Logger | None = None,
    *,
    ext_module_spec: str | None = None,
) -> None:
    """Import ``RLINF_EXT_MODULE`` entries and call ``register()`` once per process.

    Args:
        logger: Optional logger for diagnostics; defaults to module logger.
        ext_module_spec: Optional comma-separated module list overriding the
            ``RLINF_EXT_MODULE`` environment variable.
    """
    spec = (
        os.environ.get("RLINF_EXT_MODULE", "")
        if ext_module_spec is None
        else ext_module_spec
    )
    if not spec or not spec.strip():
        return

    log = logger or logging.getLogger(__name__)
    module_names = [m.strip() for m in spec.split(",") if m.strip()]
    with _EXT_MODULE_LOCK:
        for ext_module_name in module_names:
            ext_module: types.ModuleType | None = None
            try:
                ext_module = importlib.import_module(ext_module_name)
                if ext_module in _LOADED_EXT_MODULES:
                    continue
                _LOADED_EXT_MODULES.add(ext_module)
                register_fn = getattr(ext_module, "register", None)
                if callable(register_fn):
                    register_fn()
                    log.debug(
                        "Loaded extension module '%s' and called register()",
                        ext_module_name,
                    )
                else:
                    log.warning(
                        "Extension module '%s' has no register() function",
                        ext_module_name,
                    )
            except ImportError as exc:
                log.warning(
                    "Failed to import extension module '%s': %s",
                    ext_module_name,
                    exc,
                )
            except Exception:
                if ext_module is not None:
                    _LOADED_EXT_MODULES.discard(ext_module)
                log.exception("Error loading extension module '%s'", ext_module_name)
