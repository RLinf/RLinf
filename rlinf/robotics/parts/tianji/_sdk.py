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

"""Load the vendor Python binding paired with the selected shared library."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType


def vendor_module(root: Path, name: str) -> ModuleType:
    """Load a file from the chosen SDK without modifying global import paths."""
    path = root.resolve() / "SDK_PYTHON" / f"{name}.py"
    spec = spec_from_file_location(f"_rlinf_tianji_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Tianji SDK binding at {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
