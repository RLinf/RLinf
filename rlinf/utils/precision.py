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

from collections.abc import Sequence
from typing import Any, Optional, Union

import torch


def normalize_fp32_modules(
    raw: Any,
    *,
    field_name: str = "fp32_modules",
) -> tuple[str, ...]:
    """Validate and normalize a configured sequence of non-empty FP32 module names."""
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(
            f"{field_name} must be a sequence of non-empty module names, "
            f"got {type(raw).__name__}."
        )
    normalized: list[str] = []
    for entry in raw:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(
                f"{field_name} entries must be non-empty strings, got {entry!r}."
            )
        normalized.append(entry.strip())
    return tuple(normalized)


def matches_fp32_module(name: str, fp32_modules: tuple[str, ...]) -> bool:
    """Return whether module/parameter path ``name`` matches any configured FP32 component."""
    if not name or not fp32_modules:
        return False
    for target in fp32_modules:
        if (
            name == target
            or name.startswith(f"{target}.")
            or (
                f".{target}" in name
                and (name.endswith(f".{target}") or f".{target}." in name)
            )
        ):
            return True
    return False


def torch_dtype_from_precision(
    precision: Union[int, str, None],
) -> Optional[torch.dtype]:
    if precision in ["bf16", "bf16-mixed"]:
        return torch.bfloat16
    elif precision in [16, "16", "fp16", "16-mixed"]:
        return torch.float16
    elif precision in [32, "32", "fp32", "32-true"]:
        return torch.float32
    elif precision in [None, "null"]:
        return None
    else:
        raise ValueError(
            f"Could not parse the precision of `{precision}` to a valid torch.dtype"
        )
