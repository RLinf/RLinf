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

from typing import Optional, Union

import torch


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


def resolve_openpi_embed_dtype(
    embed_dtype: Union[torch.dtype, int, str, None],
    model_precision: Union[torch.dtype, int, str, None],
) -> torch.dtype:
    """Resolve OpenPI's effective backbone embed dtype.

    Defaults to ``model_precision`` when ``embed_dtype`` is unset, and falls
    back to ``torch.bfloat16`` when both resolve to ``None``.
    """
    if isinstance(embed_dtype, torch.dtype):
        resolved: Optional[torch.dtype] = embed_dtype
    elif embed_dtype is not None:
        resolved = torch_dtype_from_precision(embed_dtype)
    elif isinstance(model_precision, torch.dtype):
        resolved = model_precision
    else:
        resolved = torch_dtype_from_precision(model_precision)
    return torch.bfloat16 if resolved is None else resolved
