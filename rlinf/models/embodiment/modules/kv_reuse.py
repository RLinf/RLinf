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

import contextlib
from collections.abc import Iterator

import torch
from torch import nn


class _ReuseLastOutput(nn.Module):
    """Returns the wrapped projection's last output while its input is unchanged."""

    def __init__(self, proj: nn.Module):
        super().__init__()
        self.proj = proj
        self._input: torch.Tensor | None = None
        self._input_version = -1
        self._output: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Inference tensors carry no version counter, so they are never reused.
        if x.is_inference():
            return self.proj(x)
        if x is not self._input or x._version != self._input_version:
            self._output = self.proj(x)
            self._input = x
            self._input_version = x._version
        return self._output


@contextlib.contextmanager
def reuse_kv_projections(model: nn.Module, num_calls: int) -> Iterator[None]:
    """Project an attention input once across repeated calls of ``model``.

    Inside the block, every ``to_k`` and ``to_v`` projection in ``model``
    returns its previous output when it is called again on the same tensor
    with no in-place change in between. A denoising loop that passes the same
    encoder states at every step then projects the cross-attention keys and
    values once instead of once per step, with bitwise identical outputs. Each
    projection keeps its last output until the block exits, so peak memory
    grows by one key and one value tensor per attention layer.

    The block leaves ``model`` unchanged when ``num_calls`` is below two, when
    autograd is recording, and under inference mode, whose tensors carry no
    version counter; an inference tensor passed in from outside is projected
    on every call.

    Args:
        model: Module whose ``to_k`` and ``to_v`` submodules are wrapped.
        num_calls: Number of times the block calls ``model``.
    """
    if num_calls < 2 or torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        yield
        return
    projections = [
        (parent, name, proj)
        for parent in model.modules()
        for name, proj in parent.named_children()
        if name in ("to_k", "to_v")
    ]
    try:
        for parent, name, proj in projections:
            setattr(parent, name, _ReuseLastOutput(proj))
        yield
    finally:
        for parent, name, proj in projections:
            setattr(parent, name, proj)
