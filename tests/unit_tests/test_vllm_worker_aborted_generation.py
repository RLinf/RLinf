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

from __future__ import annotations

import asyncio
from itertools import count
from types import SimpleNamespace

from rlinf.workers.rollout.vllm.vllm_worker import VLLMWorker


def test_generate_accepts_prompt_texts_without_input_ids():
    worker = object.__new__(VLLMWorker)
    worker._request_counter = count()
    worker._running_generate_tasks = {}
    expected_output = object()
    engine_calls = []

    class FakeEngine:
        def generate(self, **kwargs):
            engine_calls.append(kwargs)
            return object()

    async def get_output(_async_generator):
        return expected_output

    worker._async_engine = FakeEngine()
    worker._get_output_from_async_generator = get_output

    outputs = asyncio.run(
        worker.generate(
            input_ids=None,
            sampling_params=object(),
            prompt_texts=["validate this prompt"],
        )
    )

    assert outputs == [expected_output]
    assert len(engine_calls) == 1
    assert engine_calls[0]["request_id"] == "0"
    assert worker._running_generate_tasks == {}


def test_max_token_aborted_request_is_marked_completed():
    worker = object.__new__(VLLMWorker)
    worker._sampling_params = SimpleNamespace(max_tokens=3)

    async def unexpected_generate_with_idx(*args, **kwargs):
        raise AssertionError("a max-token aborted sequence must not be resumed")

    worker.generate = unexpected_generate_with_idx
    output = SimpleNamespace(
        outputs=[SimpleNamespace(token_ids=[1, 2, 3], finish_reason="stop")]
    )
    seq_group_info = SimpleNamespace(
        num_aborted=1,
        idx_aborted={0},
        idx_completed=set(),
        results=[output],
        input_ids=[10, 11],
        image_data=None,
    )

    result = asyncio.run(worker._async_generate_group(seq_group_info))

    assert result is seq_group_info
    assert seq_group_info.idx_aborted == set()
    assert seq_group_info.idx_completed == {0}
    assert output.outputs[0].finish_reason == "length"
