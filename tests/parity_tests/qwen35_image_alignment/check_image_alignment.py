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

"""Verify two-turn span-aligned image rollout on a local SGLang server."""

import argparse
import asyncio
import io
import math
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor

from rlinf.hybrid_engines.sglang.multimodal import (
    IMAGE_SPANS_PARAM,
    ensure_multimodal_processor_env,
)
from rlinf.scheduler import Cluster
from rlinf.utils.http_client import HTTPStatusError, InferenceHTTPClient
from rlinf.utils.logging import get_logger
from rlinf.utils.multimodal import materialize_multimodal_inputs
from rlinf.workers.agent.agent_loop import MultiModalTurnState
from rlinf.workers.rollout.sglang import sglang_version
from rlinf.workers.rollout.sglang.process import SGLangServerProcess

logger = get_logger()


def _gradient_png(size: tuple[int, int], base: tuple[int, int, int]) -> bytes:
    """Build a non-uniform PNG so bicubic resize drift cannot hide behind flat colors."""
    width, height = size
    img = Image.new("RGB", (width, height))
    img.putdata(
        [
            (
                (base[0] + x * 7 + y * 3) % 256,
                (base[1] + x * 5 + y * 11) % 256,
                (base[2] + x * 13 + y * 7) % 256,
            )
            for y in range(height)
            for x in range(width)
        ]
    )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


async def _probe_aligned_processor_active(
    client: InferenceHTTPClient,
    prompt_ids: list[int],
    image_data: list[bytes],
) -> None:
    """Confirm AlignedQwenVLProcessor is registered by rejecting an invalid span."""
    try:
        await client.async_generate(
            input_ids=prompt_ids,
            image_data=image_data,
            sampling_params={
                "temperature": 0,
                "max_new_tokens": 1,
                "custom_params": {IMAGE_SPANS_PARAM: [[0, 1]]},
            },
            return_logprob=False,
        )
    except HTTPStatusError as exc:
        assert exc.status >= 400
        logger.info("Negative span probe rejected as expected (HTTP %d).", exc.status)
        return
    raise AssertionError(
        "Expected AlignedQwenVLProcessor to reject invalid rlinf_image_spans, "
        "but SGLang accepted the request; verify SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE."
    )


async def check_turns(url: str, model: str, *, panel: int = 0) -> list[dict]:
    """Run two span-aligned image turns on SGLang and collect training rows."""
    processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
    image_cache: dict = {}
    rows = []
    async with InferenceHTTPClient(url) as client:
        state = MultiModalTurnState(
            processor, [], pixel_dtype=torch.bfloat16, image_cache=image_cache
        )
        for turn, (size, base) in enumerate(
            [((96, 128), (40, 90, 160)), ((260, 64), (160, 70, 30))], 1
        ):
            png = _gradient_png((size[0] + 16 * panel, size[1]), base)
            state.append_text("Describe this image.")
            state.append_image(png)
            prompt_ids = list(state.prompt_ids)
            kwargs = state.generate_kwargs()
            if panel == 0 and turn == 1:
                await _probe_aligned_processor_active(
                    client, prompt_ids, kwargs["image_data"]
                )
            result = await client.async_generate(
                input_ids=prompt_ids,
                image_data=kwargs["image_data"],
                sampling_params={
                    "temperature": 0,
                    "max_new_tokens": 1,
                    "custom_params": {IMAGE_SPANS_PARAM: kwargs["image_spans"]},
                },
                return_logprob=True,
            )
            turn_out = state.record_turn(
                {
                    "output_ids": result["output_ids"],
                    "logprobs": [
                        item[0] for item in result["meta_info"]["output_token_logprobs"]
                    ],
                }
            )
            assert len(turn_out.response_ids) == 1, (
                f"Expected 1 generated token, got {len(turn_out.response_ids)}."
            )
            assert len(turn_out.response_logprobs) == 1 and all(
                math.isfinite(lp) for lp in turn_out.response_logprobs
            ), f"Expected finite logprobs, got {turn_out.response_logprobs!r}."
            seq = torch.tensor([turn_out.prompt_ids + turn_out.response_ids])
            materialized = materialize_multimodal_inputs(
                [turn_out.multi_modal_inputs],
                "cpu",
                input_ids=seq,
                attention_mask=torch.ones_like(seq),
                aligned_mode=True,
            )
            assert int((materialized["mm_token_type_ids"] != 0).sum().item()) == sum(
                end - start for start, end in kwargs["image_spans"]
            )
            assert (
                materialized["image_grid_thw"].tolist()
                == turn_out.multi_modal_inputs["image_grid_thw"].tolist()
            )
            rows.append(
                {
                    "prompt_ids": turn_out.prompt_ids,
                    "output_ids": turn_out.response_ids,
                    "logprobs": turn_out.response_logprobs,
                    "multi_modal_inputs": turn_out.multi_modal_inputs,
                }
            )
            logger.info(
                "Turn %d passed (%d images, %d tokens).",
                turn,
                len(kwargs["image_spans"]),
                len(turn_out.prompt_ids),
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to Qwen3.5-4B model files")
    parser.add_argument(
        "--rows", type=Path, help="Save four two-turn episodes for the learner check"
    )
    args = parser.parse_args()
    ensure_multimodal_processor_env(sglang_version)
    server = SGLangServerProcess(
        {
            "model_path": args.model,
            "dtype": "bfloat16",
            "tp_size": 1,
            "context_length": 4096,
            "mem_fraction_static": 0.45,
            "disable_cuda_graph": True,
            "disable_radix_cache": True,
            "disable_overlap_schedule": True,
            "attention_backend": "triton",
        },
        Cluster.find_free_port,
        bind_host="127.0.0.1",
        advertise_host="127.0.0.1",
        apply_rlinf_patch=True,
        log_error=logger.error,
    )
    try:
        server.start()
        if args.rows:
            groups = [
                asyncio.run(check_turns(server.get_server_url(), args.model, panel=i))
                for i in range(4)
            ]
            torch.save(groups, args.rows)
        else:
            asyncio.run(check_turns(server.get_server_url(), args.model))
    finally:
        server.terminate()
