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

"""Compare native SGLang 0.5.22 and the FSDP actor on the same image turns.

Run from the repository root on one isolated GPU. The local SGLang server
exits before the single-rank actor loads the same checkpoint.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. torchrun --standalone --nproc-per-node=1 \\
        tests/parity_tests/qwen35_image_alignment/check_image_alignment.py \\
        --model /path/to/checkpoint

The Session Server sends new images inline and reuses /media/<sha256> URLs
for history. To reuse a local RLinf SGLang server, pass --url. It must use
the same model, weight version 1, and the cache settings in _sample_local.
Each generated response is also scored via SGLang prefill. Structural errors,
nonfinite values and an ineffective optimizer step always fail the check.
Use --max-prefill-mae for the mean absolute error on identical prefixes and
--max-abs-diff for the largest sampled-token error. Calibrate both for the model.
"""

import argparse
import asyncio
import base64
import hashlib
import io
import os
from collections import Counter
from contextlib import nullcontext

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from PIL import Image
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from transformers import AutoModelForImageTextToText, AutoProcessor

from rlinf.scheduler import Cluster
from rlinf.utils.http_client import InferenceHTTPClient
from rlinf.utils.logging import get_logger
from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor
from rlinf.workers.rollout.session_server.agentic_entry import AgenticEntry
from rlinf.workers.rollout.session_server.assembly import assemble_group_payload
from rlinf.workers.rollout.session_server.http_server import build_http_server
from rlinf.workers.rollout.session_server.payload import (
    PayloadCollector,
    PayloadPart,
    PayloadWriter,
)
from rlinf.workers.rollout.utils import get_agentic_session_adapter_cls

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


class _LocalChannel:
    """Deliver writes to the real collector without starting a Ray cluster."""

    name = "image_alignment"

    def __init__(self):
        self.collector = PayloadCollector()
        self.groups = []

    def put(self, item, *, async_op, key=None, weight=0):
        if isinstance(item, PayloadPart):
            self.groups.extend(self.collector.collect(item, key))
        return self

    async def async_wait(self):
        pass


def _fail(*args):
    raise RuntimeError(args)


async def _score_response(
    client, compact, media_urls, reference, visual, image_token_id, length
):
    """Check SGLang's own prefill token stream before comparing scores."""
    reply = await client.async_post(
        "/generate",
        {
            "input_ids": list(compact),
            "image_data": list(media_urls),
            "return_logprob": True,
            "logprob_start_len": 0,
            "sampling_params": {
                "temperature": 1.0,
                "max_new_tokens": 1,
                "top_k": -1,
                "top_p": 1.0,
            },
        },
        timeout_s=90,
    )
    meta = reply["meta_info"]
    scores = meta["input_token_logprobs"]
    assert len(scores) == len(reference)
    scored_ids = [score[1] for score in scores]
    # SGLang masks image IDs in the prefill logprobs. Only normalize those slots.
    for start, end in visual:
        assert len(set(scored_ids[start:end])) == 1
        scored_ids[start:end] = [image_token_id] * (end - start)
    assert scored_ids == reference, "Direct scoring changed the token prefix"
    return [x[0] for x in scores[-length:]]


async def _sample(url, processor):
    channel = _LocalChannel()
    client = InferenceHTTPClient(url)
    cfg = OmegaConf.create(
        {
            "runner": {"seq_length": 4096},
            "algorithm": {"group_size": 1},
            "rollout": {
                "model": {
                    "model_type": "qwen3_5",
                    "model_path": processor.tokenizer.name_or_path,
                },
                "return_logprobs": True,
                "detokenize": False,
                "router": {"max_idle_secs": 120},
            },
            "session_server": {
                "per_task": {},
                "verify_assembly": False,
                "use_media_urls": True,
                "chat_template_kwargs": {},
            },
        }
    )
    port = Cluster.find_free_port()
    media_base = f"http://127.0.0.1:{port}"
    entry = AgenticEntry(
        cfg,
        adapter=get_agentic_session_adapter_cls(cfg)(cfg),
        rank=0,
        select_backend_client=lambda _: client,
        get_media_base_url=lambda: media_base,
        get_min_loaded_version=lambda: 1,
        record_forward=lambda *args: None,
        fail_serving=_fail,
        metrics=Counter(),
        sampling_params={
            "temperature": 1.0,
            "top_k": -1,
            "top_p": 1.0,
            "max_new_tokens": 16,
            "ignore_eos": True,
        },
    )
    writer = PayloadWriter([channel], 1 << 24, 60, entry.note_write_failure, _fail)
    entry.bind_runtime(agent_output_channel=channel, payload_writer=writer)
    session = await entry.create_session(
        {"group_id": 1, "traj_index": 0, "group_size": 1, "task_name": "alignment"}
    )
    sid = session.content["session_id"]
    frames = [
        _gradient_png((256, 256), (10, 20, 30)),
        None,
        _gradient_png((260, 64), (90, 45, 60)),
    ]
    prompts = ["Describe the picture.", "Name a color.", "Compare the images."]
    reference = []
    compact = []
    media_urls = []
    forced = []
    visual = []
    mask = []
    images = []
    kept = {}
    server = build_http_server(
        entry, server_index=0, host="127.0.0.1", port=port, keep_alive_s=5
    )
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("Session Server exited before startup")
            await asyncio.sleep(0.01)

        for i, (question, frame) in enumerate(zip(prompts, frames, strict=True)):
            text = ("<|im_end|>\n" if i else "") + "<|im_start|>user\n"
            if frame:
                text += "<|vision_start|><|image_pad|><|vision_end|>"
            text += question + "<|im_end|>\n<|im_start|>assistant\n"
            ids = processor.tokenizer.encode(text, add_special_tokens=False)
            request = {"text": text, "input_ids": ids}
            compact.extend(ids)
            if frame:
                request["image_data"] = [base64.b64encode(frame).decode("ascii")]
                media_urls.append(
                    f"{media_base}/media/{hashlib.sha256(frame).hexdigest()}"
                )
                image = Image.open(io.BytesIO(frame)).convert("RGB")
                images.append(image)
                grid = processor.image_processor(images=[image], return_tensors="pt")[
                    "image_grid_thw"
                ]
                width = grid.prod().item() // processor.image_processor.merge_size**2
                start = ids.index(processor.image_token_id)
                offset = len(reference) + start
                visual.append((offset, offset + width))
                ids = (
                    ids[:start] + [processor.image_token_id] * width + ids[start + 1 :]
                )
            reference.extend(ids)
            mask.extend([False] * len(ids))
            result = await entry.generate(sid, request)
            assert result.status_code == 200, result.content
            assert result.content["prompt_tokens"] == len(reference), (
                i,
                result.content,
                len(reference),
            )
            output = result.content["output_ids"]
            assert len(output) >= 2, (i, output)
            compact.extend(output)
            reference.extend(output)
            forced.extend(
                await _score_response(
                    client,
                    compact,
                    media_urls,
                    reference,
                    visual,
                    processor.image_token_id,
                    len(output),
                )
            )
            mask.extend([True] * len(output))
            kept[i] = len(output)
        for resp in (
            await entry.close_session(sid, {"kept_lens": kept, "is_end": {i: True}}),
            await entry.reward(sid, {"reward": 1.0}),
        ):
            assert resp.status_code == 200, resp.content
        await writer.flush()
    finally:
        server.should_exit = True
        await client.aclose()
        await task

    [(_, payload)] = channel.groups
    result = assemble_group_payload(payload, return_logprobs=True, processor=processor)
    assert result.input_ids == [reference]
    assert result.response_mask == [mask]
    mm = result.multi_modal_inputs[0]
    expected = processor.image_processor(images=images, return_tensors="pt")
    for key in ("pixel_values", "image_grid_thw"):
        torch.testing.assert_close(mm[key], expected[key], rtol=0, atol=0)
    types = torch.zeros(len(reference), dtype=torch.long)
    for start, end in visual:
        types[start:end] = 1
    assert torch.equal(mm["mm_token_type_ids"].flatten(), types)
    return result.to_actor_batch(), list(kept.values()), torch.tensor(forced)


def _sample_local(model_path, processor):
    """Use RLinf's URL hash handling with SGLang's built-in image processor."""
    from rlinf.workers.rollout.sglang.process import SGLangServerProcess

    if os.environ.get("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"):
        raise ValueError("Unset SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE for native replay")
    server = SGLangServerProcess(
        server_args_kwargs={
            "model_path": model_path,
            "weight_version": "1",
            "mm_preprocess_cache_size_mb": 32,
            "trust_mm_content_hashes": True,
        },
        acquire_free_port=Cluster.find_free_port,
        bind_host="127.0.0.1",
        advertise_host="127.0.0.1",
        apply_rlinf_patch=True,
        extra_env={"SGLANG_MM_AVOID_RETOKENIZE": "1"},
    )
    server.start()
    try:
        return asyncio.run(_sample(server.get_server_url(), processor))
    finally:
        server.terminate()


def _report(name, diff):
    assert torch.isfinite(diff).all(), name
    logger.info(
        "%s tokens=%d mean=%.6f p99=%.6f max=%.6f worst_index=%d",
        name,
        diff.numel(),
        diff.mean(),
        diff.quantile(0.99),
        diff.max(),
        diff.argmax(),
    )


def _replay(model_path, processor, batch, counts, forced, tolerance, max_prefill_mae):
    device = torch.accelerator.current_accelerator()
    actor = object.__new__(MAFSDPActor)
    actor.torch_platform = torch.get_device_module(device)
    actor.enable_dynamic_batch_size = False
    actor.amp_context = nullcontext()
    actor.entropy_op_type = "torch"
    actor.tokenizer = processor.tokenizer
    actor.cfg = OmegaConf.create(
        {"algorithm": {"sampling_params": {"temperature": 1.0}}}
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.float32, attn_implementation="sdpa"
    ).to(device)
    actor.model = fully_shard(
        model.eval(),
        mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        ),
    )
    # FSDP exposes unsharded parameters between forward and backward.
    optimizer = torch.optim.SGD(actor.model.parameters(), lr=1e-3)
    mask = batch["response_mask"][0]
    sampled = batch["rollout_logprobs"][0][mask]
    train_lps = actor.forward_batch(batch)[0][mask.to(device)]
    replayed = train_lps.detach().float().cpu()
    assert replayed.numel() == sampled.numel() == forced.numel() == sum(counts)
    diff = (replayed - sampled).abs()
    for turn, values in enumerate(diff.split(counts)):
        _report(f"turn {turn} (first={values[0]:.6f})", values)
    _report("sample vs actor", diff)
    prefill_diff = (forced - replayed).abs()
    _report("prefill vs actor", prefill_diff)
    _report("sample vs prefill", (forced - sampled).abs())
    if tolerance is not None:
        assert diff.max() <= tolerance, f"Max logprob error {diff.max()} > {tolerance}"
    if max_prefill_mae is not None:
        mae = prefill_diff.mean().item()
        assert mae <= max_prefill_mae, f"Prefill vs actor MAE {mae} > {max_prefill_mae}"

    loss = -train_lps.mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        actor.model.parameters(), 1.0, error_if_nonfinite=True
    )
    token_ids = batch["input_ids"][0][mask].unique().to(device)
    before = model.lm_head.weight.to_local()[token_ids].detach().clone()
    optimizer.step()
    after = model.lm_head.weight.to_local()[token_ids]
    assert torch.isfinite(after).all()
    changed = (after != before).sum().item()
    assert norm.item() > 0 and changed > 0
    logger.info(
        "loss=%.6f grad_norm=%.6f changed_lm_head_elements=%d",
        loss.item(),
        norm.item(),
        changed,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", help="Reuse an existing local RLinf SGLang server")
    parser.add_argument(
        "--max-abs-diff",
        type=float,
        help="Optional maximum rollout vs actor error per token",
    )
    parser.add_argument(
        "--max-prefill-mae",
        type=float,
        help="Maximum mean absolute logprob error between SGLang prefill and the actor",
    )
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(args.model)
    if args.url:
        batch, counts, forced = asyncio.run(_sample(args.url, processor))
    else:
        batch, counts, forced = _sample_local(args.model, processor)
    logger.info(
        "Checked %d prompt/response tokens, response lengths %s",
        len(batch["input_ids"][0]),
        counts,
    )
    dist.init_process_group("nccl")
    try:
        _replay(
            args.model,
            processor,
            batch,
            counts,
            forced,
            args.max_abs_diff,
            args.max_prefill_mae,
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
