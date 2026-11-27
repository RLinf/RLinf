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

"""SGLang external span processor, HF image parity, and worker launch."""

import asyncio
import importlib.util
import io
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_multimodal_processor_env_and_server_backend(monkeypatch):
    pytest.importorskip("sglang")
    import subprocess

    from omegaconf import OmegaConf

    from rlinf.hybrid_engines.sglang.multimodal import (
        EXTERNAL_MM_PROCESSOR_PACKAGE,
        ensure_multimodal_processor_env,
    )
    from rlinf.workers.rollout.sglang.backends import SGLangServerBackend

    subprocess.check_call(
        [
            sys.executable,
            "-c",
            "import sys, rlinf.hybrid_engines.sglang.multimodal as m, "
            "rlinf.hybrid_engines.sglang.multimodal.qwen_vl as q; "
            "bad=[k for k in sys.modules if k=='sglang' or k.startswith(('sglang.', 'flashinfer.', 'flashinfer'))]; "
            "assert not bad, bad",
        ]
    )

    monkeypatch.delenv("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE", raising=False)
    for ver in ("0.5.12.post1", "0.5.22"):
        ensure_multimodal_processor_env(ver)
    assert (
        os.environ["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"]
        == EXTERNAL_MM_PROCESSOR_PACKAGE
    )
    with pytest.raises(ValueError, match="0.5.12.post1"):
        ensure_multimodal_processor_env("0.5.4")
    monkeypatch.setenv("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE", "other.external.pkg")
    with pytest.raises(ValueError, match="SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"):
        ensure_multimodal_processor_env("0.5.12.post1")

    cfg = OmegaConf.create(
        {
            "rollout": {
                "rollout_backend": "sglang",
                "sglang": {"align_multimodal_inputs": True},
            },
            "session_server": {"enable": True, "engine_keep_alive_s": 120},
        }
    )
    backend = SGLangServerBackend(
        server_args={"model_path": "/model"},
        rlinf_ctx=SimpleNamespace(cfg=cfg),
        acquire_free_port=lambda: 12345,
        log_info=lambda msg: None,
        log_error=lambda msg: None,
    )
    assert backend._build_server_extra_env(session_server_enabled=True) == {
        "SGLANG_TIMEOUT_KEEP_ALIVE": "120",
        "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE": EXTERNAL_MM_PROCESSOR_PACKAGE,
    }


def test_pin_bundled_cudart_handles_namespace_package(tmp_path, monkeypatch):
    import types

    pytest.importorskip("sglang")
    from rlinf.workers.rollout.sglang.process import _pin_bundled_cudart

    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    nvidia_pkg, cuda_rt = (
        types.ModuleType("nvidia"),
        types.ModuleType("nvidia.cuda_runtime"),
    )
    cuda_rt.__file__, cuda_rt.__path__ = (
        None,
        [str(tmp_path), str(tmp_path / "missing")],
    )
    nvidia_pkg.cuda_runtime = cuda_rt
    monkeypatch.setitem(sys.modules, "nvidia", nvidia_pkg)
    monkeypatch.setitem(sys.modules, "nvidia.cuda_runtime", cuda_rt)
    monkeypatch.setenv("LD_LIBRARY_PATH", f"/existing:{lib_dir}:/tail")

    _pin_bundled_cudart()
    assert os.environ["LD_LIBRARY_PATH"] == f"{lib_dir}:/existing:/tail"


def _make_synthetic_qwen35_model_dir(target_dir: Path) -> str:
    """Create a tiny weight-free Qwen3.5 config + processor dir for CI."""
    from tokenizers import Tokenizer, decoders
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen2VLImageProcessor,
        Qwen2VLVideoProcessor,
        Qwen3_5Config,
        Qwen3VLProcessor,
    )

    tokens = [
        "<unk>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|video_pad|>",
        "A",
        "B",
    ]
    tok = Tokenizer(
        WordLevel(vocab={t: i for i, t in enumerate(tokens)}, unk_token="<unk>")
    )
    tok.pre_tokenizer, tok.decoder = Whitespace(), decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        pad_token="<unk>",
        additional_special_tokens=tokens[1:5],
    )
    Qwen3VLProcessor(
        Qwen2VLImageProcessor(), tokenizer, video_processor=Qwen2VLVideoProcessor()
    ).save_pretrained(target_dir)
    Qwen3_5Config(
        architectures=["Qwen3_5ForConditionalGeneration"],
        vision_start_token_id=1,
        image_token_id=2,
        vision_end_token_id=3,
        video_token_id=4,
    ).save_pretrained(target_dir)
    return str(target_dir)


@pytest.fixture
def qwen_image_processor(tmp_path, monkeypatch):
    """Real SGLang/HF preprocessing using a local model or tiny CI config."""
    pytest.importorskip("sglang.srt.multimodal.processors.qwen_vl")
    from transformers import AutoConfig, AutoProcessor

    from rlinf.hybrid_engines.sglang.multimodal.processors.qwen_vl import (
        AlignedQwenVLProcessor,
    )

    model_path = os.environ.get("RLINF_QWEN35_MODEL") or os.environ.get(
        "RLINF_TEST_QWEN_VL_MODEL"
    )
    if not model_path:
        pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")
        model_path = _make_synthetic_qwen35_model_dir(tmp_path / "qwen35-synth")
    hf = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    server = SimpleNamespace(
        mm_process_config={},
        skip_tokenizer_init=True,
        disable_fast_image_processor=True,
        keep_mm_feature_on_device=False,
        tokenizer_worker_num=1,
    )
    if importlib.util.find_spec("sglang.srt.runtime_context") is not None:
        from sglang.srt import runtime_context
        from sglang.srt.server_args import ServerArgs

        server = ServerArgs(
            model_path=model_path,
            mm_process_config={},
            skip_tokenizer_init=True,
            disable_fast_image_processor=True,
            mm_preprocess_cache_size_mb=0,
        )
        ctx = runtime_context.RuntimeContext(runtime_context.ParallelContext())
        ctx.set_server_args(server)
        monkeypatch.setattr(runtime_context, "_CONTEXT", ctx)
    processor = AlignedQwenVLProcessor(config, server, hf, "cpu", skip_mm_pool=True)
    try:
        yield processor, hf, config
    finally:
        processor.io_executor.shutdown()
        processor.cpu_executor.shutdown()


def test_process_single_image_cache_precision_and_cpu_device():
    from PIL import Image

    from rlinf.hybrid_engines.sglang.multimodal.qwen_vl import process_single_image

    class FakeImageProc:
        patch_size, merge_size = 14, 2

        def __init__(self, longest=100000):
            self.size = {"shortest_edge": 56 * 56, "longest_edge": longest}
            self.calls = []

        def preprocess(self, images, **kwargs):
            return self(images, **kwargs)

        def __call__(self, images, **kwargs):
            self.calls.append((images[0].size, kwargs))
            return {
                "pixel_values": (
                    torch.arange(256, dtype=torch.float32) / 255.0
                ).reshape(16, 16),
                "image_grid_thw": torch.tensor([[1, 4, 4]]),
            }

    buf = io.BytesIO()
    Image.new("RGB", (200, 100), "red").save(buf, format="PNG")
    raw, ip, cache = buf.getvalue(), FakeImageProc(), {}

    px1, grid1, ntok1 = process_single_image(
        raw, ip, dtype=torch.float16, cache=cache, cache_max_items=2
    )
    px2, _, _ = process_single_image(
        raw, ip, dtype=torch.float16, cache=cache, cache_max_items=2
    )
    assert px1.dtype == torch.float16 and px1 is px2 and len(ip.calls) == 1
    assert ip.calls[0][1]["device"] == "cpu"
    assert ip.calls[0][1]["size"] == {"shortest_edge": 56 * 56, "longest_edge": 100000}
    assert ntok1 == 4 and grid1.tolist() == [[1, 4, 4]]


def test_aligned_qwen_processor_parity_and_span_isolation(
    qwen_image_processor, monkeypatch
):
    from PIL import Image
    from sglang.srt.multimodal.processors import base_processor

    from rlinf.hybrid_engines.sglang.multimodal import IMAGE_SPANS_PARAM
    from rlinf.hybrid_engines.sglang.multimodal.qwen_vl import process_single_image

    processor, hf, config = qwen_image_processor
    assert processor.gpu_image_decode is False
    start, pad, end = (
        config.vision_start_token_id,
        config.image_token_id,
        config.vision_end_token_id,
    )

    def gradient_png(size, base):
        w, h = size
        img = Image.new("RGB", (w, h))
        img.putdata(
            [
                (
                    (base[0] + x * 7 + y * 3) % 256,
                    (base[1] + x * 5) % 256,
                    (base[2] + y * 11) % 256,
                )
                for y in range(h)
                for x in range(w)
            ]
        )
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    img1 = gradient_png((96, 128), (30, 80, 140))
    img2 = gradient_png((260, 64), (170, 50, 20))
    text = "A<|vision_start|><|image_pad|><|vision_end|>\n\nB"
    with Image.open(io.BytesIO(img1)) as pil_img:
        expected = hf(text=[text], images=[pil_img.convert("RGB")], return_tensors="pt")

    def req(spans=None):
        params = (
            {"custom_params": {IMAGE_SPANS_PARAM: spans}} if spans is not None else {}
        )
        return SimpleNamespace(
            video_data=None, audio_data=None, rid="req", sampling_params=params
        )

    plain_out = asyncio.run(processor.process_mm_data_async([img1], text, req()))
    assert plain_out.input_ids == expected.input_ids[0].tolist()

    # Simulate a CUDA host with fast image processor enabled; span alignment forces CPU.
    monkeypatch.setattr(processor.server_args, "disable_fast_image_processor", False)
    monkeypatch.setattr(base_processor, "_is_cpu", False, raising=False)
    monkeypatch.setattr(base_processor, "_is_npu", False, raising=False)
    seen_devices = []
    orig_hf_call = processor._processor.__call__

    def spy_call(*args, **kwargs):
        seen_devices.append(kwargs.get("device"))
        kwargs.pop("device", None)
        return orig_hf_call(*args, **kwargs)

    monkeypatch.setattr(processor._processor, "__call__", spy_call)

    ids, spans, agent_pixels, agent_grids = [], [], [], []
    for raw in (img1, img2):
        pixels, grid, width = process_single_image(raw, hf)
        agent_pixels.append(pixels)
        agent_grids.append(grid)
        ids.extend([start, pad, end])  # Literal markers between real turns.
        img_start = len(ids) + 1
        ids.extend([start, *([pad] * width), end])
        spans.append([img_start, img_start + width])

    aligned_out = asyncio.run(
        processor.process_mm_data_async([img1, img2], ids, req(spans))
    )
    assert aligned_out.input_ids == ids
    assert seen_devices and all(dev != "cuda" for dev in seen_devices)
    assert processor.server_args.disable_fast_image_processor is False
    assert [it.offsets for it in aligned_out.mm_items] == [
        [(s, e - 1)] for s, e in spans
    ]
    for it, px, gr in zip(aligned_out.mm_items, agent_pixels, agent_grids, strict=True):
        assert torch.equal(it.feature.cpu(), px) and torch.equal(
            it.image_grid_thw.cpu(), gr
        )


def test_aligned_qwen_vl_processor_offline_and_cross_version_structs(monkeypatch):
    msgspec = pytest.importorskip("msgspec")
    pytest.importorskip("sglang.srt.multimodal.processors.qwen_vl")
    from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

    from rlinf.hybrid_engines.sglang.multimodal import IMAGE_SPANS_PARAM
    from rlinf.hybrid_engines.sglang.multimodal.processors.qwen_vl import (
        AlignedQwenVLProcessor,
    )

    class ProxyFeature:
        pass

    class StructItem(msgspec.Struct):
        offsets: list[tuple[int, int]]
        feature: object
        image_grid_thw: torch.Tensor
        model_specific_data: dict = msgspec.field(default_factory=dict)

    class StructNative(msgspec.Struct):
        input_ids: list[int]
        mm_items: list[StructItem]
        mrope_positions: torch.Tensor | None = None
        mrope_position_delta: torch.Tensor | None = None
        padded_input_ids: list[int] | None = None

        @staticmethod
        def build_padded_input_ids(input_ids, mm_items):
            return [999, len(input_ids), len(mm_items)]

    processor = AlignedQwenVLProcessor.__new__(AlignedQwenVLProcessor)
    (
        processor.vision_start_token_id,
        processor.IM_TOKEN_ID,
        processor.vision_end_token_id,
    ) = 1, 2, 3
    processor.hf_config = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2)
    )
    processor.model_type = "qwen3_5"
    processor.mm_tokens = SimpleNamespace(
        video_token_id=4,
        image_token="<|image_pad|>",
        image_token_regex=re.compile(r"(?:<\|image_pad\|>)+"),
    )
    processor._tokenizer = SimpleNamespace(
        decode=lambda toks: "".join(f"t{t}" for t in toks)
    )

    ids = [1, 2, 2, 2, 2, 3, 10, 1, 2, 3, 11]
    cached_meta = {"tag": "shared"}
    native = StructNative(
        input_ids=[1, 2, 2, 2, 2, 3],
        mm_items=[
            StructItem(
                [(1, 4)],
                ProxyFeature(),
                torch.tensor([[1, 4, 4]]),
                model_specific_data=cached_meta,
            )
        ],
    )
    placed = processor._place_images(ids, [(1, 5)], native)
    assert isinstance(placed, StructNative)
    assert placed.input_ids == ids and placed.padded_input_ids == [999, 11, 1]
    assert (
        placed.mm_items[0].offsets == [(1, 4)]
        and placed.mm_items[0].model_specific_data is not cached_meta
    )
    assert placed.mrope_positions[:, 6:].tolist() == [[4, 5, 6, 7, 8]] * 3
    with pytest.raises(ValueError, match="patch width"):
        processor._place_images(ids, [(1, 3)], native)

    monkeypatch.setattr(
        QwenVLImageProcessor,
        "process_mm_data_async",
        lambda *a, **kw: asyncio.sleep(0, result=native),
    )
    req = SimpleNamespace(
        video_data=None,
        audio_data=None,
        rid="req",
        sampling_params={"custom_params": {IMAGE_SPANS_PARAM: [[1, 5]]}},
    )
    assert (
        asyncio.run(processor.process_mm_data_async([b"img"], ids, req)).input_ids
        == ids
    )
    with pytest.raises(ValueError, match="one explicit image span per image"):
        asyncio.run(processor.process_mm_data_async([b"img1", b"img2"], ids, req))
    with pytest.raises(ValueError, match="token-ID prompt"):
        asyncio.run(processor.process_mm_data_async([b"img"], "not-ids", req))


def test_sglang_worker_generate_and_send_multimodal():
    pytest.importorskip("sglang")
    from omegaconf import OmegaConf

    from rlinf.hybrid_engines.sglang.multimodal import IMAGE_SPANS_PARAM
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

    calls, outputs = [], {}

    class _FakeBackend:
        async def async_generate(
            self, input_ids, sampling_params, image_data=None, return_logprob=False
        ):
            calls.append((image_data, sampling_params))
            return {
                "output_ids": [42],
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "output_token_logprobs": [(-0.25, 42)],
                },
            }

    out_ch = SimpleNamespace(
        put=lambda item, key=None, async_op=False: (
            outputs.__setitem__(key, item)
            or SimpleNamespace(async_wait=lambda: asyncio.sleep(0))
        )
    )

    async def scenario():
        worker = SGLangWorker.__new__(SGLangWorker)
        worker._is_model_instance_entry, worker._sampling_params = True, {}
        worker._weight_version, worker._return_logprobs = 3, True
        worker._backend, worker.log_error = _FakeBackend(), lambda msg: None
        worker._cfg_rollout = OmegaConf.create(
            {"sglang": {"align_multimodal_inputs": True}}
        )

        await worker.generate_and_send(
            out_ch, "ok", [10, 11, 12], image_data=[b"png"], image_spans=[[1, 2]]
        )
        assert calls[-1][1]["custom_params"] == {
            IMAGE_SPANS_PARAM: [[1, 2]]
        } and outputs["ok"]["output_ids"] == [42]

        await worker.generate_and_send(out_ch, "bad", [1, 2], image_data=[b"raw"])
        assert "image_spans" in outputs["bad"]["error"]

        worker._cfg_rollout.sglang.align_multimodal_inputs = False
        await worker.generate_and_send(out_ch, "raw", [1, 2], image_data=[b"raw"])
        assert calls[-1][0] == [b"raw"]

    asyncio.run(scenario())


def test_sglang_server_args_forwards_parsers(monkeypatch):
    import dataclasses

    from omegaconf import OmegaConf

    pytest.importorskip("sglang.srt.server_args")
    from rlinf.workers.rollout.sglang import sglang_worker

    @dataclasses.dataclass
    class _FakeServerArgs:
        reasoning_parser: str | None = None
        tool_call_parser: str | None = None
        skip_server_warmup: bool = False

        def __init__(self, **kwargs):
            self.reasoning_parser = kwargs.get("reasoning_parser")
            self.tool_call_parser = kwargs.get("tool_call_parser")
            self.skip_server_warmup = kwargs.get("skip_server_warmup", False)

    def _worker(sglang_overrides=None):
        return SimpleNamespace(
            _cfg=SimpleNamespace(runner=SimpleNamespace(resume_dir=None)),
            _cfg_rollout=OmegaConf.create(
                {
                    "enforce_eager": False,
                    "validate_weight": False,
                    "validate_weight_first_sync": True,
                    "sync_mtp": False,
                    "model": {
                        "model_path": "/model",
                        "model_type": "qwen2.5",
                        "precision": "bf16",
                        "trust_remote_code": True,
                    },
                    "sglang": {
                        "use_torch_compile": False,
                        "torch_compile_max_bs": 4,
                        "decode_log_interval": 100,
                        "attention_backend": "triton",
                        **(sglang_overrides or {}),
                    },
                    "cuda_graph_max_bs": 4,
                    "max_running_requests": 2,
                    "tensor_parallel_size": 1,
                    "gpu_memory_utilization": 0.7,
                    "detokenize": False,
                }
            ),
            _rank=0,
            weight_reload="sync",
            acquire_free_port=lambda: 12345,
            log_on_first_rank=lambda message: None,
            log_warning=lambda message: None,
        )

    monkeypatch.setattr(sglang_worker, "ServerArgs", _FakeServerArgs)
    configured = _worker(
        {"tool_call_parser": "qwen3_coder", "reasoning_parser": "qwen3"}
    )
    args = sglang_worker.SGLangWorker._build_server_args(configured)
    assert args["tool_call_parser"] == "qwen3_coder"
    assert args["reasoning_parser"] == "qwen3"

    defaults = sglang_worker.SGLangWorker._build_server_args(_worker())
    assert defaults["tool_call_parser"] is None
    assert defaults["reasoning_parser"] is None


@pytest.mark.skipif(
    importlib.util.find_spec("sglang") is None, reason="requires SGLang"
)
def test_tokenizer_manager_handles_aborted_none_versions_in_mixed_batch(monkeypatch):
    from rlinf.hybrid_engines.sglang.common.tokenizer_manager import TokenizerManager

    seen = []
    monkeypatch.setattr(
        TokenizerManager.__mro__[1],
        "_handle_batch_output",
        lambda self, obj: seen.append(obj),
    )
    tm = object.__new__(TokenizerManager)
    tm.patch_return_output_ids = False
    active_state = SimpleNamespace(rlinf_token_versions=[1])
    tm.rid_to_state = {"ok": active_state, "aborted": None}
    recv_obj = SimpleNamespace(
        rids=["aborted", "ok"],
        customized_info={"rollout_weight_versions": [None, [2, 3]]},
    )
    tm._handle_batch_output(recv_obj)
    assert active_state.rlinf_token_versions == [1, 2, 3]
    assert recv_obj.customized_info["rollout_weight_versions"] == [None, [1, 2, 3]]
    assert seen == [recv_obj]
