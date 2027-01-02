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

"""Qdrant/FAISS retrieval encoder, batching, and EnvServer retrieval tests."""

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

RETRIEVER_DIR = (
    Path(__file__).resolve().parents[2]
    / "examples/agent/tools/search_local_server_qdrant"
)


@pytest.fixture(scope="module")
def encoder_module():
    from rlinf.envs.agent.retrieval import encoder

    return encoder


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("retriever-model")
    vocab = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "query",
        "passage",
        ":",
        "mars",
        "planet",
    ]
    (path / "vocab.txt").write_text("\n".join(vocab) + "\n")
    BertTokenizer(str(path / "vocab.txt")).save_pretrained(path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        BertModel(
            BertConfig(
                vocab_size=len(vocab),
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
            )
        ).save_pretrained(path)
    return str(path)


@pytest.fixture(params=[pytest.param("cpu", marks=pytest.mark.cpu_only), "cuda", "npu"])
def device(request, encoder_module):
    name = request.param
    if name == "npu":
        pytest.importorskip("torch_npu")
    if name != "cpu":
        backend = encoder_module.get_device_module(name)
        if not backend.is_available():
            pytest.skip(f"{name} hardware is unavailable")
        return encoder_module.get_devices(name)[0]
    return "cpu"


@pytest.mark.parametrize("device_form", ["indexed", "unindexed", "torch_device"])
def test_embeddings_preserve_query_and_passage_contract(
    encoder_module, model_path, device, device_form
):
    if device_form != "indexed":
        device = device.split(":")[0]
    if device_form == "torch_device":
        device = torch.device(device)
    encoder = encoder_module.Encoder("e5", model_path, "mean", 32, False, device)
    queries = ["mars", "mars planet"]
    query_embeddings = encoder.encode(queries)
    passage_embeddings = encoder.encode(queries, is_query=False)
    assert query_embeddings.shape == (2, 16)
    assert query_embeddings.dtype == np.float32
    assert query_embeddings.flags.c_contiguous
    assert np.isfinite(query_embeddings).all()
    np.testing.assert_allclose(np.linalg.norm(query_embeddings, axis=1), 1, atol=1e-5)
    np.testing.assert_allclose(encoder.encode("mars"), query_embeddings[:1], atol=1e-5)
    assert not np.allclose(query_embeddings, passage_embeddings)


def test_no_visible_device_fails_before_loading_model(encoder_module, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(RuntimeError, match="No cuda devices"):
        encoder_module.get_devices("cuda")


def test_batch_encoder_coalesces_concurrent_queries_and_preserves_order(model_path):
    """Busy-gated _BatchEncoder coalesces arrivals during active encode into one batch."""
    import threading
    import time

    from rlinf.envs.agent.retrieval.service import _BatchEncoder

    encoder = _BatchEncoder(
        model_name="e5",
        model_path=model_path,
        pooling_method="mean",
        max_length=32,
        use_fp16=False,
        devices=["cpu"],
        max_batch_size=8,
    )
    batch_sizes: list[int] = []
    thread_ids: set[int] = set()
    orig_encode = encoder._encoders[0].encode

    def _recording_encode(queries, is_query=True):
        batch_sizes.append(len(queries))
        thread_ids.add(threading.get_ident())
        time.sleep(0.03)
        return orig_encode(queries, is_query=is_query)

    encoder._encoders[0].encode = _recording_encode  # type: ignore[method-assign]

    async def _run():
        try:
            # First query kicks off immediately; concurrent arrivals while busy coalesce.
            first = asyncio.create_task(encoder.encode_one("mars"))
            await asyncio.sleep(0.005)
            rest = [
                asyncio.create_task(encoder.encode_one(q))
                for q in ("mars planet", "planet", "mars", "mars planet")
            ]
            results = await asyncio.gather(first, *rest)
            return results
        finally:
            await encoder.close()

    results = asyncio.run(_run())
    expected = orig_encode(["mars", "mars planet", "planet", "mars", "mars planet"])
    for idx, vec in enumerate(results):
        np.testing.assert_allclose(vec, expected[idx], atol=1e-5)
    assert batch_sizes == [1, 4], (
        f"Expected coalesced batches [1, 4], got {batch_sizes}"
    )
    assert len(thread_ids) == 1, (
        f"Expected single encoder worker thread, got {thread_ids}"
    )


def test_faiss_retrieval_and_page_access_via_env_server(model_path, tmp_path):
    """SearchR1Env and WideSeekR1Env serve a real FAISS index + webpage store over EnvServer."""
    import json

    faiss = pytest.importorskip("faiss")

    from rlinf.envs import EnvServer
    from rlinf.envs.agent.retrieval.encoder import DenseEncoder

    corpus = [
        {"contents": "Mars is a planet in the Solar System.", "url": "https://ex/mars"},
        {"contents": "Red Bull is an energy drink.", "url": "https://ex/redbull"},
    ]
    corpus_path = tmp_path / "wiki_corpus.jsonl"
    corpus_path.write_text("".join(json.dumps(row) + "\n" for row in corpus))
    pages_path = tmp_path / "wiki_webpages.jsonl"
    pages_path.write_text(
        json.dumps({"url": "https://ex/mars", "contents": "FULL-MARS-PAGE"}) + "\n"
    )
    enc = DenseEncoder("e5", model_path, "mean", 32, use_fp16=False, device="cpu")
    vecs = enc.encode([row["contents"] for row in corpus], is_query=False)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(tmp_path / "e5_Flat.index"))

    env_cfg = {
        "topk": 2,
        "corpus_dir": str(tmp_path),
        "retriever_model": model_path,
        "encoder_device": "cpu",
        "use_fp16": False,
    }

    async def _run():
        async with EnvServer.from_name("searchr1", env_cfg=env_cfg) as sr_srv:
            async with sr_srv.client() as c:
                out = await c.call_tool("search", {"keyword": "mars planet"})
                assert out.startswith("\n\n<information>\n")
                assert "[Doc 1](" in out and "[Doc 2](" in out
                assert out.endswith("\n</information>\n<think>\n")

        async with EnvServer.from_name("wideseek_r1", env_cfg=env_cfg) as ws_srv:
            async with ws_srv.client() as c:
                s_out = await c.call_tool("search", {"query": "mars", "topk": 1})
                assert s_out.startswith("[Doc 1](")
                a_out = await c.call_tool(
                    "access", {"url": "https://ex/mars", "access_token": 9}
                )
                assert a_out == "FULL-MARS"

    asyncio.run(_run())


@pytest.mark.cpu_only
def test_retrieval_service_config_validation_and_corpus_errors(tmp_path, monkeypatch):
    """Auto-detection ignores PATH qdrant without storage, missing pages_path fails fast, bad JSONL errors."""
    import shutil

    from rlinf.envs.agent.retrieval.service import RetrievalService, _FaissBackend

    # 1. qdrant binary on PATH alone must not trigger backend='qdrant' when config is empty.
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/local/bin/qdrant")
    with pytest.raises(ValueError, match="Cannot infer retrieval backend"):
        RetrievalService.from_cfg({"retriever_model": "e5"})

    # 2. Explicit nonexistent pages_path raises FileNotFoundError instead of silently serving empty pages.
    with pytest.raises(FileNotFoundError, match="Pages file not found"):
        RetrievalService._resolve_pages_path(
            {"pages_path": str(tmp_path / "missing_pages.jsonl")},
            corpus_dir=None,
        )

    # 3. Malformed JSONL corpus raises JSONDecodeError instead of shifting FAISS doc indices.
    bad_corpus = tmp_path / "bad_corpus.jsonl"
    bad_corpus.write_text('{"contents": "ok"}\nnot-json\n{"contents": "shifted"}\n')
    with pytest.raises(json.JSONDecodeError):
        _FaissBackend._load_corpus(bad_corpus)

    # 4. Explicit qdrant_prefer_grpc=False is not overwritten by an injected qdrant sandbox,
    #    external HTTP qdrant_url defaults prefer_grpc=False without grpc_port (True with grpc_port).
    from rlinf.envs import LocalSandbox
    from rlinf.envs.agent.retrieval import service as svc_mod

    captured_qdrant: dict[str, object] = {}

    class _CaptureQdrantBackend:
        def __init__(self, **kwargs):
            captured_qdrant.clear()
            captured_qdrant.update(kwargs)

    monkeypatch.setattr(svc_mod, "_QdrantBackend", _CaptureQdrantBackend)
    sb = LocalSandbox()
    sb.endpoints = {"http": "127.0.0.1:16333", "grpc": "127.0.0.1:16334"}
    RetrievalService.from_cfg(
        {"retriever_model": "e5", "qdrant_prefer_grpc": False},
        sandboxes={"qdrant": sb},
    )
    assert captured_qdrant["qdrant_url"] == "http://127.0.0.1:16333"
    assert captured_qdrant["grpc_port"] == 16334
    assert captured_qdrant["prefer_grpc"] is False

    RetrievalService.from_cfg(
        {"retriever_model": "e5", "qdrant_url": "http://127.0.0.1:55375"}
    )
    assert captured_qdrant["prefer_grpc"] is False
    RetrievalService.from_cfg(
        {
            "retriever_model": "e5",
            "qdrant_url": "http://127.0.0.1:55375",
            "qdrant_grpc_port": 37631,
        }
    )
    assert captured_qdrant["prefer_grpc"] is True

    # 5. Path discovery and external qdrant_url stay strictly read-only (never chmod unused binary),
    #    multi-shard managed local Qdrant fails fast, and _PageStore loads lazily on first access.
    import os

    corpus_dir = tmp_path / "wiki_corpus"
    qbin = corpus_dir / "qdrant" / "qdrant"
    qbin.parent.mkdir(parents=True)
    qbin.write_text("#!/bin/sh\nexit 0\n")
    qbin.chmod(0o644)
    (corpus_dir / "qdrant" / "storage" / "collections").mkdir(parents=True)
    assert not os.access(qbin, os.X_OK)
    found_bin, found_storage = RetrievalService._resolve_qdrant_paths({}, corpus_dir)
    assert found_bin == qbin
    assert found_storage == corpus_dir / "qdrant" / "storage"
    assert not os.access(qbin, os.X_OK)

    RetrievalService.from_cfg(
        {
            "qdrant_url": "http://127.0.0.1:6333",
            "corpus_dir": str(corpus_dir),
            "retriever_model": "e5",
        },
        shard_count=2,
    )
    assert not os.access(qbin, os.X_OK)
    assert captured_qdrant["qdrant_binary"] is None

    with pytest.raises(ValueError, match="Managed local Qdrant cannot run across 2"):
        RetrievalService.from_cfg(
            {"corpus_dir": str(corpus_dir), "retriever_model": "e5"},
            shard_count=2,
        )
    assert not os.access(qbin, os.X_OK)

    # End-to-end EnvServer.from_name("searchr1") forwards worker_info.group_world_size.
    from types import SimpleNamespace

    from rlinf.envs import EnvServer, ShardConfig

    async def _check_multishard_env_server() -> None:
        with pytest.raises(
            ValueError, match="Managed local Qdrant cannot run across 2"
        ):
            async with EnvServer.from_name(
                "searchr1",
                env_cfg={"corpus_dir": str(corpus_dir), "retriever_model": "e5"},
                shard=ShardConfig(
                    total_num_processes=2,
                    worker_info=SimpleNamespace(group_world_size=2),
                ),
            ):
                pass

    asyncio.run(_check_multishard_env_server())

    pages_file = corpus_dir / "wiki_webpages.jsonl"
    pages_file.write_text(
        json.dumps(
            {
                "url": "https://en.wikipedia.org/w/index.php?title=Mars",
                "contents": "Mars page text",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    store = svc_mod._PageStore(pages_file)
    assert not store.is_loaded
    assert store.access("https://en.wikipedia.org/w/index.php/Mars") == "Mars page text"
    assert store.is_loaded

    # 6. _OnlineBackend.access() does not persist transient Jina failure messages into WebPageCache.
    import aiohttp
    from aiohttp import web

    monkeypatch.setenv("SERPER_API_KEY", "test-serper")
    monkeypatch.setenv("JINA_API_KEY", "test-jina")

    async def _test_online_cache_no_poison() -> None:
        async def _fail_handler(_request):
            return web.Response(status=500, text="upstream down")

        app = web.Application()
        app.router.add_get("/{tail:.*}", _fail_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            cache_file = tmp_path / "webpage_cache.json"
            backend = svc_mod._OnlineBackend(
                {
                    "use_jina": True,
                    "cache_file": str(cache_file),
                    "max_retries": 1,
                    "retry_delay_base": 0.01,
                }
            )
            real_session = aiohttp.ClientSession()
            orig_get = real_session.get
            real_session.get = lambda _url, **kw: orig_get(
                f"http://127.0.0.1:{port}/fail", **kw
            )
            backend._session = real_session
            try:
                out = await backend.access("https://example.org/transient-500")
                assert "cannot be searched" in out
                assert backend._cache is not None
                assert not backend._cache.has("https://example.org/transient-500")
            finally:
                await backend.close()
        finally:
            await runner.cleanup()

    asyncio.run(_test_online_cache_no_poison())


def test_qdrant_backend_managed_startup_failure_and_chmod(tmp_path, monkeypatch):
    """Managed _QdrantBackend auto-chmods its binary on launch and never leaks encoder/procs on early exit."""
    pytest.importorskip("qdrant_client")
    import os

    from rlinf.envs.agent.retrieval import service as svc_mod

    encoder_created: list[bool] = []
    monkeypatch.setattr(
        svc_mod,
        "_BatchEncoder",
        lambda **kwargs: encoder_created.append(True),
    )
    fail_qbin = tmp_path / "fail_qdrant"
    fail_qbin.write_text("#!/bin/sh\nexit 101\n")
    fail_qbin.chmod(0o644)
    assert not os.access(fail_qbin, os.X_OK)
    fail_storage = tmp_path / "qstorage"
    (fail_storage / "collections").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="exited early with code 101"):
        svc_mod._QdrantBackend(
            qdrant_url=None,
            grpc_port=None,
            prefer_grpc=True,
            qdrant_binary=fail_qbin,
            qdrant_storage_path=fail_storage,
            collection_name="wiki",
            search_param={},
            quant_param=None,
            pages_path=None,
            retriever_name="e5",
            retriever_model="e5",
            pooling_method="mean",
            query_max_length=32,
            use_fp16=False,
            encoder_devices=["cpu"],
            connect_timeout_s=2.0,
        )
    assert os.access(fail_qbin, os.X_OK)
    assert encoder_created == []
    assert not svc_mod._QdrantBackend._MANAGED_PROCS


def test_index_and_env_server_retrieval(model_path, device, tmp_path):
    """Opt in with QDRANT_TEST_URL; each run owns a separate collection."""
    import json
    import os
    import subprocess
    import uuid

    url = os.environ.get("QDRANT_TEST_URL")
    if not url or device == "cpu":
        pytest.skip("Set QDRANT_TEST_URL and provide CUDA or NPU hardware")
    qdrant = pytest.importorskip("qdrant_client")
    from rlinf.envs import EnvServer

    client = qdrant.QdrantClient(url=url)
    collection = "rlinf_retriever_test_" + uuid.uuid4().hex
    model = os.environ.get("QDRANT_TEST_MODEL", model_path)
    corpus = [
        {"contents": text, "url": f"https://example.org/{i}"}
        for i, text in enumerate(
            [
                "Mars is a planet in the Solar System.",
                "Mercury is the planet closest to the Sun.",
                "Red Bull is an energy drink.",
                "Ljubljana is the capital of Slovenia.",
            ]
        )
    ]
    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text("".join(json.dumps(row) + "\n" for row in corpus))
    try:
        built = subprocess.run(
            [
                sys.executable,
                str(RETRIEVER_DIR / "build_index.py"),
                "--device_type",
                device.split(":")[0],
                "--retriever_model",
                model,
                "--qdrant_url",
                url,
                "--qdrant_collection_name",
                collection,
                "--corpus_path",
                str(corpus_path),
                "--hnsw_config",
                "{}",
                "--build_parallel",
                "2",
                "--batch_size",
                "2",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert built.returncode == 0, built.stdout + built.stderr
        assert client.count(collection_name=collection, exact=True).count == len(corpus)

        async def _verify():
            env_cfg = {
                "topk": 2,
                "qdrant_url": url,
                "qdrant_collection_name": collection,
                "retriever_model": model,
                "encoder_device": device,
                "pages_path": str(corpus_path),
            }
            async with EnvServer.from_name("wideseek_r1", env_cfg=env_cfg) as srv:
                async with srv.client() as env:
                    out = await env.call_tool("search", {"query": "Mars", "topk": 2})
                    assert "[Doc 1](" in out and "[Doc 2](" in out
                    page = await env.call_tool("access", {"url": corpus[0]["url"]})
                    assert page == corpus[0]["contents"]
                    missing = await env.call_tool("access", {"url": "missing"})
                    assert missing == "No More Information is Found for this URL."

        asyncio.run(_verify())
    finally:
        client.delete_collection(collection_name=collection)
        client.close()
