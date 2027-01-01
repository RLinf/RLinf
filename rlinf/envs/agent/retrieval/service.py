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

"""Unified retrieval and webpage-access service backing search agent environments.

Supports four pluggable backends selected automatically from config or
explicitly via ``backend``:

- ``dummy``: returns empty results without external assets (unit/smoke tests).
- ``online``: Serper search API + optional Jina Reader with persistent LRU cache.
- ``faiss``: loads a local FAISS index + JSONL corpus with micro-batched encoding.
- ``qdrant``: connects to an injected ``qdrant`` :class:`ContainerSandbox`, an
  external ``qdrant_url``, or a managed local Qdrant binary launched on
  ephemeral localhost ports and terminated cleanly on :meth:`close`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import random
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rlinf.envs.manifest import cfg_get, to_plain_data
from rlinf.envs.sandbox.base import ProcessGroupMixin, Sandbox
from rlinf.utils.logging import get_logger

logger = get_logger()

_ONLINE_ACCESS_ERROR_MSG = "The current URL cannot be searched. Please switch to a different URL and try again."


@dataclass(frozen=True)
class RetrievalHit:
    """One retrieved document passage and its source URL."""

    contents: str
    url: str = ""
    score: float | None = None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _normalize_http_url(raw: str) -> str:
    text = raw.strip().rstrip("/")
    if not text.startswith(("http://", "https://")):
        return f"http://{text}"
    return text


def _parse_json_or_mapping(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    plain = to_plain_data(raw)
    if isinstance(plain, Mapping):
        return dict(plain)
    if isinstance(plain, str):
        text = plain.strip()
        if not text:
            return {}
        parsed = json.loads(text)
        if not isinstance(parsed, Mapping):
            raise ValueError(
                f"Expected JSON object for Qdrant search params, got {type(parsed).__name__}."
            )
        return dict(parsed)
    raise ValueError(
        f"Expected mapping or JSON string for Qdrant search params, got {type(raw).__name__}."
    )


def _resolve_encoder_devices(raw_device: Any) -> list[str]:
    if raw_device is None:
        return ["cpu"]
    if isinstance(raw_device, Sequence) and not isinstance(raw_device, (str, bytes)):
        devices = [str(item).strip() for item in raw_device if str(item).strip()]
        return devices or ["cpu"]
    text = str(raw_device).strip()
    if not text:
        return ["cpu"]
    if "," in text:
        return [part.strip() for part in text.split(",") if part.strip()]
    if text in ("all", "all_cuda", "all_npu"):
        from .encoder import get_devices

        if text == "all_npu":
            return get_devices("npu")
        if text == "all_cuda":
            return get_devices("cuda")
        from rlinf.scheduler.worker.worker import Worker

        dev_type = Worker.torch_device_type or "cuda"
        return get_devices(dev_type)
    if text in ("cuda", "npu"):
        return [f"{text}:0"]
    return [text]


class _PageStore:
    """In-memory URL -> webpage content map loaded lazily from a JSONL file."""

    def __init__(self, pages_path: Path | None) -> None:
        self._pages_path: Path | None = pages_path
        self._pages: dict[str, str] = {}
        self._loaded: bool = False
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """Whether the webpage store has already been loaded into memory."""
        return self._loaded

    def ensure_loaded(self) -> None:
        """Load the JSONL webpage map once on first access."""
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            pages_path = self._pages_path
            if pages_path is not None and pages_path.is_file():
                logger.info("Loading local webpage store from %s", pages_path)
                loaded: dict[str, str] = {}
                with pages_path.open("r", encoding="utf-8") as fp:
                    for line in fp:
                        line = line.strip()
                        if not line:
                            continue
                        record = json.loads(line)
                        url = record.get("url")
                        if url is not None:
                            loaded[str(url)] = str(record.get("contents") or "")
                self._pages = loaded
                logger.info("Loaded %d webpages from %s", len(self._pages), pages_path)
            self._loaded = True

    def access(self, url: str) -> str | None:
        """Return webpage contents for ``url`` (normalizing Wikipedia PHP paths)."""
        self.ensure_loaded()
        normalized = (
            url.replace("index.php/", "index.php?title=")
            if "index.php/" in url
            else url
        )
        return self._pages.get(normalized)


class _BatchEncoder:
    """Per-device encoder with busy-gated micro-batching for concurrent async callers.

    Each encoder runs on one dedicated worker thread so PyTorch keeps a single
    CPU/OpenMP thread pool per device instead of multiplying thread pools across
    ``asyncio.to_thread`` workers. While all encoders are busy, concurrent
    arrivals accumulate in ``_pending`` and drain together as one batch as soon
    as any encoder finishes.
    """

    def __init__(
        self,
        *,
        model_name: str,
        model_path: str,
        pooling_method: str,
        max_length: int,
        use_fp16: bool,
        devices: list[str],
        max_batch_size: int = 64,
    ) -> None:
        from .encoder import DenseEncoder

        self._encoders: list[DenseEncoder] = [
            DenseEncoder(
                model_name=model_name,
                model_path=model_path,
                pooling_method=pooling_method,
                max_length=max_length,
                use_fp16=use_fp16,
                device=dev,
            )
            for dev in devices
        ]

        def _init_encoder_thread(device: Any, torch_platform: Any) -> None:
            if device.type != "cpu" and device.index is not None:
                torch_platform.set_device(device)

        self._executors: list[ThreadPoolExecutor] = [
            ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"rlinf-enc-{idx}",
                initializer=_init_encoder_thread,
                initargs=(enc.device, enc.torch_platform),
            )
            for idx, enc in enumerate(self._encoders)
        ]
        self._busy: list[bool] = [False] * len(self._encoders)
        self._rr: int = 0
        self._max_batch_size: int = max(1, int(max_batch_size))
        self._pending: deque[tuple[str, asyncio.Future[Any]]] = deque()
        self._drain_scheduled: bool = False
        self._drain_tasks: set[asyncio.Task[Any]] = set()
        self._closed: bool = False

    async def encode_one(self, query: str) -> Any:
        """Encode one query, coalescing concurrent arrivals on the same event loop."""
        if self._closed:
            raise RuntimeError("Retrieval encoder is closed.")
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending.append((query, fut))
        if not self._drain_scheduled:
            self._drain_scheduled = True
            loop.call_soon(self._dispatch)
        return await fut

    def _dispatch(self) -> None:
        self._drain_scheduled = False
        if self._closed or not self._pending:
            return
        n_encoders = len(self._encoders)
        while self._pending:
            encoder_idx: int | None = None
            for offset in range(n_encoders):
                cand = (self._rr + offset) % n_encoders
                if not self._busy[cand]:
                    encoder_idx = cand
                    self._rr = (cand + 1) % n_encoders
                    break
            if encoder_idx is None:
                return
            batch: list[tuple[str, asyncio.Future[Any]]] = []
            while self._pending and len(batch) < self._max_batch_size:
                item = self._pending.popleft()
                if not item[1].cancelled():
                    batch.append(item)
            if not batch:
                continue
            self._busy[encoder_idx] = True
            task = asyncio.create_task(self._run_batch(encoder_idx, batch))
            self._drain_tasks.add(task)
            task.add_done_callback(self._drain_tasks.discard)

    async def close(self) -> None:
        """Cancel pending encoding tasks and shut down per-encoder threads."""
        self._closed = True
        while self._pending:
            _, fut = self._pending.popleft()
            if not fut.done():
                fut.cancel()
        tasks = list(self._drain_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._drain_tasks.clear()
        for executor in self._executors:
            executor.shutdown(wait=False, cancel_futures=True)

    async def _run_batch(
        self, encoder_idx: int, batch: list[tuple[str, asyncio.Future[Any]]]
    ) -> None:
        try:
            live = [(q, fut) for q, fut in batch if not fut.cancelled()]
            if not live:
                return
            queries = [q for q, _ in live]
            loop = asyncio.get_running_loop()
            embeddings = await loop.run_in_executor(
                self._executors[encoder_idx],
                self._encoders[encoder_idx].encode,
                queries,
                True,
            )
        except asyncio.CancelledError:
            for _, fut in batch:
                if not fut.done():
                    fut.cancel()
            raise
        except BaseException as exc:
            for _, fut in batch:
                if not fut.done():
                    fut.set_exception(exc)
            return
        else:
            for idx, (_, fut) in enumerate(live):
                if not fut.done():
                    fut.set_result(embeddings[idx])
        finally:
            self._busy[encoder_idx] = False
            if self._pending and not self._closed:
                self._dispatch()


class _RetrievalBackend(ABC):
    """Abstract retrieval + webpage-access backend owned by :class:`RetrievalService`."""

    @abstractmethod
    async def search(self, query: str, topk: int) -> list[RetrievalHit]:
        """Return up to ``topk`` hits for ``query``."""

    @abstractmethod
    async def access(self, url: str) -> str | None:
        """Return webpage text for ``url``, or ``None`` if unavailable."""

    async def close(self) -> None:
        """Release any backend clients, processes, or caches."""
        return None


class _DummyBackend(_RetrievalBackend):
    """No-op retrieval backend returning empty results for smoke/unit tests."""

    async def search(self, query: str, topk: int) -> list[RetrievalHit]:
        del query, topk
        return []

    async def access(self, url: str) -> str | None:
        del url
        return None


class _OnlineBackend(_RetrievalBackend):
    """Serper search + optional Jina web-access backend with persistent LRU cache."""

    def __init__(self, cfg: Any) -> None:
        self._serper_url = "https://google.serper.dev/search"
        self._serper_api_key = os.environ.get("SERPER_API_KEY", "").strip()
        if not self._serper_api_key:
            raise RuntimeError(
                "Online retrieval requires SERPER_API_KEY to be set in the environment."
            )
        self._use_jina = bool(cfg_get(cfg, "use_jina", False))
        self._jina_api_key = os.environ.get("JINA_API_KEY", "").strip()
        if self._use_jina and not self._jina_api_key:
            raise RuntimeError(
                "Online retrieval with use_jina=True requires JINA_API_KEY to be set."
            )
        self._max_retries = max(1, int(cfg_get(cfg, "max_retries", 15)))
        self._retry_delay_base = float(cfg_get(cfg, "retry_delay_base", 5.0))
        self._search_concurrency = max(1, int(cfg_get(cfg, "search_concurrency", 20)))
        self._access_concurrency = max(1, int(cfg_get(cfg, "access_concurrency", 10)))

        cache_enabled = bool(cfg_get(cfg, "enable_cache", True))
        if cache_enabled:
            from rlinf.agents.wideseek_r1.utils.webpage import WebPageCache

            self._cache: Any = WebPageCache(
                max_size=int(cfg_get(cfg, "cache_size", 10000)),
                cache_file=str(cfg_get(cfg, "cache_file", "./webpage_cache.json")),
                save_interval=5,
            )
        else:
            self._cache = None

        self._session: Any = None
        self._search_sem: asyncio.Semaphore | None = None
        self._access_sem: asyncio.Semaphore | None = None

    async def _get_session(self) -> Any:
        import aiohttp

        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(
                limit=1000,
                limit_per_host=500,
                ttl_dns_cache=600,
                enable_cleanup_closed=True,
            )
            self._session = aiohttp.ClientSession(
                connector=connector,
                timeout=aiohttp.ClientTimeout(total=300, sock_connect=100),
                trust_env=True,
            )
        return self._session

    async def search(self, query: str, topk: int) -> list[RetrievalHit]:
        import aiohttp

        if self._search_sem is None:
            self._search_sem = asyncio.Semaphore(self._search_concurrency)
        session = await self._get_session()
        truncated_query = query[:2000]
        headers = {
            "X-API-KEY": self._serper_api_key,
            "Content-Type": "application/json",
        }
        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                if attempt > 0:
                    delay = min(
                        self._retry_delay_base * (2 ** (attempt - 1)), 300.0
                    ) + random.uniform(0, 20)
                    await asyncio.sleep(delay)
                async with self._search_sem:
                    await asyncio.sleep(0.1)
                    async with session.post(
                        self._serper_url,
                        headers=headers,
                        json={"q": truncated_query, "num": int(topk)},
                        timeout=aiohttp.ClientTimeout(total=120),
                    ) as response:
                        if response.status != 200:
                            text = await response.text()
                            raise RuntimeError(f"HTTP {response.status}: {text[:100]}")
                        data = await response.json()
                organic = data.get("organic", [])[: int(topk)]
                return [
                    RetrievalHit(
                        contents=f"{item.get('title', '')} {item.get('snippet', '')}",
                        url=str(item.get("link", "")),
                    )
                    for item in organic
                ]
            except Exception as exc:
                last_error = exc
        logger.warning(
            "Online Serper search failed for %r after %d attempts: %s",
            truncated_query[:60],
            self._max_retries,
            last_error,
        )
        return []

    async def access(self, url: str) -> str | None:
        import aiohttp

        if self._cache is not None and self._cache.has(url):
            cached = self._cache.get(url)
            if cached:
                return str(cached)
        if not (self._use_jina and self._jina_api_key):
            return _ONLINE_ACCESS_ERROR_MSG

        if self._access_sem is None:
            self._access_sem = asyncio.Semaphore(self._access_concurrency)
        session = await self._get_session()
        headers = {
            "Authorization": f"Bearer {self._jina_api_key}",
            "Content-Type": "application/json",
        }
        page = _ONLINE_ACCESS_ERROR_MSG
        fetched_ok = False
        for attempt in range(self._max_retries):
            try:
                if attempt > 0:
                    delay = min(
                        self._retry_delay_base * (2 ** (attempt - 1)), 300.0
                    ) + random.uniform(0, 20)
                    await asyncio.sleep(delay)
                async with self._access_sem:
                    async with session.get(
                        f"https://r.jina.ai/{url}",
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=200),
                    ) as response:
                        if response.status == 200:
                            text = await response.text()
                            if text:
                                page = text
                                fetched_ok = True
                            break
                        if response.status != 429:
                            page = _ONLINE_ACCESS_ERROR_MSG
                            break
                        raise RuntimeError("HTTP 429")
            except Exception:
                if attempt + 1 >= self._max_retries:
                    page = _ONLINE_ACCESS_ERROR_MSG
        if self._cache is not None and fetched_ok and page:
            self._cache.put(url, page)
        return page

    async def close(self) -> None:
        if self._cache is not None:
            self._cache.force_save()
        session = self._session
        self._session = None
        if session is not None and not session.closed:
            await session.close()


class _FaissBackend(_RetrievalBackend):
    """In-process FAISS dense retrieval backend with micro-batched encoding."""

    def __init__(
        self,
        *,
        index_path: Path,
        corpus_path: Path,
        pages_path: Path | None,
        retriever_name: str,
        retriever_model: str,
        pooling_method: str,
        query_max_length: int,
        use_fp16: bool,
        encoder_devices: list[str],
        faiss_gpu: bool,
        faiss_mmap: bool,
        faiss_nprobe: int | None,
    ) -> None:
        import faiss

        if not index_path.is_file():
            raise FileNotFoundError(f"FAISS index file not found: {index_path}")
        if not corpus_path.is_file():
            raise FileNotFoundError(f"Retrieval corpus file not found: {corpus_path}")

        logger.info("Loading FAISS index from %s (mmap=%s)", index_path, faiss_mmap)
        flags = (
            faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY
            if faiss_mmap and not faiss_gpu
            else 0
        )
        index = (
            faiss.read_index(str(index_path), flags)
            if flags
            else faiss.read_index(str(index_path))
        )
        if faiss_nprobe is not None:
            with contextlib.suppress(RuntimeError):
                faiss.ParameterSpace().set_index_parameter(
                    index, "nprobe", int(faiss_nprobe)
                )
        if faiss_gpu:
            co = faiss.GpuMultipleClonerOptions()
            co.useFloat16 = True
            co.shard = True
            index = faiss.index_cpu_to_all_gpus(index, co=co)
        self._index = index
        self._index_lock = threading.Lock()
        self._corpus = self._load_corpus(corpus_path)
        self._pages = _PageStore(pages_path)
        self._encoder = _BatchEncoder(
            model_name=retriever_name,
            model_path=retriever_model,
            pooling_method=pooling_method,
            max_length=query_max_length,
            use_fp16=use_fp16,
            devices=encoder_devices,
        )
        logger.info(
            "FAISS backend ready (%d docs, encoder_devices=%s)",
            len(self._corpus),
            encoder_devices,
        )

    @staticmethod
    def _load_corpus(corpus_path: Path) -> Any:
        try:
            import datasets

            return datasets.load_dataset(
                "json",
                data_files=str(corpus_path),
                split="train",
                num_proc=min(4, os.cpu_count() or 1),
            )
        except Exception:
            rows: list[dict[str, Any]] = []
            with corpus_path.open("r", encoding="utf-8") as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    rows.append(json.loads(line))
            return rows

    def _search_index_sync(self, vec: Any, topk: int) -> list[RetrievalHit]:
        import numpy as np

        query_mat = np.asarray(vec, dtype=np.float32)
        if query_mat.ndim == 1:
            query_mat = query_mat[None, :]
        with self._index_lock:
            scores, idxs = self._index.search(query_mat, k=int(topk))
        hits: list[RetrievalHit] = []
        n_docs = len(self._corpus)
        for score, idx in zip(scores[0].tolist(), idxs[0].tolist()):
            doc_idx = int(idx)
            if doc_idx < 0 or doc_idx >= n_docs:
                continue
            row = self._corpus[doc_idx]
            hits.append(
                RetrievalHit(
                    contents=str(row.get("contents") or row.get("text") or ""),
                    url=str(row.get("url") or ""),
                    score=float(score),
                )
            )
        return hits

    async def search(self, query: str, topk: int) -> list[RetrievalHit]:
        vec = await self._encoder.encode_one(query)
        return await asyncio.to_thread(self._search_index_sync, vec, topk)

    async def access(self, url: str) -> str | None:
        if not self._pages.is_loaded:
            await asyncio.to_thread(self._pages.ensure_loaded)
        return self._pages.access(url)

    async def close(self) -> None:
        await self._encoder.close()


@dataclass
class _ManagedQdrantProcess:
    """Refcounted local Qdrant daemon shared across same-process instances."""

    storage_path: Path
    proc: subprocess.Popen[bytes]
    stderr_file: Any
    http_url: str
    grpc_port: int
    refcount: int = 1

    def read_stderr_tail(self, max_bytes: int = 1024) -> str:
        try:
            self.stderr_file.flush()
            self.stderr_file.seek(0, os.SEEK_END)
            size = self.stderr_file.tell()
            self.stderr_file.seek(max(0, size - max_bytes))
            return self.stderr_file.read().decode("utf-8", errors="replace").strip()
        except Exception:
            return ""

    def stop(self) -> None:
        try:
            if self.proc.poll() is None:
                with contextlib.suppress(OSError):
                    self.proc.terminate()
                try:
                    self.proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    ProcessGroupMixin.terminate_pgid(self.proc.pid)
                    with contextlib.suppress(Exception):
                        self.proc.wait(timeout=2.0)
            ProcessGroupMixin.terminate_pgid(self.proc.pid)
        finally:
            with contextlib.suppress(Exception):
                self.stderr_file.close()


class _QdrantBackend(_RetrievalBackend):
    """Qdrant vector-search backend supporting sandboxed, external, or auto-launched Qdrant."""

    _MANAGED_LOCK: threading.Lock = threading.Lock()
    _MANAGED_PROCS: dict[Path, _ManagedQdrantProcess] = {}

    @staticmethod
    def _ensure_executable(path: Path) -> Path:
        if not os.access(path, os.X_OK):
            try:
                path.chmod(path.stat().st_mode | 0o111)
            except OSError as exc:
                raise PermissionError(
                    f"Qdrant binary {path} is not executable and could not be chmod +x "
                    f"({exc}); run 'chmod +x {path}' first."
                ) from exc
            if not os.access(path, os.X_OK):
                raise PermissionError(
                    f"Qdrant binary {path} is not executable; run 'chmod +x {path}' first."
                )
        return path

    @classmethod
    def _acquire_managed_proc(
        cls, qdrant_binary: Path, storage_path: Path
    ) -> _ManagedQdrantProcess:
        key = storage_path.resolve()
        stale: _ManagedQdrantProcess | None = None
        with cls._MANAGED_LOCK:
            existing = cls._MANAGED_PROCS.get(key)
            if existing is not None and existing.proc.poll() is None:
                existing.refcount += 1
                return existing
            if existing is not None:
                stale = cls._MANAGED_PROCS.pop(key, None)

            qdrant_binary = cls._ensure_executable(qdrant_binary)
            http_port = _pick_free_port()
            managed_grpc = _pick_free_port()
            while managed_grpc == http_port:
                managed_grpc = _pick_free_port()
            env = dict(os.environ)
            env["QDRANT__STORAGE__STORAGE_PATH"] = str(key)
            env["QDRANT__SERVICE__HOST"] = "127.0.0.1"
            env["QDRANT__SERVICE__HTTP_PORT"] = str(http_port)
            env["QDRANT__SERVICE__GRPC_PORT"] = str(managed_grpc)
            env.setdefault("QDRANT__TELEMETRY_DISABLED", "true")
            logger.info(
                "Starting managed Qdrant (%s) on http://127.0.0.1:%d (grpc=%d, storage=%s)",
                qdrant_binary,
                http_port,
                managed_grpc,
                key,
            )
            stderr_file = tempfile.TemporaryFile(mode="w+b")
            try:
                proc = subprocess.Popen(
                    [str(qdrant_binary)],
                    cwd=str(key.parent),
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr_file,
                    start_new_session=True,
                )
            except BaseException:
                with contextlib.suppress(Exception):
                    stderr_file.close()
                raise
            managed = _ManagedQdrantProcess(
                storage_path=key,
                proc=proc,
                stderr_file=stderr_file,
                http_url=f"http://127.0.0.1:{http_port}",
                grpc_port=managed_grpc,
            )
            cls._MANAGED_PROCS[key] = managed
        if stale is not None:
            stale.stop()
        return managed

    @classmethod
    def _release_managed_proc(cls, managed: _ManagedQdrantProcess) -> None:
        to_stop: _ManagedQdrantProcess | None = None
        with cls._MANAGED_LOCK:
            managed.refcount -= 1
            if managed.refcount <= 0:
                if cls._MANAGED_PROCS.get(managed.storage_path) is managed:
                    cls._MANAGED_PROCS.pop(managed.storage_path, None)
                to_stop = managed
        if to_stop is not None:
            to_stop.stop()

    def __init__(
        self,
        *,
        qdrant_url: str | None,
        grpc_port: int | None,
        prefer_grpc: bool,
        qdrant_binary: Path | None,
        qdrant_storage_path: Path | None,
        collection_name: str | None,
        search_param: dict[str, Any],
        quant_param: dict[str, Any] | None,
        pages_path: Path | None,
        retriever_name: str,
        retriever_model: str,
        pooling_method: str,
        query_max_length: int,
        use_fp16: bool,
        encoder_devices: list[str],
        connect_timeout_s: float = 600.0,
        optimize_timeout_s: float = 3000.0,
    ) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.http.models import Batch
        from qdrant_client.models import (
            CollectionStatus,
            QuantizationSearchParams,
            SearchParams,
        )

        # Phase 1: validate managed binary/storage paths, search params, page store,
        # and dense encoder before launching managed Qdrant so bad paths/config/models
        # fail fast without acquiring the storage lock.
        if qdrant_url is None:
            if qdrant_binary is None or not qdrant_binary.is_file():
                raise FileNotFoundError(
                    "Qdrant backend requires either an injected 'qdrant' sandbox, "
                    "'qdrant_url', or a Qdrant binary at '<corpus_dir>/qdrant/qdrant' "
                    f"or 'qdrant_binary' (got {qdrant_binary!r})."
                )
            if qdrant_storage_path is None or not qdrant_storage_path.is_dir():
                raise FileNotFoundError(
                    "Managed Qdrant backend requires an existing storage directory at "
                    f"'<corpus_dir>/qdrant/storage' or 'qdrant_storage_path' "
                    f"(got {qdrant_storage_path!r})."
                )
        if quant_param is not None:
            self._search_params = SearchParams(
                **search_param,
                quantization=QuantizationSearchParams(**quant_param),
            )
        else:
            self._search_params = SearchParams(**search_param)
        self._async_client: Any = None
        self._pages = _PageStore(pages_path)
        self._managed: _ManagedQdrantProcess | None = None
        self._prefer_grpc = bool(prefer_grpc)
        self._grpc_port = grpc_port

        # Phase 1: launch or share a managed Qdrant binary when no URL/sandbox was given.
        if qdrant_url is None:
            assert qdrant_binary is not None and qdrant_storage_path is not None
            self._managed = self._acquire_managed_proc(
                qdrant_binary, qdrant_storage_path
            )
            qdrant_url = self._managed.http_url
            self._grpc_port = self._managed.grpc_port

        self._qdrant_url = _normalize_http_url(qdrant_url)
        client_kwargs: dict[str, Any] = {
            "url": self._qdrant_url,
            "prefer_grpc": self._prefer_grpc,
            "timeout": 60,
        }
        if self._grpc_port is not None:
            client_kwargs["grpc_port"] = int(self._grpc_port)
        self._client_kwargs = client_kwargs

        # Phase 2: wait for Qdrant readiness, validate/auto-select collection, and ensure GREEN.
        sync_client: Any = None
        try:
            sync_client = QdrantClient(**client_kwargs)
            deadline = time.monotonic() + float(connect_timeout_s)
            while True:
                if self._managed is not None and self._managed.proc.poll() is not None:
                    detail = self._managed.read_stderr_tail()
                    suffix = f": {detail}" if detail else ""
                    lock_hint = (
                        f" If another Qdrant process is already locking "
                        f"{self._managed.storage_path}, run a single shared instance "
                        "per host or pass an external qdrant_url."
                    )
                    raise RuntimeError(
                        f"Managed Qdrant process exited early with code "
                        f"{self._managed.proc.returncode}{suffix}.{lock_hint}"
                    )
                try:
                    collections = [
                        c.name for c in sync_client.get_collections().collections
                    ]
                    break
                except Exception as exc:
                    if time.monotonic() >= deadline:
                        detail = (
                            self._managed.read_stderr_tail()
                            if self._managed is not None
                            else ""
                        )
                        suffix = f" (stderr: {detail})" if detail else ""
                        raise TimeoutError(
                            f"Timed out waiting {connect_timeout_s:g}s for Qdrant at "
                            f"{self._qdrant_url}: {exc}{suffix}"
                        ) from exc
                    time.sleep(1.0)

            if collection_name:
                if collection_name not in collections:
                    raise ValueError(
                        f"Qdrant collection {collection_name!r} not found at "
                        f"{self._qdrant_url}; available collections: {collections}."
                    )
                resolved_collection = collection_name
            elif len(collections) == 1:
                resolved_collection = collections[0]
            else:
                raise ValueError(
                    f"Expected qdrant_collection_name when Qdrant has {len(collections)} "
                    f"collection(s) ({collections})."
                )
            self._collection_name = resolved_collection

            coll_info = sync_client.get_collection(self._collection_name)
            if coll_info.status != CollectionStatus.GREEN:
                sync_client.upsert(
                    collection_name=self._collection_name,
                    points=Batch(ids=[], vectors=[]),
                )
                opt_deadline = time.monotonic() + float(optimize_timeout_s)
                while True:
                    coll_info = sync_client.get_collection(self._collection_name)
                    if coll_info.status == CollectionStatus.GREEN:
                        break
                    if time.monotonic() >= opt_deadline:
                        raise TimeoutError(
                            f"Timed out waiting {optimize_timeout_s:g}s for Qdrant "
                            f"collection {self._collection_name!r} to reach GREEN "
                            f"(status={coll_info.status})."
                        )
                    time.sleep(2.0)

            # Phase 3: load the encoder only after Qdrant is verified ready so startup
            # failures never leak encoder worker threads or accelerator memory.
            self._encoder = _BatchEncoder(
                model_name=retriever_name,
                model_path=retriever_model,
                pooling_method=pooling_method,
                max_length=query_max_length,
                use_fp16=use_fp16,
                devices=encoder_devices,
            )
        except BaseException:
            if sync_client is not None:
                with contextlib.suppress(Exception):
                    sync_client.close()
            self._stop_proc()
            raise
        finally:
            if sync_client is not None:
                with contextlib.suppress(Exception):
                    sync_client.close()

        logger.info(
            "Qdrant backend ready (url=%s, collection=%s, encoder_devices=%s)",
            self._qdrant_url,
            self._collection_name,
            encoder_devices,
        )

    def _stop_proc(self) -> None:
        managed = self._managed
        self._managed = None
        if managed is not None:
            self._release_managed_proc(managed)

    def _get_async_client(self) -> Any:
        if self._async_client is None:
            from qdrant_client import AsyncQdrantClient

            self._async_client = AsyncQdrantClient(**self._client_kwargs)
        return self._async_client

    async def search(self, query: str, topk: int) -> list[RetrievalHit]:
        vec = await self._encoder.encode_one(query)
        response = await self._get_async_client().query_points(
            collection_name=self._collection_name,
            query=vec.tolist(),
            limit=int(topk),
            search_params=self._search_params,
        )
        hits: list[RetrievalHit] = []
        for point in response.points:
            payload = point.payload if isinstance(point.payload, Mapping) else {}
            hits.append(
                RetrievalHit(
                    contents=str(payload.get("contents") or payload.get("text") or ""),
                    url=str(payload.get("url") or ""),
                    score=float(point.score) if point.score is not None else None,
                )
            )
        return hits

    async def access(self, url: str) -> str | None:
        if not self._pages.is_loaded:
            await asyncio.to_thread(self._pages.ensure_loaded)
        return self._pages.access(url)

    async def close(self) -> None:
        await self._encoder.close()
        client = self._async_client
        self._async_client = None
        if client is not None:
            with contextlib.suppress(Exception):
                await client.close()
        self._stop_proc()


class RetrievalService:
    """High-level retrieval service shared by ``SearchR1Env`` and ``WideSeekR1Env``."""

    def __init__(self, backend: _RetrievalBackend, *, is_dummy: bool = False) -> None:
        self._backend = backend
        self.is_dummy = bool(is_dummy)

    @classmethod
    def _resolve_qdrant_paths(
        cls, cfg: Any, corpus_dir: Path | None
    ) -> tuple[Path | None, Path | None]:
        raw_bin = cfg_get(cfg, "qdrant_binary", None)
        qdrant_bin = Path(str(raw_bin)).expanduser().resolve() if raw_bin else None
        if qdrant_bin is None and corpus_dir is not None:
            for cand in (corpus_dir / "qdrant" / "qdrant", corpus_dir / "qdrant"):
                if cand.is_file():
                    qdrant_bin = cand
                    break
        if qdrant_bin is None:
            which_bin = shutil.which("qdrant")
            if which_bin is not None:
                qdrant_bin = Path(which_bin)

        raw_storage = cfg_get(cfg, "qdrant_storage_path", None)
        storage = Path(str(raw_storage)).expanduser().resolve() if raw_storage else None
        if storage is None and corpus_dir is not None:
            for cand in (
                corpus_dir / "qdrant" / "storage",
                corpus_dir / "storage",
                corpus_dir,
            ):
                if (cand / "collections").is_dir():
                    storage = cand
                    break
        return qdrant_bin, storage

    @classmethod
    def _resolve_faiss_paths(
        cls, cfg: Any, corpus_dir: Path | None
    ) -> tuple[Path | None, Path | None]:
        raw_index = cfg_get(cfg, "index_path", None)
        index_path = Path(str(raw_index)).expanduser().resolve() if raw_index else None
        if index_path is None and corpus_dir is not None:
            for cand in (
                corpus_dir / "e5_Flat.index",
                corpus_dir / "e5.index" / "e5_Flat.index",
            ):
                if cand.is_file():
                    index_path = cand
                    break
            if index_path is None:
                matches = sorted(corpus_dir.glob("*.index"))
                for match in matches:
                    if match.is_file():
                        index_path = match
                        break

        raw_corpus = cfg_get(cfg, "corpus_path", None)
        corpus_path = (
            Path(str(raw_corpus)).expanduser().resolve() if raw_corpus else None
        )
        if corpus_path is None and corpus_dir is not None:
            for name in ("wiki_corpus.jsonl", "wiki-18.jsonl", "corpus.jsonl"):
                cand = corpus_dir / name
                if cand.is_file():
                    corpus_path = cand
                    break
        return index_path, corpus_path

    @staticmethod
    def _resolve_pages_path(cfg: Any, corpus_dir: Path | None) -> Path | None:
        raw_pages = cfg_get(cfg, "pages_path", None)
        if raw_pages:
            path = Path(str(raw_pages)).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Pages file not found: {path}")
            return path
        if corpus_dir is not None:
            cand = corpus_dir / "wiki_webpages.jsonl"
            if cand.is_file():
                return cand
        return None

    @staticmethod
    def _parse_qdrant_sandbox(sb: Sandbox) -> tuple[str, int | None, bool]:
        eps = sb.endpoints
        http_ep = eps.get("http")
        grpc_ep = eps.get("grpc")
        if http_ep:
            grpc_port: int | None = None
            if grpc_ep and ":" in grpc_ep:
                grpc_port = int(grpc_ep.rsplit(":", 1)[1])
            return _normalize_http_url(http_ep), grpc_port, grpc_port is not None
        if grpc_ep:
            grpc_port = int(grpc_ep.rsplit(":", 1)[1]) if ":" in grpc_ep else None
            return _normalize_http_url(grpc_ep), grpc_port, True
        raise ValueError(
            "Injected 'qdrant' sandbox must expose an 'http' and/or 'grpc' port "
            f"(got endpoints={eps!r})."
        )

    @classmethod
    def from_cfg(
        cls,
        cfg: Any,
        *,
        sandboxes: Mapping[str, Sandbox] | None = None,
        shard_count: int = 1,
    ) -> RetrievalService:
        """Construct the configured :class:`RetrievalService` backend from env config."""
        sbs = sandboxes or {}
        dummy_mode = bool(cfg_get(cfg, "dummy_mode", False))
        online = bool(cfg_get(cfg, "online", False))
        raw_corpus_dir = cfg_get(cfg, "corpus_dir", None)
        corpus_dir = (
            Path(str(raw_corpus_dir)).expanduser().resolve() if raw_corpus_dir else None
        )
        raw_backend = str(cfg_get(cfg, "backend", "auto") or "auto").strip().lower()

        if raw_backend == "auto":
            if dummy_mode:
                backend_name = "dummy"
            elif online:
                backend_name = "online"
            elif "qdrant" in sbs or cfg_get(cfg, "qdrant_url", None):
                backend_name = "qdrant"
            else:
                _, qdrant_storage = cls._resolve_qdrant_paths(cfg, corpus_dir)
                index_path, _ = cls._resolve_faiss_paths(cfg, corpus_dir)
                if cfg_get(cfg, "index_path", None) or (
                    index_path is not None and qdrant_storage is None
                ):
                    backend_name = "faiss"
                elif qdrant_storage is not None or cfg_get(cfg, "qdrant_binary", None):
                    backend_name = "qdrant"
                else:
                    raise ValueError(
                        "Cannot infer retrieval backend from env config; set one of "
                        "'dummy_mode: true', 'online: true', 'corpus_dir', "
                        "'index_path'+'corpus_path', 'qdrant_url', or attach a "
                        "'qdrant' sandbox."
                    )
        else:
            backend_name = raw_backend

        if backend_name == "dummy":
            return cls(_DummyBackend(), is_dummy=True)

        if backend_name == "online":
            return cls(_OnlineBackend(cfg))

        retriever_model = cfg_get(cfg, "retriever_model", None)
        if not retriever_model:
            raise ValueError(
                f"Retrieval backend {backend_name!r} requires 'retriever_model' "
                "(e.g. 'intfloat/e5-base-v2' or local model path)."
            )
        retriever_name = str(cfg_get(cfg, "retriever_name", "e5") or "e5")
        pooling_method = str(cfg_get(cfg, "pooling_method", "mean") or "mean")
        query_max_length = int(cfg_get(cfg, "query_max_length", 256))
        use_fp16 = bool(cfg_get(cfg, "use_fp16", True))
        raw_enc_dev = cfg_get(cfg, "encoder_device", None)
        if raw_enc_dev is None:
            raw_enc_dev = cfg_get(cfg, "device", None)
        encoder_devices = _resolve_encoder_devices(raw_enc_dev)
        pages_path = cls._resolve_pages_path(cfg, corpus_dir)

        if backend_name == "faiss":
            index_path, corpus_path = cls._resolve_faiss_paths(cfg, corpus_dir)
            if index_path is None or corpus_path is None:
                raise ValueError(
                    "FAISS backend requires both 'index_path' and 'corpus_path' "
                    "(or 'corpus_dir' containing an index file and corpus JSONL)."
                )
            return cls(
                _FaissBackend(
                    index_path=index_path,
                    corpus_path=corpus_path,
                    pages_path=pages_path,
                    retriever_name=retriever_name,
                    retriever_model=str(retriever_model),
                    pooling_method=pooling_method,
                    query_max_length=query_max_length,
                    use_fp16=use_fp16,
                    encoder_devices=encoder_devices,
                    faiss_gpu=bool(cfg_get(cfg, "faiss_gpu", False)),
                    faiss_mmap=bool(cfg_get(cfg, "faiss_mmap", False)),
                    faiss_nprobe=cfg_get(cfg, "faiss_nprobe", None),
                )
            )

        if backend_name == "qdrant":
            qdrant_url: str | None = cfg_get(cfg, "qdrant_url", None)
            grpc_port: int | None = cfg_get(cfg, "qdrant_grpc_port", None)
            raw_prefer_grpc = cfg_get(cfg, "qdrant_prefer_grpc", None)
            if "qdrant" in sbs and qdrant_url is None:
                qdrant_url, sb_grpc_port, sb_prefer_grpc = cls._parse_qdrant_sandbox(
                    sbs["qdrant"]
                )
                if grpc_port is None:
                    grpc_port = sb_grpc_port
                default_prefer_grpc = sb_prefer_grpc
            elif qdrant_url is None:
                default_prefer_grpc = True
            else:
                default_prefer_grpc = grpc_port is not None
            prefer_grpc = (
                default_prefer_grpc
                if raw_prefer_grpc is None
                else bool(raw_prefer_grpc)
            )
            if qdrant_url is None:
                qdrant_bin, qdrant_storage = cls._resolve_qdrant_paths(cfg, corpus_dir)
                if shard_count > 1:
                    raise ValueError(
                        f"Managed local Qdrant cannot run across {shard_count} "
                        f"EnvServer shards sharing storage directory "
                        f"{qdrant_storage!r}. Start a single shared retrieval server "
                        "with 'rlinf env serve' and pass 'env.<split>.endpoint', or "
                        "pass an external 'qdrant_url'."
                    )
            else:
                qdrant_bin, qdrant_storage = None, None
            raw_search_param = cfg_get(cfg, "qdrant_search_param", None)
            raw_quant_param = cfg_get(cfg, "qdrant_search_quant_param", None)
            search_param = _parse_json_or_mapping(raw_search_param)
            quant_param = (
                _parse_json_or_mapping(raw_quant_param)
                if raw_quant_param is not None
                else None
            )
            return cls(
                _QdrantBackend(
                    qdrant_url=str(qdrant_url) if qdrant_url is not None else None,
                    grpc_port=int(grpc_port) if grpc_port is not None else None,
                    prefer_grpc=prefer_grpc,
                    qdrant_binary=qdrant_bin,
                    qdrant_storage_path=qdrant_storage,
                    collection_name=cfg_get(cfg, "qdrant_collection_name", None),
                    search_param=search_param,
                    quant_param=quant_param,
                    pages_path=pages_path,
                    retriever_name=retriever_name,
                    retriever_model=str(retriever_model),
                    pooling_method=pooling_method,
                    query_max_length=query_max_length,
                    use_fp16=use_fp16,
                    encoder_devices=encoder_devices,
                    connect_timeout_s=float(
                        cfg_get(cfg, "qdrant_connect_timeout_s", 600.0)
                    ),
                )
            )

        raise ValueError(
            f"Unknown retrieval backend {backend_name!r}; expected one of "
            "('auto', 'dummy', 'online', 'faiss', 'qdrant')."
        )

    async def search(self, query: str, topk: int) -> list[RetrievalHit]:
        """Execute a retrieval query and return up to ``topk`` hits."""
        return await self._backend.search(query, topk)

    async def access(self, url: str) -> str | None:
        """Fetch webpage content for ``url``."""
        return await self._backend.access(url)

    async def close(self) -> None:
        """Release all backend clients and managed subprocesses."""
        await self._backend.close()
