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

"""Transport layer latency and bandwidth benchmark (intra-node and cross-host).

Compares every transport tier in ``rlinf.scheduler.transport`` against
traditional HTTP JSON and ``base64(pickle.dumps(...))`` HTTP baselines across
small (1 KB, 64 KB) and large (1 MB, 16 MB) payloads, on both CPU and
accelerator tensors, in separate OS processes.

Transport layers benchmarked:

* ``http-json-list``: Standard HTTP JSON with ``tensor.tolist()`` arrays.
* ``http-pickle-b64``: Standard HTTP JSON carrying ``base64(pickle.dumps(...))``
  (mirroring traditional Python HTTP RPC wrappers).
* ``http-frame``: RLinf zero-pickle ``RLF1`` binary frames over HTTP/1.1 POST
  with ``StagingRingBuffer`` and batched pinned D2H.
* ``http-frame-lz4``: RLinf zero-pickle ``RLF1`` with LZ4 block compression.
* ``ws-stream``: RLinf same-port multiplexed WebSocket binary ``RLF1`` stream.
* ``tcp-stream``: RLinf cross-host persistent ``TCP_NODELAY`` binary stream.
* ``uds-shm``: RLinf same-host auto-negotiated UDS + POSIX ``SHMBufferPool``.
* ``gloo-baseline``: Standalone ``ProcessGroupGloo`` CPU tensor baseline.
* ``cpu-group``: RLinf zero-Gloo ``CPUTensorGroup`` (UDS+SHM / zero-copy TCP).
* ``direct-ipc``: Zero-pickle same-host accelerator IPC channel.
* ``direct-ccl``: Stateless multi-vendor CCL GPU-to-GPU direct channel
  (zero D2H / zero H2D; requires >= 2 accelerators or 2 hosts).

Examples
--------
Run full local cross-process benchmark (auto-detects GPU if available)::

    PYTHONPATH=$(pwd) python tests/unit_tests/bench_transport.py

Run custom size sweep with multi-tensor payloads (simulating 16-tensor env step)::

    PYTHONPATH=$(pwd) python tests/unit_tests/bench_transport.py \\
        --sizes 1KB,64KB,1MB,16MB --num-tensors 16 --device cuda

Run real two-node cross-host benchmark::

    # On node 0 (server):
    PYTHONPATH=$(pwd) python tests/unit_tests/bench_transport.py \\
        --role server --host 0.0.0.0 --port 19500 --device cuda
    # On node 1 (client):
    PYTHONPATH=$(pwd) python tests/unit_tests/bench_transport.py \\
        --role client --endpoint http://<node0_ip>:19500 --sizes 1KB,64KB,1MB,16MB
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import pickle
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

import torch
from aiohttp import web

from rlinf.scheduler.transport import (
    BinaryFrameCodec,
    HTTPTransportClient,
    HTTPTransportServer,
    probe_direct_backends,
)

_SIZE_UNITS = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3}

_ALL_TRANSPORTS = (
    "http-json-list",
    "http-pickle-b64",
    "http-frame",
    "http-frame-lz4",
    "ws-stream",
    "tcp-stream",
    "uds-shm",
    "gloo-baseline",
    "cpu-group",
    "direct-ipc",
    "direct-ccl",
)


def parse_size(s: str | int) -> int:
    """Parse a binary size string such as ``'1KB'``, ``'64KB'``, or ``'16MB'``."""
    if isinstance(s, int):
        return s
    text = str(s).strip().upper()
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([KMG]?B?)$", text)
    if not m:
        raise ValueError(f"Invalid size {s!r}; expected e.g. 1KB, 64KB, 1MB, 16MB.")
    val, unit = float(m.group(1)), m.group(2) or "B"
    unit = {"K": "KB", "M": "MB", "G": "GB"}.get(unit, unit)
    return int(val * _SIZE_UNITS[unit])


def format_size(nbytes: int) -> str:
    """Format byte size into a compact human-readable label."""
    if nbytes >= 1024**2 and nbytes % (1024**2) == 0:
        return f"{nbytes // (1024**2)}MB"
    if nbytes >= 1024 and nbytes % 1024 == 0:
        return f"{nbytes // 1024}KB"
    return f"{nbytes}B"


def _accelerator_available() -> bool:
    accel = getattr(torch, "accelerator", None)
    return bool(
        accel is not None
        and callable(getattr(accel, "is_available", None))
        and accel.is_available()
    )


def _accelerator_count() -> int:
    accel = getattr(torch, "accelerator", None)
    if accel is not None and callable(getattr(accel, "device_count", None)):
        return int(accel.device_count())
    return 0


def _current_accel_type() -> str | None:
    accel = getattr(torch, "accelerator", None)
    if accel is not None and callable(getattr(accel, "is_available", None)):
        try:
            if accel.is_available():
                return str(accel.current_accelerator().type)
        except Exception:
            pass
    return None


def _resolve_device(device_arg: str, index: int = 0) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "auto":
        dev_type = _current_accel_type()
        if dev_type is not None:
            return torch.device(f"{dev_type}:{index}")
        return torch.device("cpu")
    return torch.device(
        f"{device_arg}:{index}" if ":" not in device_arg else device_arg
    )


def _sync_device(device: torch.device) -> None:
    if device.type == "cpu":
        return
    accel = getattr(torch, "accelerator", None)
    if accel is not None and callable(getattr(accel, "synchronize", None)):
        accel.synchronize(device)


def make_payload(
    size_bytes: int,
    *,
    num_tensors: int,
    device: torch.device,
    compressible: bool = False,
) -> dict[str, Any]:
    """Construct a structured dict payload totaling ``size_bytes`` across tensors."""
    per_tensor_bytes = max(4, size_bytes // max(1, num_tensors))
    per_tensor_elems = max(1, per_tensor_bytes // 4)
    tensors: dict[str, torch.Tensor] = {}
    for i in range(num_tensors):
        if compressible:
            # Structured / partially sparse data resembling synthetic obs/images.
            t = torch.zeros(per_tensor_elems, dtype=torch.float32, device=device)
            t[::8] = float(i + 1)
        else:
            t = torch.arange(per_tensor_elems, dtype=torch.float32, device=device) * (
                0.01 * (i + 1)
            )
        tensors[f"t{i}"] = t
    return {
        "step": 42,
        "done": False,
        "reward": 1.25,
        "tensors": tensors,
    }


_TRANSPORT_SCOPES: dict[str, str] = {
    "http-json-list": "intra/cross",
    "http-pickle-b64": "intra/cross",
    "http-frame": "intra/cross",
    "http-frame-lz4": "intra/cross",
    "ws-stream": "intra/cross",
    "tcp-stream": "intra/cross",
    "uds-shm": "intra-only",
    "gloo-baseline": "intra/cross",
    "cpu-group": "intra/cross",
    "direct-ipc": "gpu-ipc",
    "direct-ccl": "gpu-p2p",
}


def _actual_payload_bytes(size_bytes: int, num_tensors: int) -> int:
    per_tensor_bytes = max(4, size_bytes // max(1, num_tensors))
    per_tensor_elems = max(1, per_tensor_bytes // 4)
    return per_tensor_elems * 4 * max(1, num_tensors)


@dataclass
class BenchResult:
    """Latency and throughput statistics for one (size, transport) point."""

    size_bytes: int
    transport: str
    scope: str
    p50_ms: float
    p95_ms: float
    mean_ms: float
    throughput_mbs: float
    iters: int


async def _serve_forever(
    *,
    host: str,
    port: int,
    device: torch.device,
    sizes: list[int],
    num_tensors: int,
    compressible: bool,
    shm_pool_bytes: int,
) -> None:
    """Run the benchmark HTTP + UDS/SHM + TCP-stream server."""
    payload_cache: dict[int, dict[str, Any]] = {}
    for sz in sizes:
        payload_cache[sz] = make_payload(
            sz, num_tensors=num_tensors, device=device, compressible=compressible
        )
    _sync_device(device)

    def _get_payload(size_bytes: int) -> dict[str, Any]:
        if size_bytes not in payload_cache:
            payload_cache[size_bytes] = make_payload(
                size_bytes,
                num_tensors=num_tensors,
                device=device,
                compressible=compressible,
            )
            _sync_device(device)
        return payload_cache[size_bytes]

    codec_raw = BinaryFrameCodec(compression="none")
    codec_lz4 = BinaryFrameCodec(compression="lz4", min_compress_bytes=512)

    srv = HTTPTransportServer(
        host=host,
        port=port,
        codec=codec_raw,
        shm_pool_bytes=shm_pool_bytes,
        shm_threshold_bytes=1024,
    )
    srv_lz4 = HTTPTransportServer(
        host=host,
        port=0,
        codec=codec_lz4,
        enable_uds_shm=False,
        enable_tcp_stream=False,
    )

    async def _fetch_frame(payload: dict[str, Any], request: web.Request) -> Any:
        del request
        return _get_payload(int(payload["size"]))

    async def _fetch_pickle_b64(request: web.Request) -> dict[str, Any]:
        body = await request.json()
        raw_req = body.get("payload_b64")
        if raw_req:
            req_obj = pickle.loads(base64.b64decode(raw_req))
            size_bytes = int(req_obj["size"])
        else:
            size_bytes = int(body["size"])
        out = _get_payload(size_bytes)
        cpu_out = {
            "step": out["step"],
            "done": out["done"],
            "reward": out["reward"],
            "tensors": {k: v.detach().cpu() for k, v in out["tensors"].items()},
        }
        return {"payload_b64": base64.b64encode(pickle.dumps(cpu_out)).decode("ascii")}

    async def _health(request: web.Request) -> dict[str, Any]:
        del request
        return {
            "status": "ok",
            "device": str(device),
            "lz4_port": srv_lz4.port,
            "transport": srv.transport_capabilities(),
        }

    srv.add_json_route("GET", "/health", _health)
    srv.add_json_route("POST", "/fetch_pickle_b64", _fetch_pickle_b64)
    srv.add_frame_route("/fetch", _fetch_frame)
    srv_lz4.add_frame_route("/fetch", _fetch_frame)

    async with srv_lz4:
        async with srv:
            print(f"BENCH_SERVER_READY {srv.url}", flush=True)
            await asyncio.Event().wait()


async def _bench_http_tiers(
    *,
    endpoint: str,
    sizes: list[int],
    num_tensors: int,
    warmup: int,
    iters: int,
    selected: set[str],
    scope: str,
) -> list[BenchResult]:
    results: list[BenchResult] = []
    async with HTTPTransportClient(endpoint, transport="http-json") as meta_cli:
        health = await meta_cli.get_json("/health")
    lz4_port = health.get("lz4_port")
    lz4_url: str | None = None
    if lz4_port:
        parsed_ep = urllib.parse.urlparse(endpoint)
        lz4_url = f"{parsed_ep.scheme}://{parsed_ep.hostname}:{lz4_port}"
    # Small action payload sent by client on every step (mirrors RL step request).
    req_action_small = torch.zeros((16, 8), dtype=torch.float32)

    for size_bytes in sizes:
        actual_bytes = _actual_payload_bytes(size_bytes, num_tensors)
        # Cap iterations on huge payloads so slow baselines finish promptly.
        eff_iters = iters if size_bytes <= 1024 * 1024 else min(iters, 15)
        json_iters = (
            eff_iters
            if size_bytes <= 64 * 1024
            else (5 if size_bytes <= 1024 * 1024 else 2)
        )

        # 1. Plain HTTP JSON with tensor.tolist()
        if "http-json-list" in selected:
            async with HTTPTransportClient(endpoint, transport="http-json") as cli:
                req = {"size": size_bytes, "action": req_action_small.tolist()}
                for _ in range(min(warmup, 2)):
                    await cli.post_json("/fetch", req)
                ts = []
                for _ in range(json_iters):
                    t0 = time.perf_counter()
                    resp = await cli.post_json("/fetch", req)
                    _ = {
                        k: torch.tensor(v, dtype=torch.float32)
                        for k, v in resp["tensors"].items()
                    }
                    ts.append((time.perf_counter() - t0) * 1000.0)
                results.append(
                    _summarize(
                        size_bytes,
                        actual_bytes,
                        "http-json-list",
                        scope
                        if scope == "cross-host"
                        else _TRANSPORT_SCOPES["http-json-list"],
                        ts,
                    )
                )

        # 2. HTTP JSON + base64(pickle.dumps(...)) baseline
        if "http-pickle-b64" in selected:
            async with HTTPTransportClient(endpoint, transport="http-json") as cli:
                for _ in range(min(warmup, 3)):
                    req_b64 = base64.b64encode(
                        pickle.dumps({"size": size_bytes, "action": req_action_small})
                    ).decode("ascii")
                    r = await cli.post_json(
                        "/fetch_pickle_b64", {"payload_b64": req_b64}
                    )
                    _ = pickle.loads(base64.b64decode(r["payload_b64"]))
                ts = []
                for _ in range(eff_iters):
                    t0 = time.perf_counter()
                    req_b64 = base64.b64encode(
                        pickle.dumps({"size": size_bytes, "action": req_action_small})
                    ).decode("ascii")
                    r = await cli.post_json(
                        "/fetch_pickle_b64", {"payload_b64": req_b64}
                    )
                    _ = pickle.loads(base64.b64decode(r["payload_b64"]))
                    ts.append((time.perf_counter() - t0) * 1000.0)
                results.append(
                    _summarize(
                        size_bytes,
                        actual_bytes,
                        "http-pickle-b64",
                        scope
                        if scope == "cross-host"
                        else _TRANSPORT_SCOPES["http-pickle-b64"],
                        ts,
                    )
                )

        # 3. RLinf zero-pickle HTTP / WS / TCP-stream / UDS+SHM
        tier_map = [
            ("http-frame", "http-frame", endpoint, BinaryFrameCodec("none")),
            ("ws-stream", "ws-stream", endpoint, BinaryFrameCodec("none")),
            ("tcp-stream", "tcp-stream", endpoint, BinaryFrameCodec("none")),
            ("uds-shm", "shm", endpoint, BinaryFrameCodec("none")),
        ]
        if lz4_url:
            tier_map.insert(
                1,
                (
                    "http-frame-lz4",
                    "http-frame",
                    lz4_url,
                    BinaryFrameCodec("lz4", min_compress_bytes=512),
                ),
            )

        for label, mode, url, codec in tier_map:
            if label not in selected:
                continue
            if label == "uds-shm" and scope != "intra-node":
                continue
            try:
                async with HTTPTransportClient(url, codec=codec, transport=mode) as cli:
                    req = {"size": size_bytes, "action": req_action_small}
                    for _ in range(warmup):
                        await cli.post_frame("/fetch", req)
                    ts = []
                    for _ in range(eff_iters):
                        t0 = time.perf_counter()
                        out = await cli.post_frame("/fetch", req)
                        ts.append((time.perf_counter() - t0) * 1000.0)
                    assert len(out["tensors"]) == num_tensors
                    results.append(
                        _summarize(
                            size_bytes,
                            actual_bytes,
                            label,
                            scope
                            if scope == "cross-host"
                            else _TRANSPORT_SCOPES[label],
                            ts,
                        )
                    )
            except Exception as exc:
                print(f"[skip] {label} @ {format_size(size_bytes)}: {exc}")

    return results


def _bench_direct_backend(
    *,
    backend: str,
    sizes: list[int],
    num_tensors: int,
    warmup: int,
    iters: int,
    compressible: bool,
) -> list[BenchResult]:
    """Benchmark cross-process direct/collective channels (Gloo baseline, CPUTensorGroup, IPC, CCL)."""
    if backend in ("ccl", "ipc"):
        info = probe_direct_backends().get(backend)
        if info is None or not info.available:
            return []
        if backend == "ccl" and _accelerator_count() < 2:
            return []
    elif backend == "gloo":
        import torch.distributed as dist

        if not (
            dist.is_available()
            and dist.is_gloo_available()
            and hasattr(dist, "ProcessGroupGloo")
        ):
            return []

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    worker_code = """
import json, os, time, torch
from datetime import timedelta

cfg = json.loads(os.environ["BENCH_DIRECT_CFG"])
backend = cfg["backend"]
role = cfg["role"]
dev = torch.device(cfg["device"])

if backend == "gloo":
    import torch.distributed as dist
    rank = 0 if role == "server" else 1
    peer = 1 - rank
    store = dist.TCPStore("127.0.0.1", cfg["port"], 2, is_master=(rank == 0), timeout=timedelta(seconds=30))
    pg = dist.ProcessGroupGloo(store, rank, 2)
    def send_fn(ts):
        ws = [pg.send([t], peer, i) for i, t in enumerate(ts)]
        for w in ws: w.wait()
    def recv_fn(specs):
        out = [torch.empty(sh, dtype=dt) for dt, sh in specs]
        ws = [pg.recv([t], peer, i) for i, t in enumerate(out)]
        for w in ws: w.wait()
        return out
    def close_fn():
        pass
elif backend == "cpu-group":
    from rlinf.scheduler.transport import CPUTensorGroup
    rank = 0 if role == "server" else 1
    grp = CPUTensorGroup.from_init_method(
        init_method=f"tcp://127.0.0.1:{cfg['port']}",
        rank=rank, world_size=2, num_channels=1, group_name="bench_cpu_grp",
        timeout=timedelta(seconds=30),
    )
    def send_fn(ts):
        for t in ts:
            grp.send_channels[0].broadcast(t, src=rank, async_op=False)
    def recv_fn(specs):
        out = [torch.empty(sh, dtype=dt) for dt, sh in specs]
        for t in out:
            grp.recv_channels[0].broadcast(t, src=1 - rank, async_op=False)
        return out
    def close_fn():
        grp.close()
else:
    from rlinf.scheduler.transport import get_direct_backend
    ch = get_direct_backend(backend).create_channel(
        role=role, store_host="127.0.0.1", store_port=cfg["port"], device=dev
    )
    send_fn = ch.send_tensors
    recv_fn = ch.recv_tensors
    close_fn = ch.close

try:
    out_rows = []
    req_spec = [(torch.float32, (16, 8))]
    req_action = [torch.zeros((16, 8), dtype=torch.float32, device=dev)]
    for sz in cfg["sizes"]:
        eff_iters = cfg["iters"] if sz <= 1024 * 1024 else min(cfg["iters"], 15)
        n_t = cfg["num_tensors"]
        per_elems = max(1, max(4, sz // max(1, n_t)) // 4)
        specs = [(torch.float32, (per_elems,)) for _ in range(n_t)]
        if role == "server":
            tensors = [
                torch.arange(per_elems, dtype=torch.float32, device=dev) * (0.01 * (i + 1))
                for i in range(n_t)
            ]
            for _ in range(cfg["warmup"] + eff_iters):
                recv_fn(req_spec)
                send_fn(tensors)
        else:
            for _ in range(cfg["warmup"]):
                send_fn(req_action)
                recv_fn(specs)
            if dev.type != "cpu":
                accel = getattr(torch, "accelerator", None)
                if accel is not None and callable(getattr(accel, "synchronize", None)):
                    accel.synchronize(dev)
            ts = []
            for _ in range(eff_iters):
                t0 = time.perf_counter()
                send_fn(req_action)
                recv = recv_fn(specs)
                if dev.type != "cpu":
                    accel = getattr(torch, "accelerator", None)
                    if accel is not None and callable(getattr(accel, "synchronize", None)):
                        accel.synchronize(dev)
                ts.append((time.perf_counter() - t0) * 1000.0)
            assert len(recv) == n_t
            out_rows.append({"size": sz, "ts": ts})
    if role == "client":
        print("DIRECT_JSON:" + json.dumps(out_rows))
finally:
    close_fn()
"""
    dev_type = (_current_accel_type() or "cuda") if backend in ("ccl", "ipc") else "cpu"
    server_dev = f"{dev_type}:0" if backend in ("ccl", "ipc") else "cpu"
    client_dev = (
        f"{dev_type}:1"
        if backend == "ccl"
        else (f"{dev_type}:0" if backend == "ipc" else "cpu")
    )

    common = {
        "backend": backend,
        "port": port,
        "sizes": sizes,
        "num_tensors": num_tensors,
        "warmup": warmup,
        "iters": iters,
        "compressible": compressible,
    }
    env_base = dict(os.environ)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env_base["PYTHONPATH"] = f"{repo_root}:{env_base.get('PYTHONPATH', '')}".rstrip(":")

    p_srv = subprocess.Popen(
        [sys.executable, "-c", worker_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(
            env_base,
            BENCH_DIRECT_CFG=json.dumps(
                {**common, "role": "server", "device": server_dev}
            ),
        ),
    )
    p_cli = subprocess.Popen(
        [sys.executable, "-c", worker_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(
            env_base,
            BENCH_DIRECT_CFG=json.dumps(
                {**common, "role": "client", "device": client_dev}
            ),
        ),
    )
    _, err_s = p_srv.communicate(timeout=120)
    out_c, err_c = p_cli.communicate(timeout=120)
    if p_srv.returncode != 0 or p_cli.returncode != 0:
        print(f"[warn] {backend} failed:\nserver: {err_s}\nclient: {err_c}")
        return []

    parsed = None
    for line in out_c.splitlines():
        if line.startswith("DIRECT_JSON:"):
            parsed = json.loads(line[len("DIRECT_JSON:") :])
            break
    if not parsed:
        return []

    label_map = {
        "gloo": "gloo-baseline",
        "cpu-group": "cpu-group",
        "ipc": "direct-ipc",
        "ccl": "direct-ccl",
    }
    label = label_map[backend]
    scope = _TRANSPORT_SCOPES[label]
    return [
        _summarize(
            row["size"],
            _actual_payload_bytes(row["size"], num_tensors),
            label,
            scope,
            row["ts"],
        )
        for row in parsed
    ]


def _summarize(
    size_bytes: int,
    actual_bytes: int,
    transport: str,
    scope: str,
    times_ms: list[float],
) -> BenchResult:
    ordered = sorted(times_ms)
    p50 = statistics.median(ordered)
    p95_idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    p95 = ordered[p95_idx]
    mean = statistics.mean(ordered)
    mb = actual_bytes / (1024**2)
    throughput = mb / (p50 / 1000.0) if p50 > 0 else 0.0
    return BenchResult(
        size_bytes=size_bytes,
        transport=transport,
        scope=scope,
        p50_ms=p50,
        p95_ms=p95,
        mean_ms=mean,
        throughput_mbs=throughput,
        iters=len(times_ms),
    )


def _print_table(results: list[BenchResult], title: str) -> None:
    print(f"\n=== {title} ===")
    by_size: dict[int, list[BenchResult]] = {}
    for r in results:
        by_size.setdefault(r.size_bytes, []).append(r)

    header = (
        f"{'Size':<7} | {'Transport':<16} | {'Scope':<14} | "
        f"{'p50 (ms)':>9} | {'p95 (ms)':>9} | {'BW (MB/s)':>11} | {'vs pickle-b64':>13}"
    )
    print(header)
    print("-" * len(header))
    for sz, rows in sorted(by_size.items()):
        baseline = next(
            (r.p50_ms for r in rows if r.transport == "http-pickle-b64"), None
        )
        for r in rows:
            speedup = (
                f"{baseline / r.p50_ms:.2f}x" if baseline and r.p50_ms > 0 else "-"
            )
            bw_str = (
                f"{r.throughput_mbs / 1024:.2f} GB/s"
                if r.throughput_mbs >= 1024
                else f"{r.throughput_mbs:.1f} MB/s"
            )
            print(
                f"{format_size(sz):<7} | {r.transport:<16} | {r.scope:<14} | "
                f"{r.p50_ms:>9.3f} | {r.p95_ms:>9.3f} | {bw_str:>11} | {speedup:>13}"
            )
        print("-" * len(header))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark RLinf transport layers (intra-node & cross-host)."
    )
    parser.add_argument(
        "--role",
        choices=("local", "server", "client"),
        default="local",
        help="local: spawn separate server+client processes; server/client: cross-node run.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Server bind host.")
    parser.add_argument(
        "--port", type=int, default=0, help="Server bind port (0=ephemeral)."
    )
    parser.add_argument("--endpoint", help="Server HTTP URL for --role client.")
    parser.add_argument(
        "--sizes",
        default="1KB,64KB,1MB,16MB",
        help="Comma-separated payload sizes (default: 1KB,64KB,1MB,16MB).",
    )
    parser.add_argument(
        "--num-tensors",
        type=int,
        default=8,
        help="Number of tensors split across each payload dict (default: 8).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Server tensor device: auto, cpu, cuda, etc. (default: auto).",
    )
    parser.add_argument(
        "--compressible",
        action="store_true",
        help="Use structured sparse/compressible payloads to showcase LZ4 compression.",
    )
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations.")
    parser.add_argument("--iters", type=int, default=30, help="Measured iterations.")
    parser.add_argument(
        "--transports",
        default=",".join(_ALL_TRANSPORTS),
        help=f"Comma-separated transports to run (choices: {','.join(_ALL_TRANSPORTS)}).",
    )
    parser.add_argument(
        "--shm-pool-mb",
        type=int,
        default=128,
        help="Server SHMBufferPool size in MiB (default: 128).",
    )
    args = parser.parse_args()

    sizes = [parse_size(s) for s in args.sizes.split(",") if s.strip()]
    selected = {t.strip() for t in args.transports.split(",") if t.strip()}
    device = _resolve_device(args.device, index=0)

    if args.role == "server":
        asyncio.run(
            _serve_forever(
                host=args.host,
                port=args.port,
                device=device,
                sizes=sizes,
                num_tensors=args.num_tensors,
                compressible=args.compressible,
                shm_pool_bytes=args.shm_pool_mb * 1024 * 1024,
            )
        )
        return

    if args.role == "client":
        if not args.endpoint:
            raise SystemExit("--endpoint is required when --role client.")
        res = asyncio.run(
            _bench_http_tiers(
                endpoint=args.endpoint,
                sizes=sizes,
                num_tensors=args.num_tensors,
                warmup=args.warmup,
                iters=args.iters,
                selected=selected,
                scope="cross-host",
            )
        )
        _print_table(
            res,
            f"Cross-Host Transport Benchmark ({args.endpoint}, num_tensors={args.num_tensors})",
        )
        return

    # Local cross-process mode: launch a real separate server process on GPU 0 / CPU.
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--role",
        "server",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--sizes",
        args.sizes,
        "--num-tensors",
        str(args.num_tensors),
        "--device",
        args.device,
        "--shm-pool-mb",
        str(args.shm_pool_mb),
    ]
    if args.compressible:
        cmd.append("--compressible")

    env = dict(os.environ)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    srv_proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    endpoint = None
    try:
        assert srv_proc.stdout is not None
        for line in srv_proc.stdout:
            if line.startswith("BENCH_SERVER_READY "):
                endpoint = line.strip().split(" ", 1)[1]
                break
        if endpoint is None:
            err = srv_proc.stderr.read() if srv_proc.stderr else ""
            raise RuntimeError(f"Benchmark server failed to start:\n{err}")

        # Verify health before timing
        with urllib.request.urlopen(f"{endpoint}/health", timeout=5) as r:
            health = json.loads(r.read().decode())

        results = asyncio.run(
            _bench_http_tiers(
                endpoint=endpoint,
                sizes=sizes,
                num_tensors=args.num_tensors,
                warmup=args.warmup,
                iters=args.iters,
                selected=selected,
                scope="intra-node",
            )
        )
    finally:
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv_proc.kill()
            srv_proc.wait()

    for key, backend in (
        ("gloo-baseline", "gloo"),
        ("cpu-group", "cpu-group"),
    ):
        if key in selected:
            results.extend(
                _bench_direct_backend(
                    backend=backend,
                    sizes=sizes,
                    num_tensors=args.num_tensors,
                    warmup=args.warmup,
                    iters=args.iters,
                    compressible=args.compressible,
                )
            )
    if device.type != "cpu":
        for key, backend in (("direct-ipc", "ipc"), ("direct-ccl", "ccl")):
            if key in selected:
                results.extend(
                    _bench_direct_backend(
                        backend=backend,
                        sizes=sizes,
                        num_tensors=args.num_tensors,
                        warmup=args.warmup,
                        iters=args.iters,
                        compressible=args.compressible,
                    )
                )

    _print_table(
        results,
        f"RLinf Transport Benchmark (server_device={health['device']}, "
        f"num_tensors={args.num_tensors}, compressible={args.compressible})",
    )


if __name__ == "__main__":
    main()
