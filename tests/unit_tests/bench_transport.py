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
* ``connection``: RLinf auto-negotiated 2-rank ``Connection`` (UDS+SHM / TCP on
  the CPU plane; CUDA IPC / multi-vendor CCL on the accelerator plane).
* ``gloo-baseline``: Standalone ``ProcessGroupGloo`` CPU tensor baseline.
* ``cpu-group``: RLinf zero-Gloo ``CPUTensorGroup`` (UDS+SHM / zero-copy TCP).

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
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from rlinf.scheduler import (
    AccelPlane,
    HTTPClient,
    HTTPServer,
)

_SIZE_UNITS = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3}

_ALL_TRANSPORTS = (
    "http-json-list",
    "http-pickle-b64",
    "http-frame",
    "http-frame-lz4",
    "ws-stream",
    "connection",
    "gloo-baseline",
    "cpu-group",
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
    "connection": "auto-plane",
    "gloo-baseline": "intra/cross",
    "cpu-group": "intra/cross",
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
) -> None:
    """Run the benchmark HTTPServer (supporting Connection, WS, RLF1, and JSON)."""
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

    srv = HTTPServer(
        host=host,
        port=port,
        device=device,
    )
    srv_lz4 = HTTPServer(
        host=host,
        port=0,
        compression="lz4",
        device=device,
    )

    async def _fetch_frame(payload: dict[str, Any]) -> Any:
        return _get_payload(int(payload["size"]))

    async def _fetch_pickle_b64(body: dict[str, Any]) -> dict[str, Any]:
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

    async def _health() -> dict[str, Any]:
        return {
            "status": "ok",
            "device": str(device),
            "lz4_port": srv_lz4.port,
            "transport": srv.transport_capabilities(),
        }

    srv.get("/health", _health)
    srv.post("/fetch_pickle_b64", _fetch_pickle_b64)
    srv.post("/fetch", _fetch_frame)
    srv_lz4.post("/fetch", _fetch_frame)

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
    local_device: torch.device | None = None,
) -> list[BenchResult]:
    results: list[BenchResult] = []
    async with HTTPClient(endpoint, transport="http-json") as meta_cli:
        health = await meta_cli.get("/health")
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
            import aiohttp

            async with aiohttp.ClientSession(trust_env=False) as session:
                req = {"size": size_bytes, "action": req_action_small.tolist()}
                for _ in range(min(warmup, 2)):
                    async with session.post(f"{endpoint}/fetch", json=req) as resp:
                        await resp.json()
                ts = []
                for _ in range(json_iters):
                    t0 = time.perf_counter()
                    async with session.post(f"{endpoint}/fetch", json=req) as resp:
                        resp_json = await resp.json()
                    _ = {
                        k: torch.tensor(v, dtype=torch.float32)
                        for k, v in resp_json["tensors"].items()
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
            async with HTTPClient(endpoint, transport="http-json") as cli:
                for _ in range(min(warmup, 3)):
                    req_b64 = base64.b64encode(
                        pickle.dumps({"size": size_bytes, "action": req_action_small})
                    ).decode("ascii")
                    r = await cli.post("/fetch_pickle_b64", {"payload_b64": req_b64})
                    _ = pickle.loads(base64.b64decode(r["payload_b64"]))
                ts = []
                for _ in range(eff_iters):
                    t0 = time.perf_counter()
                    req_b64 = base64.b64encode(
                        pickle.dumps({"size": size_bytes, "action": req_action_small})
                    ).decode("ascii")
                    r = await cli.post("/fetch_pickle_b64", {"payload_b64": req_b64})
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

        # 3. RLinf zero-pickle HTTP / WS / auto-negotiated 2-rank Connection
        tier_map = [
            ("http-frame", "http-frame", endpoint, "none"),
            ("ws-stream", "ws-stream", endpoint, "none"),
            ("connection", "connection", endpoint, "none"),
        ]
        if lz4_url:
            tier_map.insert(
                1,
                (
                    "http-frame-lz4",
                    "http-frame",
                    lz4_url,
                    "lz4",
                ),
            )

        for label, mode, url, comp in tier_map:
            if label not in selected:
                continue
            try:
                async with HTTPClient(
                    url,
                    transport=mode,
                    compression=comp,
                    device=local_device,
                ) as cli:
                    req = {"size": size_bytes, "action": req_action_small}
                    for _ in range(warmup):
                        await cli.post("/fetch", req)
                    if local_device is not None and local_device.type != "cpu":
                        AccelPlane.sync_current_stream(local_device)
                    ts = []
                    for _ in range(eff_iters):
                        t0 = time.perf_counter()
                        out = await cli.post("/fetch", req)
                        if local_device is not None and local_device.type != "cpu":
                            AccelPlane.sync_current_stream(local_device)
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
    """Benchmark cross-process CPU tensor channels (Gloo baseline vs CPUTensorGroup)."""
    if backend == "gloo":
        import torch.distributed as dist

        if not (
            dist.is_available()
            and dist.is_gloo_available()
            and hasattr(dist, "ProcessGroupGloo")
        ):
            return []
    elif backend != "cpu-group":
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
    from rlinf.scheduler import CPUTensorGroup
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
    raise ValueError(f"Unsupported backend {backend}")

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
    server_dev = "cpu"
    client_dev = "cpu"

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


@dataclass
class _BenchPayloadPart:
    group_id: int
    traj_index: int
    turn_index: int
    input_ids: list[int]
    output_ids: list[int]
    logprobs: list[float] | None
    finish_reason: dict[str, Any]
    image_hashes: list[str] | None = None


@dataclass
class _BenchGroupPayload:
    group_id: int
    parts: list[_BenchPayloadPart]
    image_blobs: dict[str, bytes]


@dataclass
class _BenchEmbodiedStep:
    step_id: int
    done: bool
    reward: float
    rgb: torch.Tensor
    depth: torch.Tensor
    proprio: torch.Tensor


@dataclass
class _BenchEmbodiedRollout:
    episode_id: int
    task_name: str
    steps: list[_BenchEmbodiedStep]


def _build_rlinf_workload(name: str) -> tuple[Any, int]:
    """Construct one of the 5 canonical RLinf regression benchmark payloads."""
    if name == "json-rpc-1kb":
        payload = {
            "session_id": "sess_0123456789abcdef",
            "group_id": 42,
            "traj_index": 3,
            "task_name": "osworld_chrome_bookmarks",
            "sampling_params": {
                "temperature": 1.0,
                "top_p": 0.95,
                "max_new_tokens": 512,
                "stop_token_ids": [151645, 151643],
            },
            "meta": {f"k{i}": f"value_{i:04d}_padding" for i in range(24)},
        }
        return payload, len(json.dumps(payload).encode("utf-8"))

    if name == "state-dict-512":
        sd: OrderedDict[str, torch.Tensor] = OrderedDict()
        total = 0
        for i in range(512):
            shape = (256, 256) if i % 16 == 0 else (64, 64)
            t = torch.arange(math.prod(shape), dtype=torch.bfloat16).reshape(shape)
            sd[f"layers.{i // 8}.param_{i % 8}"] = t
            total += t.numel() * t.element_size()
        return sd, total

    if name == "embodied-rollout":
        steps = []
        total = 0
        for s in range(16):
            rgb = torch.randint(0, 255, (224, 224, 3), dtype=torch.uint8)
            depth = torch.randn((224, 224), dtype=torch.float32)
            proprio = torch.randn((32,), dtype=torch.float32)
            total += (
                rgb.numel() * rgb.element_size()
                + depth.numel() * depth.element_size()
                + proprio.numel() * proprio.element_size()
            )
            steps.append(
                _BenchEmbodiedStep(
                    step_id=s,
                    done=(s == 15),
                    reward=float(s == 15),
                    rgb=rgb,
                    depth=depth,
                    proprio=proprio,
                )
            )
        return _BenchEmbodiedRollout(
            episode_id=7, task_name="pick_cube", steps=steps
        ), total

    if name == "agentic-group-payload":
        # 160 parts (~508k ints + ~15k floats) + 60 realistic 320 KiB PNG-like blobs (~19 MiB).
        blobs: dict[str, bytes] = {}
        hashes: list[str] = []
        total = 0
        base_pattern = bytes(range(256)) * 1280  # 320 KiB
        for idx in range(60):
            h = f"{idx:064x}"
            blob = idx.to_bytes(4, "little") + base_pattern[4:]
            blobs[h] = blob
            hashes.append(h)
            total += len(blob)
        parts: list[_BenchPayloadPart] = []
        for traj in range(8):
            for turn in range(20):
                prompt_len = 800 + turn * 250
                out_len = 96
                parts.append(
                    _BenchPayloadPart(
                        group_id=42,
                        traj_index=traj,
                        turn_index=turn,
                        input_ids=list(range(prompt_len)),
                        output_ids=list(range(1000, 1000 + out_len)),
                        logprobs=[-0.25] * out_len,
                        finish_reason={"type": "stop", "matched": 151645},
                        image_hashes=[
                            hashes[(traj * 7 + t) % 60] for t in range(min(turn + 1, 6))
                        ],
                    )
                )
        return _BenchGroupPayload(group_id=42, parts=parts, image_blobs=blobs), total

    if name == "numpy-cross-proc":
        arrs = {
            f"obs_{i}": np.arange(512 * 512, dtype=np.float32).reshape(512, 512)
            for i in range(16)
        }
        total = sum(a.nbytes for a in arrs.values())
        return {"step": 100, "arrays": arrs, "meta": {"env": "sim"}}, total

    raise ValueError(f"Unknown RLinf workload {name!r}.")


def _run_rlinf_workloads_suite(*, warmup: int, iters: int) -> None:
    """Run all 5 canonical RLinf workloads comparing Connection vs Gloo+pickle."""
    workloads = (
        "json-rpc-1kb",
        "state-dict-512",
        "embodied-rollout",
        "agentic-group-payload",
        "numpy-cross-proc",
    )
    worker_src = r"""
import json, os, pickle, sys, time
from datetime import timedelta
import torch
import torch.distributed as dist

cfg = json.loads(os.environ["BENCH_WL_CFG"])
sys.path.insert(0, cfg["bench_dir"])
import bench_transport as bt

role = cfg["role"]
backend = cfg["backend"]
wl = cfg["workload"]
port = int(cfg["port"])
warmup = int(cfg["warmup"])
iters = int(cfg["iters"])
rank = 0 if role == "sender" else 1
peer = 1 - rank

payload, nbytes = bt._build_rlinf_workload(wl) if role == "sender" else (None, 0)
store = dist.TCPStore("127.0.0.1", port, 2, is_master=(rank == 0), timeout=timedelta(seconds=60))

if backend == "gloo-pickle":
    pg = dist.ProcessGroupGloo(store, rank, 2, timeout=timedelta(seconds=60))
    ack = torch.tensor([1], dtype=torch.int32)
    ts = []
    for step in range(warmup + iters):
        tag = 1000 + step * 10
        if role == "sender":
            t0 = time.perf_counter()
            raw = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
            sz = torch.tensor([len(raw)], dtype=torch.int64)
            pg.send([sz], peer, tag).wait()
            if raw:
                pg.send([torch.frombuffer(bytearray(raw), dtype=torch.uint8)], peer, tag + 1).wait()
            ack_buf = torch.empty((1,), dtype=torch.int32)
            pg.recv([ack_buf], peer, tag + 2).wait()
            dt = (time.perf_counter() - t0) * 1000.0
            if step >= warmup:
                ts.append(dt)
        else:
            sz = torch.empty((1,), dtype=torch.int64)
            pg.recv([sz], peer, tag).wait()
            n = int(sz.item())
            buf = torch.empty((n,), dtype=torch.uint8)
            if n:
                pg.recv([buf], peer, tag + 1).wait()
            _ = pickle.loads(buf.numpy().tobytes())
            pg.send([ack], peer, tag + 2).wait()
    if role == "sender":
        print("WL_JSON:" + json.dumps({"nbytes": nbytes, "ts": ts}))
else:
    from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.scheduler.transport import SocketStreamIO
    host_id = SocketStreamIO.get_host_id()
    spec = ConnectionSpec(
        name=f"bench_wl_{wl}_{port}",
        master_addr="127.0.0.1",
        master_port=port,
        peers=(
            PeerSpec(rank=0, name="s", ip="127.0.0.1", host_id=host_id, accelerator_type=AcceleratorType.NO_ACCEL),
            PeerSpec(rank=1, name="r", ip="127.0.0.1", host_id=host_id, accelerator_type=AcceleratorType.NO_ACCEL),
        ),
    )
    conn = Connection(spec, rank=rank, store=store, start_work_queues=False, local_device=None)
    try:
        ts = []
        for step in range(warmup + iters):
            if role == "sender":
                t0 = time.perf_counter()
                conn.send(payload)
                _ = conn.recv()
                dt = (time.perf_counter() - t0) * 1000.0
                if step >= warmup:
                    ts.append(dt)
            else:
                _ = conn.recv()
                conn.send(1)
        if role == "sender":
            print("WL_JSON:" + json.dumps({"nbytes": nbytes, "ts": ts}))
    finally:
        conn.close()
"""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    bench_dir = os.path.dirname(os.path.abspath(__file__))
    env_base = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env_base["PYTHONPATH"] = f"{repo_root}:{env_base.get('PYTHONPATH', '')}".rstrip(":")

    print(
        "\n=== RLinf 5-Workload Performance Invariant Suite (Connection vs Gloo+pickle, intra-node) ==="
    )
    header = (
        f"{'Workload':<22} | {'Size':>8} | {'gloo-pickle p50':>15} | "
        f"{'Connection p50':>15} | {'Speedup':>9}"
    )
    print(header)
    print("-" * len(header))
    for wl in workloads:
        eff_iters = iters if wl == "json-rpc-1kb" else min(iters, 15)
        scores: dict[str, tuple[int, float]] = {}
        for backend in ("gloo-pickle", "connection"):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            common = {
                "backend": backend,
                "workload": wl,
                "port": port,
                "warmup": min(warmup, 3),
                "iters": eff_iters,
                "bench_dir": bench_dir,
            }
            p_s = subprocess.Popen(
                [sys.executable, "-c", worker_src],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=dict(
                    env_base, BENCH_WL_CFG=json.dumps({**common, "role": "sender"})
                ),
            )
            p_r = subprocess.Popen(
                [sys.executable, "-c", worker_src],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=dict(
                    env_base, BENCH_WL_CFG=json.dumps({**common, "role": "receiver"})
                ),
            )
            out_s, err_s = p_s.communicate(timeout=180)
            _, err_r = p_r.communicate(timeout=180)
            if p_s.returncode != 0 or p_r.returncode != 0:
                raise RuntimeError(
                    f"Workload {wl} ({backend}) failed:\nsender: {err_s}\nreceiver: {err_r}"
                )
            parsed = next(
                json.loads(line[len("WL_JSON:") :])
                for line in out_s.splitlines()
                if line.startswith("WL_JSON:")
            )
            scores[backend] = (parsed["nbytes"], statistics.median(parsed["ts"]))
        nbytes, gloo_p50 = scores["gloo-pickle"]
        _, conn_p50 = scores["connection"]
        sz_str = (
            f"{nbytes / (1024**2):.1f}MB"
            if nbytes >= 1024**2
            else f"{nbytes / 1024:.1f}KB"
        )
        print(
            f"{wl:<22} | {sz_str:>8} | {gloo_p50:>12.2f} ms | "
            f"{conn_p50:>12.2f} ms | {gloo_p50 / conn_p50:>8.2f}x"
        )
    print("-" * len(header))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark RLinf transport layers (intra-node & cross-host)."
    )
    parser.add_argument(
        "--suite",
        choices=("tiers", "rlinf-workloads"),
        default="tiers",
        help="tiers: sweep payload sizes across transport tiers; rlinf-workloads: 5 canonical RLinf workloads vs Gloo+pickle.",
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
    args = parser.parse_args()

    if args.suite == "rlinf-workloads":
        _run_rlinf_workloads_suite(warmup=args.warmup, iters=args.iters)
        return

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
                local_device=device,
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
                local_device=device,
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

    _print_table(
        results,
        f"RLinf Transport Benchmark (server_device={health['device']}, "
        f"num_tensors={args.num_tensors}, compressible={args.compressible})",
    )


if __name__ == "__main__":
    main()
