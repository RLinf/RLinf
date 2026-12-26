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

"""Real (zero-mock) unit and multi-process tests for scheduler Connection & Transport."""

import asyncio
import enum
import json
import os
import socket
import subprocess
import sys
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import msgpack
import numpy as np
import pytest
import torch
from aiohttp import web

from rlinf.scheduler import (
    BinaryFrameCodec,
    Cluster,
    ConnectionManager,
    ConnectionSpec,
    HTTPClient,
    HTTPServer,
    NodePlacementStrategy,
    PeerSpec,
    RPCError,
    SHMBufferPool,
    StagingRingBuffer,
    SyncHTTPClient,
    WebSocketStream,
    Worker,
)


class _CustomLeaf:
    """Arbitrary non-wire Python object exercising leaf-only pickle fallback."""

    def __init__(self, tag: str, value: int) -> None:
        self.tag = tag
        self.value = value

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _CustomLeaf)
            and self.tag == other.tag
            and self.value == other.value
        )


def _open_parent_tcp_store(*, timeout_s: float = 30.0) -> tuple[int, Any]:
    """Bind a parent-owned master TCPStore atomically on port 0 for subprocess peers.

    Subprocess peers connect as ``is_master=False, wait_for_workers=False`` so the
    listening socket stays bound across child startup with zero TOCTOU port race
    and zero rank-0 startup ordering race.
    """
    from datetime import timedelta

    import torch.distributed as dist

    master = dist.TCPStore(
        "127.0.0.1",
        0,
        None,
        is_master=True,
        timeout=timedelta(seconds=timeout_s),
        wait_for_workers=False,
    )
    return master.port, master


def _make_tcp_stores(
    world_size: int = 2, *, timeout_s: float = 20.0
) -> tuple[int, list[Any]]:
    """Bind an ephemeral-port master TCPStore atomically and open peer clients."""
    from datetime import timedelta

    import torch.distributed as dist

    timeout = timedelta(seconds=timeout_s)
    master = dist.TCPStore(
        "127.0.0.1",
        0,
        world_size,
        is_master=True,
        timeout=timeout,
        wait_for_workers=False,
    )
    port = master.port
    stores: list[Any] = [master]
    for _ in range(1, world_size):
        stores.append(
            dist.TCPStore(
                "127.0.0.1",
                port,
                world_size,
                is_master=False,
                timeout=timeout,
                wait_for_workers=False,
            )
        )
    return port, stores


@dataclass(frozen=True)
class _FrozenStep:
    step_id: int
    tensor: torch.Tensor


@dataclass(slots=True)
class _SlottedStep:
    label: str
    tensor: torch.Tensor


@dataclass
class _RegisteredInitFalse:
    a: int
    b: int = field(init=False, default=42)
    tensor: torch.Tensor = field(default_factory=lambda: torch.zeros(2))


def _cleanup_procs(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is None:
            p.kill()
            p.wait(timeout=5)


@pytest.mark.cpu_only
def test_binary_frame_codec_roundtrip_all_dtypes_and_edge_shapes():
    codec = BinaryFrameCodec()
    non_contig = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    assert not non_contig.is_contiguous()

    payload = {
        "step": 7,
        "done": False,
        "note": "ok",
        "raw": b"\x00\x01\xff",
        "empty": None,
        "coords": (1, 2, "three"),
        "tensors": {
            "u8": torch.randint(0, 255, (2, 16, 16, 3), dtype=torch.uint8),
            "bf16": torch.randn(4, 8, dtype=torch.bfloat16),
            "f16": torch.randn(4, 8, dtype=torch.float16),
            "f32": torch.randn(3, 5, dtype=torch.float32),
            "i64": torch.arange(-5, 5, dtype=torch.int64),
            "bool": torch.tensor([True, False, True], dtype=torch.bool),
            "c64": torch.complex(torch.randn(4), torch.randn(4)),
            "scalar": torch.tensor(3.5, dtype=torch.float32),
            "zero_numel": torch.empty(0, 4, dtype=torch.float32),
            "non_contig": non_contig,
        },
        "arrays": [
            np.arange(12, dtype=np.float32).reshape(3, 4),
            np.empty((0, 2), dtype=np.int32),
        ],
        "np_scalars": {
            "b": np.bool_(True),
            "i": np.int64(42),
            "f": np.float32(1.5),
        },
    }

    encoded = codec.encode(payload)
    decoded = codec.decode(encoded)

    assert decoded["step"] == 7
    assert decoded["done"] is False
    assert decoded["note"] == "ok"
    assert decoded["raw"] == b"\x00\x01\xff"
    assert decoded["empty"] is None
    assert decoded["coords"] == (1, 2, "three")
    assert decoded["np_scalars"] == {"b": True, "i": 42, "f": 1.5}

    for key, expected in payload["tensors"].items():
        actual = decoded["tensors"][key]
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert torch.equal(actual, expected)

    for expected_arr, actual_arr in zip(payload["arrays"], decoded["arrays"]):
        assert actual_arr.dtype == expected_arr.dtype
        assert actual_arr.shape == expected_arr.shape
        assert np.array_equal(actual_arr, expected_arr)


@pytest.mark.parametrize("compression", ["lz4", "zstd"])
def test_binary_frame_codec_compression_shrinks_and_restores(compression):
    raw_codec = BinaryFrameCodec(compression="none")
    comp_codec = BinaryFrameCodec(compression=compression, min_compress_bytes=64)

    img = torch.zeros((4, 64, 64, 3), dtype=torch.uint8)
    img[:, 10:20, 10:20, :] = 128
    bf16 = torch.ones((64, 64), dtype=torch.bfloat16) * 2.5
    payload = {"img": img, "bf16": bf16}

    raw_buf = raw_codec.encode(payload)
    comp_buf = comp_codec.encode(payload)
    assert len(comp_buf) < len(raw_buf) // 4

    decoded = comp_codec.decode(comp_buf)
    assert torch.equal(decoded["img"], img)
    assert torch.equal(decoded["bf16"], bf16)


def test_binary_frame_codec_custom_leaf_fallback_and_corrupt_frames():
    codec = BinaryFrameCodec()
    t = torch.arange(8, dtype=torch.float32)
    decoded = codec.decode(codec.encode({"leaf": _CustomLeaf("x", 1), "t": t}))
    assert decoded["leaf"] == _CustomLeaf("x", 1)
    assert torch.equal(decoded["t"], t)

    strict_codec = BinaryFrameCodec(strict_types=True)
    with pytest.raises(TypeError):
        strict_codec.encode({"bad": _CustomLeaf("x", 1)})

    with pytest.raises(ValueError, match="too short"):
        codec.decode(b"RLF")

    with pytest.raises(ValueError, match="Invalid binary frame magic"):
        codec.decode(b"NOPE\x00\x00\x00\x00")

    valid = codec.encode({"t": torch.ones(4, dtype=torch.float32)})
    with pytest.raises(ValueError, match="out of bounds"):
        codec.decode(valid[:-4])


def test_codec_dataclass_and_torch_metadata_roundtrip():
    @dataclass(frozen=True)
    class _ObsSample:
        step: int
        shape: torch.Size
        dtype: torch.dtype
        obs: torch.Tensor

    @dataclass
    class _ExtraSample:
        value: int

    codec = BinaryFrameCodec(compression="lz4", min_compress_bytes=64)

    sample = _ObsSample(
        step=7,
        shape=torch.Size([4, 8]),
        dtype=torch.bfloat16,
        obs=torch.zeros((64, 64), dtype=torch.float32),
    )
    frame = codec.encode({"batch": [sample], "extra": _ExtraSample(value=1)})
    decoded = codec.decode(frame)
    out = decoded["batch"][0]
    assert isinstance(out, _ObsSample)
    assert out.step == 7
    assert out.shape == torch.Size([4, 8])
    assert out.dtype is torch.bfloat16
    assert torch.equal(out.obs, sample.obs)
    assert decoded["extra"] == _ExtraSample(value=1)


def test_split_and_reassemble_mixed_nested_payload():
    """Single-pass split_payload partitions CPU/NumPy/GPU/custom leaves cleanly."""
    codec = BinaryFrameCodec()
    cpu_t = torch.arange(16, dtype=torch.float32)
    np_arr = np.arange(12, dtype=np.int32).reshape(3, 4)
    has_cuda = torch.cuda.is_available()
    gpu_t = (
        torch.full((64, 64), 3.0, dtype=torch.float32, device="cuda:0")
        if has_cuda
        else torch.full((64, 64), 3.0, dtype=torch.float32)
    )
    nested = {
        "step": 9,
        "obs": {"rgb": gpu_t, "state": cpu_t, "arr": np_arr},
        "tuple_map": {(1, 2): torch.ones(4)},
        "custom": _CustomLeaf("leaf", 99),
        "frozen": _FrozenStep(step_id=5, tensor=torch.arange(3, dtype=torch.int64)),
        "slotted": _SlottedStep(
            label="slot", tensor=torch.ones(2, dtype=torch.float16)
        ),
        "tags": {"a", "b"},
    }

    skel, cpu_list, accel_list = codec.split_payload(nested)
    assert skel.startswith(b"RLS1")
    if has_cuda:
        assert len(accel_list) == 1 and accel_list[0].is_cuda
        assert len(cpu_list) == 5  # state, np_arr, tuple_map, frozen, slotted
    else:
        assert len(accel_list) == 0
        assert len(cpu_list) == 6

    restored = codec.reassemble_payload(skel, cpu_list, accel_list)
    assert restored["step"] == 9
    assert torch.equal(restored["obs"]["state"], cpu_t)
    assert not restored["obs"]["state"].is_cuda
    assert np.array_equal(restored["obs"]["arr"], np_arr)
    assert restored["obs"]["rgb"].device == gpu_t.device
    assert torch.equal(restored["obs"]["rgb"], gpu_t)
    assert torch.equal(restored["tuple_map"][(1, 2)], torch.ones(4))
    assert restored["custom"] == _CustomLeaf("leaf", 99)
    assert isinstance(restored["frozen"], _FrozenStep)
    assert restored["frozen"].step_id == 5
    assert torch.equal(restored["frozen"].tensor, torch.arange(3, dtype=torch.int64))
    assert isinstance(restored["slotted"], _SlottedStep)
    assert restored["slotted"].label == "slot"
    assert torch.equal(restored["slotted"].tensor, torch.ones(2, dtype=torch.float16))
    assert restored["tags"] == {"a", "b"}


def test_shm_buffer_pool_alloc_coalesce_and_cross_process():
    with SHMBufferPool.create(size_bytes=4096) as pool:
        t1 = torch.randn(16, 8, dtype=torch.bfloat16)
        t2 = torch.randint(0, 255, (128,), dtype=torch.uint8)
        t_empty = torch.empty((0, 4), dtype=torch.float32)

        ref1 = pool.put_tensor(t1)
        ref2 = pool.put_tensor(t2)
        ref_empty = pool.put_tensor(t_empty)
        assert ref_empty.nbytes == 0

        with SHMBufferPool.attach(pool.name) as reader:
            assert torch.equal(reader.get_tensor(ref1, copy=True), t1)
            assert torch.equal(reader.get_tensor(ref2, copy=True), t2)
            assert reader.get_tensor(ref_empty, copy=True).shape == (0, 4)

        pool.release(ref1)
        pool.release(ref2)
        big = torch.ones(512, dtype=torch.float32)
        ref_big = pool.put_tensor(big)
        assert torch.equal(pool.get_tensor(ref_big, copy=True), big)
        pool.release(ref_big)

        with SHMBufferPool.create(size_bytes=1024) as other:
            other_ref = other.put_tensor(torch.ones(4, dtype=torch.float32))
            with pytest.raises(ValueError, match="does not match"):
                pool.release(other_ref)
            other.release(other_ref)


def test_staging_ring_buffer_wraparound_out_of_order_and_saturation():
    ring = StagingRingBuffer(capacity_bytes=256)
    l1 = ring.try_acquire(100)
    l2 = ring.try_acquire(100)
    assert l1 is not None and l2 is not None
    assert ring.try_acquire(100) is None
    l2.release()
    l1.release()
    l3 = ring.try_acquire(200)
    assert l3 is not None
    l3.release()

    # Regression: when a wrapped ring fills exactly to head == tail, further
    # acquires must return None rather than overlapping active slot 0.
    ring_full = StagingRingBuffer(capacity_bytes=100)
    s1 = ring_full.try_acquire(50)
    s2 = ring_full.try_acquire(50)
    assert s1 is not None and s2 is not None
    s2.view[:] = b"A" * 50
    s1.release()
    s3 = ring_full.try_acquire(50)
    assert s3 is not None
    s3.view[:] = b"B" * 50
    assert ring_full.try_acquire(1) is None
    assert ring_full.try_acquire(50) is None
    assert bytes(s2.view) == b"A" * 50
    assert bytes(s3.view) == b"B" * 50
    s2.release()
    s3.release()


@pytest.mark.cpu_only
def test_init_false_dataclass_and_zero_ray_aiohttp_layering():
    """Unregistered init=False dataclasses round-trip and transport/connection stay Ray/aiohttp-free."""
    codec = BinaryFrameCodec()
    sample = _RegisteredInitFalse(a=7, tensor=torch.arange(4, dtype=torch.float32))
    sample.b = 99
    decoded_frame = codec.decode(codec.encode(sample))
    assert isinstance(decoded_frame, _RegisteredInitFalse)
    assert decoded_frame.a == 7 and decoded_frame.b == 99
    assert torch.equal(decoded_frame.tensor, sample.tensor)

    skel, cpu_t, accel_t = codec.split_payload(sample)
    restored = codec.reassemble_payload(skel, cpu_t, accel_t)
    assert isinstance(restored, _RegisteredInitFalse)
    assert restored.a == 7
    assert restored.b == 99
    assert torch.equal(restored.tensor, sample.tensor)

    # Verify in a clean subprocess that transport/* and connection/{spec,async_work,connection}
    # never transitively import ray or aiohttp, and HTTPServer/HTTPClient never import ray.
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    probe = (
        "import sys\n"
        "import rlinf.scheduler.transport.ring\n"
        "import rlinf.scheduler.transport.shm\n"
        "import rlinf.scheduler.transport.codec\n"
        "import rlinf.scheduler.transport.buffer_pool\n"
        "import rlinf.scheduler.transport.compression\n"
        "import rlinf.scheduler.transport.cpu_plane\n"
        "import rlinf.scheduler.transport.accel_plane\n"
        "import rlinf.scheduler.transport.transport\n"
        "import rlinf.scheduler.connection.spec\n"
        "import rlinf.scheduler.connection.async_work\n"
        "import rlinf.scheduler.connection.connection\n"
        "leaked = [m for m in ('ray', 'aiohttp') if m in sys.modules]\n"
        "assert not leaked, f'Unexpected transitive imports: {leaked}'\n"
        "from rlinf.scheduler import HTTPServer, HTTPClient, BinaryFrameCodec\n"
        "assert 'ray' not in sys.modules, 'HTTPServer/HTTPClient imported ray'\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Layering check failed:\n{res.stderr}"


def test_connection_manager_epoch_and_endpoint_registry():
    """ConnectionManager bumps epochs on re-register and tracks HTTP endpoints."""
    mgr = ConnectionManager()
    p0 = PeerSpec(rank=0, name="w0", ip="127.0.0.1")
    p1 = PeerSpec(rank=1, name="w1", ip="127.0.0.1")
    s1 = mgr.register_connection(
        ConnectionSpec(name="c1", peers=(p0, p1), master_addr="127.0.0.1")
    )
    assert s1.epoch == 1
    assert mgr.get_connection_epoch("c1") == 1
    mgr.unregister_connection("c1")
    assert mgr.get_connection("c1") is None
    assert mgr.get_connection_epoch("c1") == 2
    s2 = mgr.register_connection(
        ConnectionSpec(name="c1", peers=(p0, p1), master_addr="127.0.0.1")
    )
    assert s2.epoch == 3
    assert mgr.get_connection_epoch("c1") == 3

    mgr.register_http_endpoint("svc_a", "http://127.0.0.1:8080")
    assert mgr.get_http_endpoint("svc_a") == "http://127.0.0.1:8080"
    mgr.unregister_http_endpoint("svc_a")
    assert mgr.get_http_endpoint("svc_a") is None


@pytest.mark.cpu_only
def test_http_server_client_all_transports_proxy_bypass_and_external_json(monkeypatch):
    """Test HTTPServer + HTTPClient across connection, ws-stream, http-frame, http-json, and external JSON server."""
    import aiohttp

    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")

    async def _run():
        server = HTTPServer(host="127.0.0.1", port=0, compression="lz4")

        @server.get("/health")
        def _health(params):
            return {"status": "ok", "tag": params.get("tag", "")}

        @server.post("/echo")
        async def _echo(data):
            if data.get("fail"):
                raise RPCError(422, "bad payload")
            return {"echo": data}

        @server.delete("/item")
        def _delete_item(params):
            return {"deleted": params.get("id", "")}

        @server.post("/step")
        async def _step(payload, params):
            x = torch.as_tensor(payload["action"], dtype=torch.float32) * 2.0
            return {
                "obs": x.to(torch.bfloat16),
                "big": torch.full((64, 64, 3), 9, dtype=torch.uint8),
                "reward": float(x.sum().item()),
                "step": payload["step"] + 1,
                "env": params.get("env", ""),
            }

        @server.websocket("/ws")
        async def _ws_echo(ws: WebSocketStream):
            for _ in range(2):
                msg = await ws.recv()
                await ws.send({"seq": msg["seq"], "img": msg["img"] + 1})

        async with server:
            # 1. Auto-negotiated 2-rank Connection (CPU plane UDS+SHM / inline).
            async with HTTPClient(
                server.url, compression="lz4", transport="auto"
            ) as client:
                health = await client.get("/health", params={"tag": "p1"})
                assert health == {"status": "ok", "tag": "p1"}
                assert client.transport == "connection"

                echoed = await client.post("/echo", {"k": "v"})
                assert echoed == {"echo": {"k": "v"}}

                deleted = await client.delete("/item", params={"id": "42"})
                assert deleted == {"deleted": "42"}

                with pytest.raises(RPCError) as exc_info:
                    await client.post("/echo", {"fail": True})
                assert exc_info.value.status == 422
                assert "bad payload" in exc_info.value.message

                actions = [torch.full((8, 4), float(i + 1)) for i in range(6)]
                results = await asyncio.gather(
                    *[
                        client.post(
                            "/step",
                            {"step": i, "action": act},
                            params={"env": f"e{i}"},
                        )
                        for i, act in enumerate(actions)
                    ]
                )
                assert client.transport == "connection"
                assert client.connection is not None
                assert client.connection.transport is not None
                assert not client.connection.transport.accel_plane.is_initialized
                for i, res in enumerate(results):
                    expected = (actions[i] * 2.0).to(torch.bfloat16)
                    assert res["step"] == i + 1
                    assert res["env"] == f"e{i}"
                    assert res["obs"].dtype == torch.bfloat16
                    assert torch.equal(res["obs"], expected)
                    assert res["big"].shape == (64, 64, 3)

                async with client.websocket("/ws") as ws:
                    for seq in range(2):
                        img = torch.full((4, 8, 8, 3), seq + 5, dtype=torch.uint8)
                        await ws.send({"seq": seq, "img": img})
                        reply = await ws.recv()
                        assert reply["seq"] == seq
                        assert torch.equal(reply["img"], img + 1)

            # External standard JSON client (like curl) hitting the exact same routes.
            async with aiohttp.ClientSession(trust_env=False) as ext_sess:
                async with ext_sess.post(
                    f"{server.url}/step",
                    json={"step": 10, "action": torch.ones((2, 2)).tolist()},
                    params={"env": "curl"},
                ) as resp:
                    assert resp.status == 200
                    json_reply = await resp.json()
                assert json_reply["step"] == 11
                assert json_reply["env"] == "curl"
                assert json_reply["obs"] == [[2.0, 2.0], [2.0, 2.0]]
                assert json_reply["reward"] == pytest.approx(8.0)

            # 2. Explicit ws-stream, http-frame, and http-json modes (GET + POST + DELETE).
            for mode in ("ws-stream", "http-frame", "http-json"):
                async with HTTPClient(
                    server.url, compression="lz4", transport=mode
                ) as cli_m:
                    assert await cli_m.get("/health", params={"tag": mode}) == {
                        "status": "ok",
                        "tag": mode,
                    }
                    assert await cli_m.delete("/item", params={"id": mode}) == {
                        "deleted": mode
                    }
                    res = await cli_m.post(
                        "/step",
                        {"step": 3, "action": torch.ones((2, 2), dtype=torch.float32)},
                        params={"env": mode},
                    )
                    assert cli_m.transport == mode
                    assert res["step"] == 4
                    assert res["env"] == mode
                    assert torch.equal(
                        res["obs"], torch.full((2, 2), 2.0, dtype=torch.bfloat16)
                    )

        # 3. External non-RLinf JSON-only server -> auto falls back to http-json.
        ext_app = web.Application()
        ext_posts = {"count": 0}

        async def _json_only(request: web.Request) -> web.StreamResponse:
            ext_posts["count"] += 1
            if request.content_type != "application/json":
                return web.Response(status=422, text="JSON only")
            data = await request.json()
            return web.json_response({"echo": data["tag"], "sum": sum(data["x"])})

        ext_app.router.add_post("/op", _json_only)
        runner = web.AppRunner(ext_app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = int(site._server.sockets[0].getsockname()[1])
            async with HTTPClient(f"http://127.0.0.1:{port}", compression="lz4") as cli:
                res = await cli.post(
                    "/op", {"x": torch.tensor([1.0, 2.0, 3.0]), "tag": "ext"}
                )
                assert cli.transport == "http-json"
                assert ext_posts["count"] == 1
                assert res == {"echo": "ext", "sum": 6.0}
        finally:
            await runner.cleanup()

    asyncio.run(_run())


@pytest.mark.cpu_only
def test_http_server_recovers_after_abrupt_client_crash(tmp_path):
    """Abrupt RLinf client exit cleans up its server Connection without hanging."""
    server_script = tmp_path / "srv.py"
    server_script.write_text(
        "\n".join(
            [
                "import asyncio, json, signal, torch",
                "from rlinf.scheduler import HTTPServer",
                "async def main():",
                "    srv = HTTPServer(host='127.0.0.1', port=0)",
                "    @srv.post('/echo')",
                "    async def _echo(payload):",
                "        return {'v': payload['v'] + 1, 'big': torch.ones((256, 256))}",
                "    stop = asyncio.Event()",
                "    loop = asyncio.get_running_loop()",
                "    for s in (signal.SIGTERM, signal.SIGINT):",
                "        loop.add_signal_handler(s, stop.set)",
                "    async with srv:",
                "        print(json.dumps({'url': srv.url}), flush=True)",
                "        await stop.wait()",
                "asyncio.run(main())",
            ]
        ),
        encoding="utf-8",
    )
    crash_client = tmp_path / "crash_cli.py"
    crash_client.write_text(
        "\n".join(
            [
                "import asyncio, os, sys, torch",
                "from rlinf.scheduler import HTTPClient",
                "async def main():",
                "    cli = HTTPClient(sys.argv[1], transport='connection')",
                "    rep = await cli.post('/echo', {'v': torch.ones(1024)})",
                "    assert float(rep['v'][0]) == 2.0",
                "    os._exit(0)",
                "asyncio.run(main())",
            ]
        ),
        encoding="utf-8",
    )

    srv_proc = subprocess.Popen(
        [sys.executable, str(server_script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert srv_proc.stdout is not None
        url = json.loads(srv_proc.stdout.readline())["url"]
        cli_stdout = tmp_path / "crash_cli.out"
        cli_stderr = tmp_path / "crash_cli.err"
        with (
            cli_stdout.open("w", encoding="utf-8") as out_f,
            cli_stderr.open("w", encoding="utf-8") as err_f,
        ):
            cli_proc = subprocess.Popen(
                [sys.executable, str(crash_client), url],
                stdout=out_f,
                stderr=err_f,
            )
            try:
                rc = cli_proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                cli_proc.kill()
                cli_proc.wait(timeout=5)
                raise
        assert rc == 0, cli_stderr.read_text(encoding="utf-8")

        # Subsequent healthy client connects cleanly to the same resident server.
        with SyncHTTPClient(url, transport="auto") as healthy:
            rep = healthy.post("/echo", {"v": torch.full((16,), 5.0)})
            assert healthy.transport == "connection"
            assert float(rep["v"][0]) == 6.0
    finally:
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv_proc.kill()
            srv_proc.wait(timeout=5)


@pytest.mark.cpu_only
def test_cpu_tensor_group_p2p_shm_and_binomial_broadcast(tmp_path):
    """Verify zero-Gloo CPUTensorGroup for 2-rank P2P (small+SHM+async) and 3-rank broadcast."""
    child_code = "\n".join(
        [
            "import json, os, torch",
            "from datetime import timedelta",
            "from rlinf.scheduler import CPUTensorGroup",
            "cfg = json.loads(os.environ['RLINF_CPUGROUP_TEST_CFG'])",
            "rank = cfg['rank']",
            "world = cfg['world']",
            "grp = CPUTensorGroup.from_init_method(",
            "    init_method=cfg['init_method'],",
            "    rank=rank,",
            "    world_size=world,",
            "    num_channels=1,",
            "    group_name=cfg['name'],",
            "    timeout=timedelta(seconds=15),",
            ")",
            "try:",
            "    if world == 2:",
            "        small = torch.arange(32, dtype=torch.int64) if rank == 0 else torch.empty(32, dtype=torch.int64)",
            "        ch = grp.send_channels[0] if rank == 0 else grp.recv_channels[0]",
            "        ch.broadcast(small, src=0, async_op=False)",
            "        assert torch.equal(small, torch.arange(32, dtype=torch.int64))",
            "        big = torch.arange(65536, dtype=torch.float32) if rank == 1 else torch.empty(65536, dtype=torch.float32)",
            "        ch2 = grp.send_channels[0] if rank == 1 else grp.recv_channels[0]",
            "        w = ch2.broadcast(big, src=1, async_op=True)",
            "        w.wait()",
            "        assert torch.equal(big, torch.arange(65536, dtype=torch.float32))",
            "        # Variable-length single-packet send_bytes / recv_bytes",
            "        if rank == 0:",
            "            grp.send_channels[0].send_bytes(b'hello-rlinf', dst_rank=1)",
            "        else:",
            "            assert bytes(grp.recv_channels[0].recv_bytes(src_rank=0)) == b'hello-rlinf'",
            "    else:",
            "        buf = torch.full((32768,), 3.5, dtype=torch.float32) if rank == 2 else torch.empty(32768, dtype=torch.float32)",
            "        w = grp.collective_channels[0].broadcast(buf, src=2, async_op=True)",
            "        w.wait()",
            "        assert torch.equal(buf, torch.full((32768,), 3.5, dtype=torch.float32))",
            "    print(f'CPUGROUP_OK_{rank}')",
            "finally:",
            "    grp.close()",
        ]
    )

    env_base = dict(os.environ)
    for world, name in ((2, "p2p_test"), (3, "bcast3_test")):
        init_file = str(tmp_path / f"{name}_store")
        procs = []
        for rank in range(world):
            env = dict(env_base)
            env["RLINF_CPUGROUP_TEST_CFG"] = json.dumps(
                {
                    "rank": rank,
                    "world": world,
                    "name": name,
                    "init_method": f"file://{init_file}",
                }
            )
            procs.append(
                subprocess.Popen(
                    [sys.executable, "-c", child_code],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                )
            )
        try:
            for rank, p in enumerate(procs):
                out, err = p.communicate(timeout=30)
                assert p.returncode == 0, f"rank {rank} failed:\n{err}"
                assert f"CPUGROUP_OK_{rank}" in out
        finally:
            _cleanup_procs(procs)


@pytest.mark.cpu_only
def test_cpu_tensor_group_bidirectional_stress_all_dtypes_and_4rank_broadcast(tmp_path):
    """Stress real multi-process CPUTensorGroup across concurrent P2P, 4-rank broadcast, and forced TCP."""
    child_code = "\n".join(
        [
            "import json, os, threading, torch",
            "from datetime import timedelta",
            "from rlinf.scheduler import CPUTensorGroup",
            "cfg = json.loads(os.environ['RLINF_CPUGROUP_STRESS_CFG'])",
            "rank = cfg['rank']",
            "world = cfg['world']",
            "mode = cfg['mode']",
            "grp = CPUTensorGroup.from_init_method(",
            "    init_method=cfg['init_method'],",
            "    rank=rank,",
            "    world_size=world,",
            "    num_channels=1,",
            "    group_name=cfg['name'],",
            "    timeout=timedelta(seconds=20),",
            ")",
            "if mode == 'force_tcp':",
            "    for r, ep in grp._peer_endpoints.items():",
            "        ep['host_id'] = f'fake-host-{r}'",
            "        ep['uds'] = None",
            "try:",
            "    if mode in ('bidir_p2p', 'force_tcp'):",
            "        cases = [",
            "            torch.tensor(42 + rank, dtype=torch.int64),",
            "            torch.empty(0, dtype=torch.float32),",
            "            torch.tensor([True, False, True, False], dtype=torch.bool),",
            "            torch.full((16, 8), 1.5 + rank, dtype=torch.bfloat16),",
            "            torch.complex(torch.arange(16, dtype=torch.float32), torch.ones(16)),",
            "            torch.arange(24, dtype=torch.float32).reshape(4, 6).t(),",
            "            torch.arange(131072, dtype=torch.float32) + rank,",
            "        ]",
            "        peer = 1 - rank",
            "        peer_cases = [",
            "            torch.tensor(42 + peer, dtype=torch.int64),",
            "            torch.empty(0, dtype=torch.float32),",
            "            torch.tensor([True, False, True, False], dtype=torch.bool),",
            "            torch.full((16, 8), 1.5 + peer, dtype=torch.bfloat16),",
            "            torch.complex(torch.arange(16, dtype=torch.float32), torch.ones(16)),",
            "            torch.arange(24, dtype=torch.float32).reshape(4, 6).t(),",
            "            torch.arange(131072, dtype=torch.float32) + peer,",
            "        ]",
            "        errs = []",
            "        def _sender():",
            "            try:",
            "                works = []",
            "                for idx, t in enumerate(cases):",
            "                    if idx % 2 == 0:",
            "                        works.append(grp.send_channels[0].broadcast(t, src=rank, async_op=True))",
            "                    else:",
            "                        grp.send_channels[0].broadcast(t, src=rank, async_op=False)",
            "                for w in works:",
            "                    w.wait()",
            "            except Exception as e:",
            "                errs.append(e)",
            "        def _recver():",
            "            try:",
            "                for idx, expected in enumerate(peer_cases):",
            "                    buf = torch.empty(expected.shape, dtype=expected.dtype)",
            "                    if idx % 2 == 1:",
            "                        w = grp.recv_channels[0].broadcast(buf, src=peer, async_op=True)",
            "                        w.wait()",
            "                    else:",
            "                        grp.recv_channels[0].broadcast(buf, src=peer, async_op=False)",
            "                    assert torch.equal(buf, expected), f'mismatch at {idx}'",
            "            except Exception as e:",
            "                errs.append(e)",
            "        t1 = threading.Thread(target=_sender)",
            "        t2 = threading.Thread(target=_recver)",
            "        t1.start(); t2.start(); t1.join(); t2.join()",
            "        assert not errs, f'errors: {errs}'",
            "    elif mode == 'bcast4':",
            "        for src in range(4):",
            "            for n_elems in (256, 131072):",
            "                expected = torch.arange(n_elems, dtype=torch.float32) + src * 10",
            "                buf = expected.clone() if rank == src else torch.empty(n_elems, dtype=torch.float32)",
            "                w = grp.collective_channels[0].broadcast(buf, src=src, async_op=(src % 2 == 0))",
            "                if w is not None:",
            "                    w.wait()",
            "                assert torch.equal(buf, expected)",
            "    print(f'STRESS_OK_{mode}_{rank}')",
            "finally:",
            "    grp.close()",
        ]
    )

    env_base = dict(os.environ)
    for mode, world in (("bidir_p2p", 2), ("force_tcp", 2), ("bcast4", 4)):
        init_file = str(tmp_path / f"{mode}_store")
        procs = []
        for rank in range(world):
            env = dict(env_base)
            env["RLINF_CPUGROUP_STRESS_CFG"] = json.dumps(
                {
                    "rank": rank,
                    "world": world,
                    "mode": mode,
                    "name": f"stress_{mode}",
                    "init_method": f"file://{init_file}",
                }
            )
            procs.append(
                subprocess.Popen(
                    [sys.executable, "-c", child_code],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                )
            )
        try:
            for rank, p in enumerate(procs):
                out, err = p.communicate(timeout=30)
                assert p.returncode == 0, f"{mode} rank {rank} failed:\n{err}"
                assert f"STRESS_OK_{mode}_{rank}" in out
        finally:
            _cleanup_procs(procs)


@pytest.mark.cpu_only
def test_cpu_tensor_group_peer_crash_propagates_error_without_hanging(tmp_path):
    """Abrupt peer exit must fail pending async recv work promptly."""
    child_code = "\n".join(
        [
            "import json, os, time, torch",
            "from datetime import timedelta",
            "from rlinf.scheduler import CPUTensorGroup",
            "cfg = json.loads(os.environ['RLINF_CRASH_TEST_CFG'])",
            "rank = cfg['rank']",
            "grp = CPUTensorGroup.from_init_method(",
            "    init_method=cfg['init_method'],",
            "    rank=rank,",
            "    world_size=2,",
            "    num_channels=1,",
            "    group_name='crash_test',",
            "    timeout=timedelta(seconds=5),",
            ")",
            "if rank == 0:",
            "    t = torch.ones(16, dtype=torch.float32)",
            "    grp.send_channels[0].broadcast(t, src=0, async_op=False)",
            "    time.sleep(0.05)",
            "    os._exit(1)",
            "else:",
            "    try:",
            "        t1 = torch.empty(16, dtype=torch.float32)",
            "        grp.recv_channels[0].broadcast(t1, src=0, async_op=False)",
            "        assert torch.equal(t1, torch.ones(16, dtype=torch.float32))",
            "        t2 = torch.empty(16, dtype=torch.float32)",
            "        cb_seen = []",
            "        w = grp.recv_channels[0].broadcast(t2, src=0, async_op=True)",
            "        w.get_future().add_done_callback(lambda f: cb_seen.append(f.done()))",
            "        t0 = time.monotonic()",
            "        failed = False",
            "        try:",
            "            w.wait()",
            "        except (EOFError, ConnectionError, OSError, RuntimeError):",
            "            failed = True",
            "        elapsed = time.monotonic() - t0",
            "        assert failed, 'Expected peer crash exception'",
            "        assert elapsed < 4.5, f'Peer crash took too long: {elapsed}s'",
            "        assert cb_seen == [True]",
            "        print('PEER_CRASH_DETECTED_OK')",
            "    finally:",
            "        grp.close()",
        ]
    )

    env_base = dict(os.environ)
    store_file = str(tmp_path / "crash_store")
    p0 = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(
            env_base,
            RLINF_CRASH_TEST_CFG=json.dumps(
                {"rank": 0, "init_method": f"file://{store_file}"}
            ),
        ),
    )
    p1 = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(
            env_base,
            RLINF_CRASH_TEST_CFG=json.dumps(
                {"rank": 1, "init_method": f"file://{store_file}"}
            ),
        ),
    )
    try:
        p0.communicate(timeout=15)
        out1, err1 = p1.communicate(timeout=15)
    finally:
        _cleanup_procs([p0, p1])
    assert p1.returncode == 0, f"rank 1 failed:\n{err1}"
    assert "PEER_CRASH_DETECTED_OK" in out1


def test_http_connection_auto_gpu_ipc_ccl_and_mixed_payloads(tmp_path):
    """HTTPClient(transport='auto') -> Connection routes CPU+GPU mixed RPCs over IPC (same GPU) and CCL (cross GPU)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for live multi-process GPU IPC/CCL test")

    server_script = tmp_path / "gpu_http_srv.py"
    server_script.write_text(
        "\n".join(
            [
                "import asyncio, json, signal, torch",
                "from rlinf.scheduler import HTTPServer",
                "async def main():",
                "    dev = torch.device('cuda:0')",
                "    torch.cuda.set_device(dev)",
                "    srv = HTTPServer(host='127.0.0.1', port=0, device=dev)",
                "    async def _mixed(payload):",
                "        assert payload['obs']['rgb'].is_cuda",
                "        assert not payload['obs']['state'].is_cuda",
                "        return {",
                "            'tag': payload['tag'],",
                "            'obs': {",
                "                'rgb': payload['obs']['rgb'] + 1.0,",
                "                'state': payload['obs']['state'] * 2.0,",
                "            },",
                "        }",
                "    async def _gpu_obs(payload):",
                "        step = int(payload['step'])",
                "        return {'step': step, 'obs': torch.full((256, 256), float(step), device=dev)}",
                "    async def _cpu_echo(payload):",
                "        return {'v': payload['v'] + 1}",
                "    srv.post('/mixed', _mixed)",
                "    srv.post('/gpu_obs', _gpu_obs)",
                "    srv.post('/cpu_echo', _cpu_echo)",
                "    stop = asyncio.Event()",
                "    loop = asyncio.get_running_loop()",
                "    for sig in (signal.SIGTERM, signal.SIGINT):",
                "        loop.add_signal_handler(sig, stop.set)",
                "    async with srv:",
                "        print(json.dumps({'url': srv.url}), flush=True)",
                "        await stop.wait()",
                "asyncio.run(main())",
            ]
        ),
        encoding="utf-8",
    )

    client_script = tmp_path / "gpu_http_cli.py"
    client_script.write_text(
        "\n".join(
            [
                "import asyncio, json, sys, torch",
                "from rlinf.scheduler import HTTPClient",
                "async def main():",
                "    url = sys.argv[1]",
                "    expect_ccl = sys.argv[2] == 'ccl'",
                "    dev = torch.device('cuda:0')",
                "    torch.cuda.set_device(dev)",
                "    # 1. Pure CPU client never initializes AccelPlane CCL.",
                "    async with HTTPClient(url, transport='auto', device='cpu') as cpu_cli:",
                "        r_cpu = await cpu_cli.post('/cpu_echo', {'v': torch.ones(1024)})",
                "        assert cpu_cli.transport == 'connection'",
                "        assert not r_cpu['v'].is_cuda",
                "        assert not cpu_cli.connection.transport.accel_plane.is_initialized",
                "    # 2. Mixed nested CPU + GPU payload stays on native planes.",
                "    async with HTTPClient(url, transport='auto', device=dev) as cli:",
                "        rgb = torch.arange(131072, dtype=torch.float32, device=dev)",
                "        state = torch.arange(1024, dtype=torch.float32)",
                "        rep = await cli.post('/mixed', {'tag': 7, 'obs': {'rgb': rgb, 'state': state}})",
                "        assert rep['tag'] == 7",
                "        assert rep['obs']['rgb'].is_cuda and torch.equal(rep['obs']['rgb'], rgb + 1.0)",
                "        assert not rep['obs']['state'].is_cuda and torch.equal(rep['obs']['state'], state * 2.0)",
                "        assert cli.connection.transport.accel_plane.is_initialized == expect_ccl",
                "    # 3. CPU request -> GPU response delivers directly on call #1 (no lazy retry).",
                "    async with HTTPClient(url, transport='auto', device=dev) as obs_cli:",
                "        r1 = await obs_cli.post('/gpu_obs', {'step': 1})",
                "        assert r1['step'] == 1 and r1['obs'].is_cuda and float(r1['obs'][0, 0]) == 1.0",
                "        assert obs_cli.connection.transport.accel_plane.is_initialized == expect_ccl",
                "    print(json.dumps({'ok': True}), flush=True)",
                "asyncio.run(main())",
            ]
        ),
        encoding="utf-8",
    )

    def _run_pair(server_gpu: str, client_gpu: str, mode: str) -> None:
        srv_env = {**os.environ, "CUDA_VISIBLE_DEVICES": server_gpu}
        cli_env = {**os.environ, "CUDA_VISIBLE_DEVICES": client_gpu}
        srv_proc = subprocess.Popen(
            [sys.executable, str(server_script)],
            env=srv_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert srv_proc.stdout is not None
            ready = srv_proc.stdout.readline()
            assert ready, (
                f"Server failed to start: {srv_proc.stderr.read() if srv_proc.stderr else ''}"
            )
            url = json.loads(ready)["url"]
            res = subprocess.run(
                [sys.executable, str(client_script), url, mode],
                env=cli_env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            assert res.returncode == 0, (
                f"Client failed ({mode}): stdout={res.stdout}\nstderr={res.stderr}"
            )
        finally:
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv_proc.kill()
                srv_proc.wait(timeout=5)

    # Same physical GPU across two processes -> zero-pickle CUDA IPC (accel_plane CCL stays uninitialized).
    _run_pair("0", "0", "ipc")
    # Different physical GPUs across two processes -> lazy stateless CCL (NCCL).
    if torch.cuda.device_count() >= 2:
        _run_pair("0", "1", "ccl")

    # Asymmetric same-host GPU server <-> CPU-only client must transfer cleanly
    # over the CPU plane without IPC/CCL protocol desync or deadlock.
    srv_asym = subprocess.Popen(
        [sys.executable, str(server_script)],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert srv_asym.stdout is not None
        ready = srv_asym.stdout.readline()
        assert ready, (
            f"Asymmetric server failed: {srv_asym.stderr.read() if srv_asym.stderr else ''}"
        )
        asym_url = json.loads(ready)["url"]
        cpu_client_script = f"""
import asyncio, torch
from rlinf.scheduler import HTTPClient

async def main():
    async with HTTPClient({asym_url!r}, transport="auto", device="cpu", timeout_s=15.0) as cli:
        rep = await cli.post("/gpu_obs", {{"step": 5}})
        assert cli.transport == "connection"
        assert rep["step"] == 5
        assert rep["obs"].device.type == "cpu"
        assert rep["obs"].shape == (256, 256)
        assert float(rep["obs"][0, 0]) == 5.0
        print("ASYM_OK", flush=True)

asyncio.run(main())
"""
        res = subprocess.run(
            [sys.executable, "-c", cpu_client_script],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, (
            f"Asymmetric GPU->CPU client failed:\nstdout={res.stdout}\nstderr={res.stderr}"
        )
        assert "ASYM_OK" in res.stdout
    finally:
        srv_asym.terminate()
        try:
            srv_asym.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv_asym.kill()
            srv_asym.wait(timeout=5)


class _HTTPServiceWorker(Worker):
    """Ray Worker hosting a registered first-class HTTPServer."""

    async def start_service(self, svc_name: str, register: bool = True) -> str:
        srv = self.create_http_server(svc_name, register=register)

        async def _double(payload):
            return {
                "step": payload["step"] + 1,
                "tensor": payload["tensor"] * 2.0,
            }

        srv.post("/double", _double)
        return await srv.start()

    async def stop_service(self) -> None:
        await self.close_all_http()


class _HTTPClientWorker(Worker):
    """Ray Worker calling a peer worker's HTTPServer via ConnectionManager discovery."""

    async def call_service(self, svc_name: str) -> tuple[str | None, int, float]:
        cli = self.connect_http_server(svc_name)
        try:
            rep = await cli.post(
                "/double", {"step": 4, "tensor": torch.full((64, 64), 3.0)}
            )
            return (
                cli.transport,
                int(rep["step"]),
                float(rep["tensor"][0, 0]),
            )
        finally:
            await self.close_all_http()


@pytest.mark.cpu_only
@pytest.mark.placement
def test_worker_first_class_http_server_and_client_discovery():
    """Workers create/register/connect/close HTTP servers through first-class Worker APIs."""
    cluster = Cluster(num_nodes=1)
    placement = NodePlacementStrategy([0])
    srv_group = _HTTPServiceWorker.create_group().launch(
        cluster=cluster, placement_strategy=placement, name="http_srv_worker"
    )
    cli_group = _HTTPClientWorker.create_group().launch(
        cluster=cluster, placement_strategy=placement, name="http_cli_worker"
    )
    try:
        urls = srv_group.start_service("test_worker_svc").wait()
        assert urls[0].startswith("http://")
        results = cli_group.call_service("test_worker_svc").wait()
        mode, step, val = results[0]
        assert mode == "connection"
        assert step == 5
        assert val == pytest.approx(6.0)
    finally:
        srv_group.stop_service().wait()


def test_accel_plane_and_accelerator_util_work_without_ray():
    """AccelPlane.detect_host_ccl and AcceleratorUtil.get_accelerator_model work when Ray is absent."""
    script = "\n".join(
        [
            "import sys, torch",
            "class _BlockRay:",
            "    def find_spec(self, fullname, path, target=None):",
            "        if fullname == 'ray' or fullname.startswith('ray.'):",
            "            raise ImportError('ray intentionally blocked')",
            "        return None",
            "sys.meta_path.insert(0, _BlockRay())",
            "from rlinf.scheduler.hardware import AcceleratorType, AcceleratorUtil",
            "from rlinf.scheduler.transport import AccelPlane",
            "accel_type, backend = AccelPlane.detect_host_ccl()",
            "assert 'ray' not in sys.modules",
            "if torch.cuda.is_available() and getattr(torch.version, 'hip', None) is None:",
            "    assert accel_type == AcceleratorType.NV_GPU",
            "    assert backend == 'nccl'",
            "    model = AcceleratorUtil.get_accelerator_model(accel_type)",
            "    assert isinstance(model, str) and len(model) > 0",
            "else:",
            "    model = AcceleratorUtil.get_accelerator_model(accel_type)",
            "    assert accel_type == AcceleratorType.NO_ACCEL or model is not None",
            "assert 'ray' not in sys.modules",
            "print('RAY_FREE_ACCEL_OK')",
        ]
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "RAY_FREE_ACCEL_OK" in res.stdout


def test_numpy_zero_dim_and_non_torch_dtypes_roundtrip():
    """F4: BinaryFrameCodec frame and split paths preserve 0-D shape and all NumPy dtypes."""
    codec = BinaryFrameCodec()
    payload = {
        "scalar": np.array(7, dtype=np.int64),
        "scalar_f32": np.array(3.25, dtype=np.float32),
        "u16": np.array([0, 7, 65535], dtype=np.uint16),
        "be_i8": np.array([10, -20, 300], dtype=">i8"),
        "structured": np.array(
            [(1, 2.5), (3, -4.0)], dtype=[("id", "<i4"), ("val", "<f4")]
        ),
        "empty_u16": np.empty((0, 3), dtype=np.uint16),
        "non_contig": np.arange(12, dtype=np.uint16).reshape(3, 4)[:, ::2],
    }

    # 1. Binary frame encode/decode
    decoded_frame = codec.decode(codec.encode(payload))
    for key, expected in payload.items():
        got = decoded_frame[key]
        assert isinstance(got, np.ndarray)
        assert got.shape == expected.shape, f"{key}: {got.shape} != {expected.shape}"
        assert got.dtype == expected.dtype, f"{key}: {got.dtype} != {expected.dtype}"
        assert np.array_equal(got, expected)

    # 2. Split/merge payload (used by Connection P2P CPU/GPU plane)
    skeleton, cpu_tensors, accel_tensors = codec.split_payload(payload)
    assert len(accel_tensors) == 0
    assert all(t.dtype == torch.uint8 for t in cpu_tensors)
    restored = codec.reassemble_payload(skeleton, cpu_tensors, accel_tensors)
    for key, expected in payload.items():
        got = restored[key]
        assert isinstance(got, np.ndarray)
        assert got.shape == expected.shape, f"{key}: {got.shape} != {expected.shape}"
        assert got.dtype == expected.dtype, f"{key}: {got.dtype} != {expected.dtype}"
        assert np.array_equal(got, expected)


def test_http_json_restores_tensor_ndarray_and_tuple_types():
    """F7: Tagged RLinf http-json preserves Tensor/ndarray/tuple while plain HTTP stays JSON."""
    import urllib.request

    async def _run() -> None:
        srv = HTTPServer(host="127.0.0.1", port=0)

        async def _chunk_step(_payload):
            obs = [{"state": torch.arange(6, dtype=torch.float32).reshape(2, 3)}]
            rewards = torch.tensor([[1.0], [2.5]], dtype=torch.float32)
            terms = torch.tensor([[False], [True]], dtype=torch.bool)
            truncs = torch.tensor([[True], [False]], dtype=torch.bool)
            infos = [{"arr": np.array(7, dtype=np.uint16)}]
            return (obs, rewards, terms, truncs, infos)

        srv.post("/chunk_step", _chunk_step)
        url = await srv.start()
        try:
            async with HTTPClient(url, transport="http-json") as cli:
                result = await cli.post(
                    "/chunk_step", {"actions": torch.ones((2, 1, 3))}
                )
                assert isinstance(result, tuple) and len(result) == 5
                obs_list, rewards, terms, truncs, infos = result
                assert isinstance(obs_list[0]["state"], torch.Tensor)
                assert obs_list[0]["state"].shape == (2, 3)
                assert (
                    isinstance(rewards, torch.Tensor) and rewards.dtype == torch.float32
                )
                assert isinstance(terms, torch.Tensor) and terms.dtype == torch.bool
                assert isinstance(truncs, torch.Tensor) and truncs.dtype == torch.bool
                dones = torch.logical_or(terms, truncs)
                assert torch.equal(dones, torch.tensor([[True], [True]]))
                assert isinstance(infos[0]["arr"], np.ndarray)
                assert infos[0]["arr"].shape == ()
                assert infos[0]["arr"].dtype == np.uint16

            # Untagged external HTTP client still receives plain JSON lists/primitives.
            def _plain_req() -> list:
                req = urllib.request.Request(
                    f"{url}/chunk_step",
                    data=json.dumps({"actions": [[[1.0, 1.0, 1.0]]]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=5) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            plain = await asyncio.to_thread(_plain_req)
            assert isinstance(plain, list) and len(plain) == 5
            assert isinstance(plain[1], list)
        finally:
            await srv.close()

    asyncio.run(_run())


def test_http_client_ignores_catch_all_200_external_servers():
    """F7: Catch-all HTTP 200 external servers never receive tagged tensors or binary frames."""
    from aiohttp import web

    async def _exercise(catchall_mode: str) -> None:
        received: list[tuple[str, bytes]] = []

        async def _catchall_get(_request: web.Request) -> web.Response:
            if catchall_mode == "text":
                return web.Response(status=200, text="OK")
            return web.json_response({"ok": True, "service": "external"})

        async def _post_step(request: web.Request) -> web.Response:
            body = await request.read()
            received.append((request.content_type, body))
            parsed = json.loads(body.decode("utf-8"))
            return web.json_response({"echo": parsed})

        app = web.Application()
        app.router.add_get("/{tail:.*}", _catchall_get)
        app.router.add_post("/step", _post_step)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        try:
            for mode in ("http-json", "auto"):
                received.clear()
                async with HTTPClient(url, transport=mode) as cli:
                    resp = await cli.post(
                        "/step", {"vec": torch.tensor([1.5, 2.5], dtype=torch.float32)}
                    )
                    assert cli.transport == "http-json"
                    assert len(received) == 1
                    ctype, raw = received[0]
                    assert ctype == "application/json"
                    assert not raw.startswith(b"RLF1")
                    decoded = json.loads(raw.decode("utf-8"))
                    assert decoded == {"vec": [1.5, 2.5]}
                    assert "__rlinf_tensor__" not in raw.decode("utf-8")
                    assert resp == {"echo": {"vec": [1.5, 2.5]}}
        finally:
            await runner.cleanup()

    async def _run_all() -> None:
        await _exercise("text")
        await _exercise("json")

    asyncio.run(_run_all())


def test_nvml_ownership_preserved_across_http_handshake_spec():
    """F2: Building local peer specs must not call extra nvmlShutdown() on caller's NVML handle."""
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        pytest.skip("NVIDIA CUDA required for NVML ownership test")
    try:
        import ray._private.thirdparty.pynvml as pynvml
    except ImportError:
        pytest.skip("pynvml not available")

    pynvml.nvmlInit()
    try:
        from rlinf.scheduler.hardware import AcceleratorType, AcceleratorUtil

        before_count = pynvml.nvmlDeviceGetCount()
        assert before_count >= 1
        srv = HTTPServer(host="127.0.0.1", port=0)
        try:
            for _ in range(3):
                model = AcceleratorUtil.get_accelerator_model(AcceleratorType.NV_GPU)
                assert model is not None
                spec = srv._build_local_peer_spec("127.0.0.1")
                assert spec.accelerator_model is not None
                assert pynvml.nvmlDeviceGetCount() == before_count
        finally:
            srv.close_sync()
    finally:
        pynvml.nvmlShutdown()


def test_async_recv_preserves_caller_cuda_device(tmp_path):
    """F3: Connection.recv(async_op=True) submitted on cuda:1 must allocate on cuda:1."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("At least 2 CUDA devices required for async recv device test")

    child_code = "\n".join(
        [
            "import os, sys, torch",
            "import torch.distributed as dist",
            "from datetime import timedelta",
            "from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec",
            "from rlinf.scheduler.hardware import AcceleratorType",
            "from rlinf.scheduler.transport import SocketStreamIO",
            "rank = int(sys.argv[1])",
            "port = int(sys.argv[2])",
            "dev_idx = 0 if rank == 0 else 1",
            "torch.cuda.set_device(dev_idx)",
            "host_id = SocketStreamIO.get_host_id()",
            "spec = ConnectionSpec(",
            "    name='async_recv_dev_test',",
            "    master_addr='127.0.0.1',",
            "    master_port=port,",
            "    peers=(",
            "        PeerSpec(rank=0, name='s', ip='127.0.0.1', host_id=host_id, accelerator_type=AcceleratorType.NV_GPU),",
            "        PeerSpec(rank=1, name='r', ip='127.0.0.1', host_id=host_id, accelerator_type=AcceleratorType.NV_GPU),",
            "    ),",
            ")",
            "store = dist.TCPStore('127.0.0.1', port, None, is_master=False, timeout=timedelta(seconds=20), wait_for_workers=False)",
            "conn = Connection(spec, rank=rank, store=store, start_work_queues=True, local_device=None)",
            "try:",
            "    if rank == 0:",
            "        t = torch.arange(16384, dtype=torch.float32, device='cuda:0')",
            "        w = conn.send(t, async_op=True)",
            "        w.wait()",
            "    else:",
            "        torch.cuda.set_device(1)",
            "        w = conn.recv(async_op=True)",
            "        got = w.wait()",
            "        assert got.device == torch.device('cuda:1'), f'Expected cuda:1, got {got.device}'",
            "        assert torch.equal(got.cpu(), torch.arange(16384, dtype=torch.float32))",
            "        print('ASYNC_RECV_CUDA1_OK')",
            "finally:",
            "    conn.close()",
        ]
    )

    port, _master_store = _open_parent_tcp_store(timeout_s=30)

    procs = [
        subprocess.Popen(
            [sys.executable, "-c", child_code, str(rank), str(port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rank in (0, 1)
    ]
    try:
        out0, err0 = procs[0].communicate(timeout=45)
        out1, err1 = procs[1].communicate(timeout=45)
    finally:
        _cleanup_procs(procs)
        del _master_store
    assert procs[0].returncode == 0, f"rank 0 failed:\n{err0}"
    assert procs[1].returncode == 0, f"rank 1 failed:\n{err1}"
    assert "ASYNC_RECV_CUDA1_OK" in out1


def test_http_gpu_connection_aligns_nccl_cumem_between_server_and_worker(tmp_path):
    """F1: Standalone server (unset NCCL_CUMEM_ENABLE) and worker (NCCL_CUMEM_ENABLE=0) match NCCL."""
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() < 2
        or getattr(torch.version, "hip", None) is not None
    ):
        pytest.skip("At least 2 NVIDIA CUDA GPUs required for cross-GPU NCCL test")

    server_code = "\n".join(
        [
            "import asyncio, os, signal, torch",
            "from rlinf.scheduler import HTTPServer",
            "async def main():",
            "    torch.cuda.set_device(0)",
            "    srv = HTTPServer(host='127.0.0.1', port=0, device=torch.device('cuda:0'))",
            "    async def _echo(payload):",
            "        return {'t': payload['t'] + 1.0, 'cumem': os.environ.get('NCCL_CUMEM_ENABLE')}",
            "    srv.post('/echo', _echo)",
            "    url = await srv.start()",
            "    print(f'READY {url}', flush=True)",
            "    stop = asyncio.Event()",
            "    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)",
            "    await stop.wait()",
            "    await srv.close()",
            "asyncio.run(main())",
        ]
    )
    client_code = "\n".join(
        [
            "import asyncio, sys, torch",
            "from rlinf.scheduler import HTTPClient",
            "async def main():",
            "    torch.cuda.set_device(1)",
            "    async with HTTPClient(sys.argv[1], transport='connection', device=torch.device('cuda:1')) as cli:",
            "        x = torch.arange(32768, dtype=torch.float32, device='cuda:1')",
            "        reply = await cli.post('/echo', {'t': x})",
            "        assert reply['cumem'] == '0', f'Expected server NCCL_CUMEM_ENABLE=0, got {reply[\"cumem\"]}'",
            "        assert reply['t'].device == torch.device('cuda:1')",
            "        assert torch.equal(reply['t'].cpu(), x.cpu() + 1.0)",
            "        print('NCCL_ALIGN_OK')",
            "asyncio.run(main())",
        ]
    )

    srv_env = {k: v for k, v in os.environ.items() if k != "NCCL_CUMEM_ENABLE"}
    cli_env = dict(os.environ, NCCL_CUMEM_ENABLE="0")

    srv_proc = subprocess.Popen(
        [sys.executable, "-c", server_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=srv_env,
    )
    try:
        assert srv_proc.stdout is not None
        ready_line = srv_proc.stdout.readline().strip()
        assert ready_line.startswith("READY "), f"Server failed to start: {ready_line}"
        url = ready_line.split(" ", 1)[1]

        cli_res = subprocess.run(
            [sys.executable, "-c", client_code, url],
            capture_output=True,
            text=True,
            timeout=45,
            env=cli_env,
            check=False,
        )
        assert cli_res.returncode == 0, (
            f"stdout={cli_res.stdout}\nstderr={cli_res.stderr}"
        )
        assert "NCCL_ALIGN_OK" in cli_res.stdout
    finally:
        srv_proc.terminate()
        _cleanup_procs([srv_proc])


def test_ordered_dict_large_state_dict_transfer():
    """F4: Transferring a >=256 MiB OrderedDict state_dict splits tensors off metadata."""
    from collections import OrderedDict

    state_dict = OrderedDict(
        [
            ("layer0.weight", torch.full((64, 1024, 1024), 1.5, dtype=torch.float32)),
            ("layer1.bias", torch.arange(1024, dtype=torch.float32)),
        ]
    )
    assert state_dict["layer0.weight"].nbytes == 256 * 1024 * 1024

    codec = BinaryFrameCodec()
    skeleton, cpu_tensors, gpu_tensors = codec.split_payload(state_dict)
    assert len(cpu_tensors) == 2
    assert len(gpu_tensors) == 0
    assert len(skeleton) < 4096

    restored = codec.reassemble_payload(skeleton, cpu_tensors, gpu_tensors)
    assert type(restored) is OrderedDict
    assert list(restored.keys()) == ["layer0.weight", "layer1.bias"]
    assert restored["layer0.weight"].shape == (64, 1024, 1024)
    assert float(restored["layer0.weight"][0, 0, 0]) == 1.5
    assert float(restored["layer0.weight"][-1, -1, -1]) == 1.5
    assert torch.equal(restored["layer1.bias"], state_dict["layer1.bias"])

    # Also verify end-to-end transfer over a live 2-rank HTTPServer/HTTPClient connection.
    async def _run_live() -> None:
        srv = HTTPServer(host="127.0.0.1", port=0)

        async def _check_state(payload: Any) -> dict[str, Any]:
            assert type(payload) is OrderedDict
            keys = list(payload.keys())
            w = payload["layer0.weight"]
            b = payload["layer1.bias"]
            return {
                "keys": keys,
                "w_shape": list(w.shape),
                "w_first": float(w[0, 0, 0]),
                "w_last": float(w[-1, -1, -1]),
                "b_sum": float(b.sum()),
            }

        srv.post("/state", _check_state)
        async with srv:
            async with HTTPClient(srv.url, transport="connection") as cli:
                reply = await cli.post("/state", state_dict)
                assert reply == {
                    "keys": ["layer0.weight", "layer1.bias"],
                    "w_shape": [64, 1024, 1024],
                    "w_first": 1.5,
                    "w_last": 1.5,
                    "b_sum": float(state_dict["layer1.bias"].sum()),
                }

    asyncio.run(_run_live())


def test_http_connection_idle_does_not_exhaust_executor_or_timeout():
    """F5: Idle 2-rank HTTP connections occupy 0 executor threads and survive past timeout."""
    from concurrent.futures import ThreadPoolExecutor

    async def _run() -> None:
        server_timeout_s = 1.0
        max_workers = 4
        num_clients = 12  # 3x the executor thread pool size.
        loop = asyncio.get_running_loop()
        executor = ThreadPoolExecutor(max_workers=max_workers)
        loop.set_default_executor(executor)
        srv = HTTPServer(host="127.0.0.1", port=0, timeout_s=server_timeout_s)

        async def _ping(payload: Any) -> dict[str, Any]:
            return {"echo": payload["id"]}

        srv.post("/ping", _ping)
        clients: list[HTTPClient] = []
        try:
            async with srv:
                try:
                    for i in range(num_clients):
                        cli = HTTPClient(
                            srv.url,
                            transport="connection",
                            timeout_s=15.0,
                        )
                        clients.append(cli)
                        res = await cli.post("/ping", {"id": i})
                        assert res == {"echo": i}

                    # Exercise >= 9 RPCs on client 0 so all 8 channel sockets are already established.
                    for step in range(9):
                        res = await clients[0].post("/ping", {"id": step})
                        assert res == {"echo": step}

                    # Sleep past 2x server timeout_s with all 12 connections idle
                    # (covering BOTH unopened lazy channels and already-established sockets).
                    await asyncio.sleep(server_timeout_s * 2.2)

                    # Default ThreadPoolExecutor (4 threads) must remain unblocked while 12 connections sit idle.
                    probe = await asyncio.wait_for(
                        asyncio.to_thread(lambda: "executor-free"),
                        timeout=0.5,
                    )
                    assert probe == "executor-free"

                    # Idle connections must still serve RPCs after exceeding timeout_s.
                    for idx in (0, num_clients // 2, num_clients - 1):
                        res = await clients[idx].post("/ping", {"id": idx + 100})
                        assert res == {"echo": idx + 100}
                finally:
                    for cli in clients:
                        await cli.close()
        finally:
            executor.shutdown(wait=True)

    asyncio.run(_run())


def test_cuda_ipc_unpack_respects_receiver_local_ordinal_and_ccl_env_hook():
    """F1 & F11: CUDA IPC works across differing CUDA_VISIBLE_DEVICES masks & CCL hook dispatches via AcceleratorUtil."""
    from rlinf.scheduler.hardware import AcceleratorType, AcceleratorUtil

    nv_env = AcceleratorUtil.get_ccl_env_vars(AcceleratorType.NV_GPU)
    assert "NCCL_CUMEM_ENABLE" in nv_env
    assert AcceleratorUtil.get_ccl_env_vars(AcceleratorType.NO_ACCEL) == {}

    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() < 2
        or getattr(torch.version, "hip", None) is not None
    ):
        pytest.skip(
            "At least 2 NVIDIA CUDA GPUs required for mismatched-mask CUDA IPC test"
        )

    server_code = "\n".join(
        [
            "import asyncio, signal, torch",
            "from rlinf.scheduler import HTTPServer",
            "async def main():",
            "    torch.cuda.set_device(1)",
            "    srv = HTTPServer(host='127.0.0.1', port=0, device=torch.device('cuda:1'))",
            "    async def _echo(payload):",
            "        return {'t': payload['t'] + 2.0}",
            "    srv.post('/echo', _echo)",
            "    url = await srv.start()",
            "    print(f'READY {url}', flush=True)",
            "    stop = asyncio.Event()",
            "    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)",
            "    await stop.wait()",
            "    await srv.close()",
            "asyncio.run(main())",
        ]
    )
    client_code = "\n".join(
        [
            "import asyncio, sys, torch",
            "from rlinf.scheduler import HTTPClient",
            "async def main():",
            "    torch.cuda.set_device(0)",
            "    async with HTTPClient(sys.argv[1], transport='connection', device=torch.device('cuda:0')) as cli:",
            "        x = torch.arange(32768, dtype=torch.float32, device='cuda:0')",
            "        reply = await cli.post('/echo', {'t': x})",
            "        assert reply['t'].device == torch.device('cuda:0'), f'Got {reply[\"t\"].device}'",
            "        assert torch.equal(reply['t'].cpu(), x.cpu() + 2.0)",
            "        print('MISMATCHED_MASK_IPC_OK')",
            "asyncio.run(main())",
        ]
    )

    srv_env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1")
    cli_env = dict(os.environ, CUDA_VISIBLE_DEVICES="1")
    srv_proc = subprocess.Popen(
        [sys.executable, "-c", server_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=srv_env,
    )
    try:
        assert srv_proc.stdout is not None
        ready = srv_proc.stdout.readline().strip()
        assert ready.startswith("READY "), f"Server failed to start: {ready}"
        url = ready.split(" ", 1)[1]
        res = subprocess.run(
            [sys.executable, "-c", client_code, url],
            capture_output=True,
            text=True,
            timeout=45,
            env=cli_env,
            check=False,
        )
        assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
        assert "MISMATCHED_MASK_IPC_OK" in res.stdout
    finally:
        srv_proc.terminate()
        _cleanup_procs([srv_proc])


def test_state_dict_metadata_and_rlinf_http_json_tensor_requests():
    """J-F1 & A-F3: OrderedDict._metadata preserved on binary transports & http-json tags tensors for RLinf."""
    from torch.ao.quantization import MinMaxObserver

    orig_obs = MinMaxObserver(eps=0.125)
    orig_obs(torch.tensor([-2.0, 3.0], dtype=torch.float32))
    orig_sd = orig_obs.state_dict()
    assert hasattr(orig_sd, "_metadata")

    # J-F1: Direct BinaryFrameCodec encode/decode and split/reassemble preserve _metadata.
    codec = BinaryFrameCodec()
    decoded_frame = codec.decode(codec.encode(orig_sd))
    assert getattr(decoded_frame, "_metadata", None) == orig_sd._metadata
    probe_frame = MinMaxObserver()
    probe_frame.load_state_dict(decoded_frame, strict=True)
    assert float(probe_frame.eps) == pytest.approx(0.125)

    skel, cpu_ts, gpu_ts = codec.split_payload(orig_sd)
    decoded_split = codec.reassemble_payload(skel, cpu_ts, gpu_ts)
    assert getattr(decoded_split, "_metadata", None) == orig_sd._metadata
    probe_split = MinMaxObserver()
    probe_split.load_state_dict(decoded_split, strict=True)
    assert float(probe_split.eps) == pytest.approx(0.125)

    # m5: OrderedDict with non-scalar keys (tuple, bigint) round-trips in encode/decode.
    from collections import OrderedDict

    non_scalar_od = OrderedDict([((1, 2), "pair"), (1 << 80, "big")])
    assert codec.decode(codec.encode(non_scalar_od)) == non_scalar_od

    async def _run() -> None:
        srv = HTTPServer(host="127.0.0.1", port=0)

        async def _echo_sd(payload: Any) -> Any:
            return payload

        async def _add_one(payload: Any) -> dict[str, Any]:
            return {"obs": payload["obs"] + 1.0}

        srv.post("/sd", _echo_sd)
        srv.post("/add", _add_one)
        async with srv:
            # J-F1: Versioned state_dict round-trip over connection, ws-stream, and http-frame.
            for mode in ("connection", "ws-stream", "http-frame"):
                async with HTTPClient(srv.url, transport=mode) as cli:
                    restored = await cli.post("/sd", orig_sd)
                    assert getattr(restored, "_metadata", None) == orig_sd._metadata
                    loaded = MinMaxObserver()
                    loaded.load_state_dict(restored, strict=True)
                    assert float(loaded.eps) == pytest.approx(0.125)

            # A-F3: Explicit transport="http-json" against an RLinf server preserves Tensor inputs.
            async with HTTPClient(srv.url, transport="http-json") as cli:
                reply = await cli.post(
                    "/add", {"obs": torch.zeros((2, 2), dtype=torch.float32)}
                )
                assert isinstance(reply["obs"], torch.Tensor)
                assert torch.equal(
                    reply["obs"], torch.ones((2, 2), dtype=torch.float32)
                )

        # M1: Explicit transport="http-json" against an external non-RLinf JSON server sends plain JSON.
        ext_app = web.Application()

        async def _ext_sum(request: web.Request) -> web.Response:
            data = await request.json()
            return web.json_response({"sum": float(sum(data["x"]))})

        ext_app.router.add_post("/sum", _ext_sum)
        runner = web.AppRunner(ext_app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        try:
            ext_port = site._server.sockets[0].getsockname()[1]
            ext_url = f"http://127.0.0.1:{ext_port}"
            async with HTTPClient(ext_url, transport="http-json") as ext_cli:
                res = await ext_cli.post("/sum", {"x": torch.tensor([1.0, 2.0, 3.0])})
                assert res == {"sum": 6.0}
        finally:
            await runner.cleanup()

    asyncio.run(_run())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_bidirectional_uncertain_peer_p2p_channel_isolation():
    """F1: Bidirectional P2P with rel == 0 keeps send/recv CPU channels isolated."""
    worker_code = "\n".join(
        [
            "import os, socket, sys, torch",
            "from datetime import timedelta",
            "import torch.distributed as dist",
            "from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec",
            "from rlinf.scheduler.transport import AccelPlane",
            "from rlinf.scheduler.transport.cpu_plane import SocketStreamIO",
            "rank = int(sys.argv[1])",
            "master_port = int(sys.argv[2])",
            "mode = sys.argv[3]",
            "torch.cuda.set_device(0)",
            "host_id = SocketStreamIO.get_host_id()",
            "accel_type = AccelPlane.detect_host_ccl()[0]",
            "other_pid = os.getpid() + 1",
            "peers = (",
            "    PeerSpec(rank=0, name='peer0', ip='127.0.0.1', host_id=host_id, pid=other_pid if rank == 1 else os.getpid(), accelerator_type=accel_type, device_uuid=None),",
            "    PeerSpec(rank=1, name='peer1', ip='127.0.0.1', host_id=host_id, pid=other_pid if rank == 0 else os.getpid(), accelerator_type=accel_type, device_uuid=None),",
            ")",
            "spec = ConnectionSpec(name=f'uncertain_bidir_{mode}_{master_port}', peers=peers, master_addr='127.0.0.1', master_port=master_port)",
            "store = dist.TCPStore('127.0.0.1', master_port, None, is_master=False, timeout=timedelta(seconds=20), wait_for_workers=False)",
            "conn = Connection(spec, rank=rank, store=store, start_work_queues=True, local_device=torch.device('cuda:0'))",
            "try:",
            "    assert conn._check_same_device_with_peer() == 0",
            "    for step in range(12):",
            "        if mode == 'both_gpu':",
            "            tx = torch.full((4096,), float(rank * 100 + step), dtype=torch.float32, device='cuda:0')",
            "            s_work = conn.send(tx, async_op=True)",
            "            r_work = conn.recv(async_op=True)",
            "            s_work.wait()",
            "            rx = r_work.wait()",
            "            expected = float((1 - rank) * 100 + step)",
            "            assert rx.device == torch.device('cuda:0')",
            "            assert torch.equal(rx.cpu(), torch.full((4096,), expected))",
            "            tx2 = torch.full((2048,), float(rank * 1000 + step), dtype=torch.float32, device='cuda:0')",
            "            rx2 = torch.empty((2048,), dtype=torch.float32, device='cuda:0')",
            "            sw2 = conn.send_tensor(tx2, async_op=True)",
            "            rw2 = conn.recv_tensor(rx2, async_op=True)",
            "            sw2.wait()",
            "            rw2.wait()",
            "            assert torch.equal(rx2.cpu(), torch.full((2048,), float((1 - rank) * 1000 + step)))",
            "        else:",
            "            if rank == 0:",
            "                tx = {'tag': step, 'gpu': torch.full((4096,), float(step), dtype=torch.float32, device='cuda:0')}",
            "            else:",
            "                tx = {'tag': step, 'cpu': torch.full((4096,), float(step + 50), dtype=torch.float32, device='cpu')}",
            "            s_work = conn.send(tx, async_op=True)",
            "            r_work = conn.recv(async_op=True)",
            "            s_work.wait()",
            "            rx = r_work.wait()",
            "            assert rx['tag'] == step",
            "            if rank == 0:",
            "                assert rx['cpu'].is_cpu and torch.equal(rx['cpu'], torch.full((4096,), float(step + 50)))",
            "            else:",
            "                assert rx['gpu'].device == torch.device('cuda:0') and torch.equal(rx['gpu'].cpu(), torch.full((4096,), float(step)))",
            "    print(f'BIDIR_OK_{mode}_{rank}')",
            "finally:",
            "    conn.close()",
        ]
    )

    for mode in ("both_gpu", "gpu_vs_cpu"):
        port, _master_store = _open_parent_tcp_store(timeout_s=30)
        p0 = subprocess.Popen(
            [sys.executable, "-c", worker_code, "0", str(port), mode],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        p1 = subprocess.Popen(
            [sys.executable, "-c", worker_code, "1", str(port), mode],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            out0, err0 = p0.communicate(timeout=45)
            out1, err1 = p1.communicate(timeout=45)
            assert p0.returncode == 0 and p1.returncode == 0, (
                f"mode={mode} rc=({p0.returncode}, {p1.returncode})\n"
                f"--- rank0 ---\n{out0}\n{err0}\n"
                f"--- rank1 ---\n{out1}\n{err1}"
            )
            assert f"BIDIR_OK_{mode}_0" in out0
            assert f"BIDIR_OK_{mode}_1" in out1
        finally:
            _cleanup_procs([p0, p1])
            del _master_store


def test_2rank_concurrent_send_recv_and_broadcast_and_http_delete_fd_reuse():
    """Wave-2 F1, F2, F7: 2-rank P2P+broadcast isolation, DELETE epoll FD reuse, WS cancel."""
    # F1: 2-rank concurrent send/recv + broadcast over CPU and (when available) GPU IPC/uncertain.
    worker_code = "\n".join(
        [
            "import os, sys, torch",
            "from datetime import timedelta",
            "import torch.distributed as dist",
            "from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec, WorkerAddress",
            "from rlinf.scheduler.hardware import AcceleratorType",
            "from rlinf.scheduler.transport import AccelPlane",
            "from rlinf.scheduler.transport.cpu_plane import SocketStreamIO",
            "rank = int(sys.argv[1])",
            "master_port = int(sys.argv[2])",
            "mode = sys.argv[3]",
            "use_gpu = mode != 'cpu'",
            "if use_gpu:",
            "    torch.cuda.set_device(0)",
            "host_id = SocketStreamIO.get_host_id()",
            "accel_type = AccelPlane.detect_host_ccl()[0] if use_gpu else AcceleratorType.NO_ACCEL",
            "other_pid = os.getpid() + 1",
            "dev_ids = (0,) if mode == 'gpu_same' else ((0, 1) if mode == 'gpu_uncertain' else ())",
            "addr0 = WorkerAddress('BcastP2P', 0)",
            "addr1 = WorkerAddress('BcastP2P', 1)",
            "peers = (",
            "    PeerSpec(rank=0, name=addr0.get_name(), ip='127.0.0.1', host_id=host_id, pid=other_pid if rank == 1 else os.getpid(), accelerator_type=accel_type, node_rank=0, global_accelerator_ids=dev_ids, address=addr0),",
            "    PeerSpec(rank=1, name=addr1.get_name(), ip='127.0.0.1', host_id=host_id, pid=other_pid if rank == 0 else os.getpid(), accelerator_type=accel_type, node_rank=0, global_accelerator_ids=dev_ids, address=addr1),",
            ")",
            "spec = ConnectionSpec(name=f'p2p_bcast_{mode}_{master_port}', peers=peers, master_addr='127.0.0.1', master_port=master_port)",
            "store = dist.TCPStore('127.0.0.1', master_port, None, is_master=False, timeout=timedelta(seconds=20), wait_for_workers=False)",
            "local_dev = torch.device('cuda:0') if use_gpu else None",
            "conn = Connection(spec, rank=rank, store=store, start_work_queues=True, local_device=local_dev)",
            "try:",
            "    for step in range(10):",
            "        p2p_tx = torch.full((4096,), float(rank * 100 + step), dtype=torch.float32, device='cuda:0' if use_gpu else 'cpu')",
            "        bcast_src = torch.full((8192,), float(500 + step), dtype=torch.float32, device='cuda:0' if use_gpu else 'cpu') if rank == 0 else None",
            "        sw = conn.send(p2p_tx, async_op=True)",
            "        rw = conn.recv(async_op=True)",
            "        bw = conn.broadcast(bcast_src, src_addr=addr0, async_op=True)",
            "        sw.wait()",
            "        p2p_rx = rw.wait()",
            "        bcast_rx = bw.wait()",
            "        assert torch.equal(p2p_rx.cpu(), torch.full((4096,), float((1 - rank) * 100 + step)))",
            "        assert torch.equal(bcast_rx.cpu(), torch.full((8192,), float(500 + step)))",
            "        if use_gpu:",
            "            assert p2p_rx.device == torch.device('cuda:0') and bcast_rx.device == torch.device('cuda:0')",
            "    print(f'P2P_BCAST_OK_{mode}_{rank}')",
            "finally:",
            "    conn.close()",
        ]
    )

    modes = ["cpu"]
    if torch.cuda.is_available():
        modes.extend(["gpu_same", "gpu_uncertain"])
    for mode in modes:
        port, _master_store = _open_parent_tcp_store(timeout_s=30)
        p0 = subprocess.Popen(
            [sys.executable, "-c", worker_code, "0", str(port), mode],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        p1 = subprocess.Popen(
            [sys.executable, "-c", worker_code, "1", str(port), mode],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            out0, err0 = p0.communicate(timeout=45)
            out1, err1 = p1.communicate(timeout=45)
            assert p0.returncode == 0, f"rank0 ({mode}): {out0}\n{err0}"
            assert p1.returncode == 0, f"rank1 ({mode}): {out1}\n{err1}"
            assert f"P2P_BCAST_OK_{mode}_0" in out0
            assert f"P2P_BCAST_OK_{mode}_1" in out1
        finally:
            _cleanup_procs([p0, p1])
            del _master_store

    # F2 & F7: DELETE /__rlinf_connection__ detaches epoll reader before closing FD so
    # immediately reused FDs wake normally; ws-stream catches client cancel cleanly.
    async def _check_http_fd_reuse_and_ws_cancel() -> None:
        import aiohttp

        loop = asyncio.get_running_loop()
        unhandled: list[dict[str, Any]] = []
        prev_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _l, ctx: unhandled.append(ctx))

        srv = HTTPServer(host="127.0.0.1", port=0)
        ws_handler_started = asyncio.Event()

        async def _echo(payload: Any) -> Any:
            return payload

        async def _slow_ws(payload: Any) -> Any:
            ws_handler_started.set()
            await asyncio.sleep(0.15)
            return payload

        srv.post("/echo", _echo)
        srv.post("/slow", _slow_ws)
        try:
            async with srv:
                # F2: open connection, complete one RPC so server parks in epoll reader,
                # record its incoming socket FD, trigger DELETE, then reuse that FD.
                cli = HTTPClient(srv.url, transport="connection")
                try:
                    reply = await cli.post("/echo", {"v": 42})
                    assert reply == {"v": 42}
                    await asyncio.sleep(0.05)
                    assert len(srv._connections) == 1
                    conn_id = next(iter(srv._connections))
                    srv_conn = srv._connections[conn_id]
                    assert srv_conn._transport is not None
                    in_socks = list(
                        srv_conn._transport._cpu_plane._incoming_conns.values()
                    )
                    assert in_socks
                    watched_fd = in_socks[0].fileno()
                    assert watched_fd >= 0

                    async with aiohttp.ClientSession() as sess:
                        async with sess.delete(
                            f"{srv.url}/__rlinf_connection__/{conn_id}"
                        ) as resp:
                            assert resp.status == 200

                    # Selector must not retain a stale key for watched_fd, and reusing
                    # the FD (by opening fresh sockets) must receive readable wakeups.
                    selector_map = getattr(
                        getattr(loop, "_selector", None), "_fd_to_key", {}
                    )
                    assert watched_fd not in selector_map

                    allocated: list[socket.socket] = []
                    reused: tuple[socket.socket, socket.socket] | None = None
                    try:
                        for _ in range(32):
                            a, b = socket.socketpair()
                            allocated.extend([a, b])
                            if a.fileno() == watched_fd:
                                reused = (a, b)
                                break
                            if b.fileno() == watched_fd:
                                reused = (b, a)
                                break
                        assert reused is not None, (
                            f"Could not reuse closed FD {watched_fd}"
                        )
                        rd_sock, wr_sock = reused
                        rd_sock.setblocking(False)
                        fired = asyncio.Event()
                        loop.add_reader(rd_sock.fileno(), fired.set)
                        try:
                            wr_sock.sendall(b"x")
                            await asyncio.wait_for(fired.wait(), timeout=1.0)
                        finally:
                            loop.remove_reader(rd_sock.fileno())
                    finally:
                        for s in allocated:
                            s.close()
                finally:
                    await cli.close()

                # F7: cancel ws-stream RPC while server handler is in flight; no unhandled error.
                ws_cli = HTTPClient(srv.url, transport="ws-stream")
                rpc_task = asyncio.create_task(ws_cli.post("/slow", {"k": 1}))
                await asyncio.wait_for(ws_handler_started.wait(), timeout=5.0)
                rpc_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await rpc_task
                await ws_cli.close()
                await asyncio.sleep(0.25)
                assert not unhandled, f"Unhandled server exceptions: {unhandled}"
        finally:
            loop.set_exception_handler(prev_handler)

    asyncio.run(_check_http_fd_reuse_and_ws_cancel())


def test_cpu_only_payloads_keep_cuda_uninitialized_and_start_rollback_detaches_reader():
    """Wave-3 F1 & F6: pure-CPU RPC/broadcast keep CUDA uninitialized; start rollback detaches epoll reader."""
    # F1 (part 1): BinaryFrameCodec.reassemble_payload resolves target_accel_device lazily.
    codec = BinaryFrameCodec()
    calls = 0

    def _lazy_dev() -> torch.device:
        nonlocal calls
        calls += 1
        return torch.device("cpu")

    skel_cpu, cpu_ts, accel_ts = codec.split_payload(
        {"t": torch.tensor([1.0, 2.0]), "arr": np.arange(3, dtype=np.int32), "s": "ok"}
    )
    out_cpu = codec.reassemble_payload(
        skel_cpu, cpu_ts, accel_ts, target_accel_device=_lazy_dev
    )
    assert calls == 0
    assert torch.equal(out_cpu["t"], torch.tensor([1.0, 2.0]))
    assert np.array_equal(out_cpu["arr"], np.arange(3, dtype=np.int32))
    assert out_cpu["s"] == "ok"

    # F1 (part 2): Subprocess HTTPClient/HTTPServer pure-CPU frame RPC and 2-rank pure-CPU
    # Connection.broadcast never initialize CUDA on GPU hosts.
    http_cpu_code = "\n".join(
        [
            "import asyncio, numpy as np, torch",
            "from rlinf.scheduler import HTTPClient, HTTPServer",
            "async def main():",
            "    srv = HTTPServer(host='127.0.0.1', port=0)",
            "    async def _echo(payload):",
            "        return payload",
            "    srv.post('/echo', _echo)",
            "    async with srv:",
            "        cli = HTTPClient(srv.url, transport='connection')",
            "        try:",
            "            reply = await cli.post('/echo', {'t': torch.arange(4, dtype=torch.float32), 'a': np.array([1, 2], dtype=np.int16)})",
            "            assert torch.equal(reply['t'], torch.arange(4, dtype=torch.float32))",
            "            assert np.array_equal(reply['a'], np.array([1, 2], dtype=np.int16))",
            "        finally:",
            "            await cli.close()",
            "    assert not torch.cuda.is_initialized(), 'pure-CPU HTTP connection initialized CUDA'",
            "    print('HTTP_CPU_NO_CUDA_OK')",
            "asyncio.run(main())",
        ]
    )
    res_http = subprocess.run(
        [sys.executable, "-c", http_cpu_code],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_http.returncode == 0, f"{res_http.stdout}\n{res_http.stderr}"
    assert "HTTP_CPU_NO_CUDA_OK" in res_http.stdout

    bcast_cpu_code = "\n".join(
        [
            "import os, sys, torch",
            "from datetime import timedelta",
            "import torch.distributed as dist",
            "from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec, WorkerAddress",
            "from rlinf.scheduler.hardware import AcceleratorType",
            "from rlinf.scheduler.transport.cpu_plane import SocketStreamIO",
            "rank = int(sys.argv[1])",
            "port = int(sys.argv[2])",
            "host_id = SocketStreamIO.get_host_id()",
            "addr0 = WorkerAddress('CpuNoCuda', 0)",
            "addr1 = WorkerAddress('CpuNoCuda', 1)",
            "other_pid = os.getpid() + 1",
            "peers = (",
            "    PeerSpec(rank=0, name=addr0.get_name(), ip='127.0.0.1', host_id=host_id, pid=other_pid if rank == 1 else os.getpid(), accelerator_type=AcceleratorType.NO_ACCEL, node_rank=0, global_accelerator_ids=(), address=addr0),",
            "    PeerSpec(rank=1, name=addr1.get_name(), ip='127.0.0.1', host_id=host_id, pid=other_pid if rank == 0 else os.getpid(), accelerator_type=AcceleratorType.NO_ACCEL, node_rank=0, global_accelerator_ids=(), address=addr1),",
            ")",
            "spec = ConnectionSpec(name=f'cpu_no_cuda_{port}', peers=peers, master_addr='127.0.0.1', master_port=port)",
            "store = dist.TCPStore('127.0.0.1', port, None, is_master=False, timeout=timedelta(seconds=20), wait_for_workers=False)",
            "conn = Connection(spec, rank=rank, store=store, start_work_queues=True, local_device=None)",
            "try:",
            "    src_payload = {'t': torch.arange(8, dtype=torch.float32)} if rank == 0 else None",
            "    rx = conn.broadcast(src_payload, src_addr=addr0)",
            "    assert torch.equal(rx['t'], torch.arange(8, dtype=torch.float32))",
            "    assert not torch.cuda.is_initialized(), 'pure-CPU broadcast initialized CUDA'",
            "    print(f'BCAST_CPU_NO_CUDA_OK_{rank}')",
            "finally:",
            "    conn.close()",
        ]
    )
    bcast_port, _master_store = _open_parent_tcp_store(timeout_s=30)
    p0 = subprocess.Popen(
        [sys.executable, "-c", bcast_cpu_code, "0", str(bcast_port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p1 = subprocess.Popen(
        [sys.executable, "-c", bcast_cpu_code, "1", str(bcast_port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out0, err0 = p0.communicate(timeout=30)
        out1, err1 = p1.communicate(timeout=30)
        assert p0.returncode == 0, f"rank0: {out0}\n{err0}"
        assert p1.returncode == 0, f"rank1: {out1}\n{err1}"
        assert "BCAST_CPU_NO_CUDA_OK_0" in out0
        assert "BCAST_CPU_NO_CUDA_OK_1" in out1
    finally:
        _cleanup_procs([p0, p1])
        del _master_store

    # F6: HTTPServer.start() rollback detaches epoll readers before closing sockets.
    async def _check_start_rollback_detaches_reader() -> None:
        loop = asyncio.get_running_loop()
        watched_fd: int | None = None
        cli_holder: list[HTTPClient] = []

        async def _failing_on_start(url: str) -> None:
            nonlocal watched_fd
            cli = HTTPClient(url, transport="connection")
            cli_holder.append(cli)
            reply = await cli.post("/echo", {"k": 9})
            assert reply == {"k": 9}
            await asyncio.sleep(0.05)
            assert len(srv._connections) == 1
            srv_conn = next(iter(srv._connections.values()))
            assert srv_conn._transport is not None
            in_socks = list(srv_conn._transport._cpu_plane._incoming_conns.values())
            assert in_socks
            watched_fd = in_socks[0].fileno()
            assert watched_fd >= 0
            raise RuntimeError("boom during on_start")

        srv = HTTPServer(host="127.0.0.1", port=0)
        srv._set_lifecycle_hooks(on_start=_failing_on_start)

        async def _echo(payload: Any) -> Any:
            return payload

        srv.post("/echo", _echo)
        try:
            with pytest.raises(RuntimeError, match="boom during on_start"):
                await srv.start()
            assert watched_fd is not None
            assert not srv._connections
            assert not srv._connection_tasks
            assert not srv._connection_detach_readers
            selector_map = getattr(getattr(loop, "_selector", None), "_fd_to_key", {})
            assert watched_fd not in selector_map

            allocated: list[socket.socket] = []
            reused: tuple[socket.socket, socket.socket] | None = None
            try:
                for _ in range(32):
                    a, b = socket.socketpair()
                    allocated.extend([a, b])
                    if a.fileno() == watched_fd:
                        reused = (a, b)
                        break
                    if b.fileno() == watched_fd:
                        reused = (b, a)
                        break
                assert reused is not None, f"Could not reuse closed FD {watched_fd}"
                rd_sock, wr_sock = reused
                rd_sock.setblocking(False)
                fired = asyncio.Event()
                loop.add_reader(rd_sock.fileno(), fired.set)
                try:
                    wr_sock.sendall(b"x")
                    await asyncio.wait_for(fired.wait(), timeout=1.0)
                finally:
                    loop.remove_reader(rd_sock.fileno())
            finally:
                for s in allocated:
                    s.close()
        finally:
            for cli in cli_holder:
                await cli.close()

    asyncio.run(_check_start_rollback_detaches_reader())


@pytest.mark.placement
def test_http_endpoint_registration_fencing_and_conj_neg_tensors():
    """Wave-4 F2 & F4: HTTP endpoint ownership/fencing on Worker shutdown and conj/neg tensors."""
    from rlinf.scheduler.manager.connection_manager import ConnectionManager
    from rlinf.scheduler.transport.cpu_plane import CPUTensorGroup

    # F2 (part 1): ConnectionManager.unregister_http_endpoint respects expected_url fencing.
    local_mgr = ConnectionManager()
    local_mgr.register_http_endpoint("svc_fence", "http://127.0.0.1:11111")
    local_mgr.register_http_endpoint("svc_fence", "http://127.0.0.1:22222")
    local_mgr.unregister_http_endpoint(
        "svc_fence", expected_url="http://127.0.0.1:11111"
    )
    assert local_mgr.get_http_endpoint("svc_fence") == "http://127.0.0.1:22222"
    local_mgr.unregister_http_endpoint(
        "svc_fence", expected_url="http://127.0.0.1:22222"
    )
    assert local_mgr.get_http_endpoint("svc_fence") is None

    # F2 (part 2): Live Ray Cluster — register=False shutdown and stale owner shutdown
    # must never delete another worker's active registered endpoint.
    cluster = Cluster(num_nodes=1)
    placement = NodePlacementStrategy([0])
    svc_name = f"wave4_shared_svc_{os.getpid()}"
    g1 = _HTTPServiceWorker.create_group().launch(
        cluster=cluster, placement_strategy=placement, name="wave4_http_g1"
    )
    g2 = _HTTPServiceWorker.create_group().launch(
        cluster=cluster, placement_strategy=placement, name="wave4_http_g2"
    )
    g3 = _HTTPServiceWorker.create_group().launch(
        cluster=cluster, placement_strategy=placement, name="wave4_http_g3"
    )
    conn_mgr = ConnectionManager.get_proxy()
    try:
        url1 = g1.start_service(svc_name, register=True).wait()[0]
        assert conn_mgr.get_http_endpoint(svc_name) == url1

        # g2 creates an unregistered local server with the same logical name;
        # shutting g2 down must NOT delete g1's registered endpoint.
        url2 = g2.start_service(svc_name, register=False).wait()[0]
        assert url2 != url1
        g2.shutdown()
        assert conn_mgr.get_http_endpoint(svc_name) == url1

        # g3 replaces the cluster registration; late shutdown of stale owner g1
        # must NOT delete g3's active endpoint.
        url3 = g3.start_service(svc_name, register=True).wait()[0]
        assert url3 != url1
        assert conn_mgr.get_http_endpoint(svc_name) == url3
        g1.shutdown()
        assert conn_mgr.get_http_endpoint(svc_name) == url3

        # Shutting down the active owner g3 cleans up its registered endpoint.
        g3.shutdown()
        assert conn_mgr.get_http_endpoint(svc_name) is None
    finally:
        for grp in (g1, g2, g3):
            try:
                grp.shutdown()
            except Exception:
                pass
        conn_mgr.unregister_http_endpoint(svc_name)

    # F4: Lazy conjugate and negative view tensors round-trip through codec and CPUTensorGroup.
    codec = BinaryFrameCodec()
    c64 = torch.complex(
        torch.tensor([1.0, 2.0, -3.0, 4.0], dtype=torch.float32),
        torch.tensor([5.0, -6.0, 7.0, -8.0], dtype=torch.float32),
    )
    c64_conj = c64.conj()
    assert c64_conj.is_conj() and c64_conj.is_contiguous()
    neg_view = c64_conj.imag
    assert neg_view.is_neg()

    owner, mv = CPUTensorGroup._tensor_raw_view(c64_conj)
    assert owner.dtype == torch.uint8 and len(mv) == c64_conj.numel() * 8
    decoded_raw = torch.frombuffer(bytearray(mv), dtype=torch.complex64).reshape(4)
    assert torch.equal(decoded_raw, c64_conj.resolve_conj())

    with codec.encode_frame({"c": c64_conj, "n": neg_view}) as frame:
        out = codec.decode(b"".join(bytes(c) for c in frame.chunks))
    assert torch.equal(out["c"], c64_conj.resolve_conj())
    assert torch.equal(out["n"], neg_view.resolve_neg())

    skel, cpu_ts, accel_ts = codec.split_payload({"c": c64_conj, "n": neg_view})
    assert not cpu_ts[0].is_conj()
    assert not cpu_ts[1].is_neg()
    rebuilt = codec.reassemble_payload(skel, cpu_ts, accel_ts)
    assert torch.equal(rebuilt["c"], c64_conj.resolve_conj())
    assert torch.equal(rebuilt["n"], neg_view.resolve_neg())

    if torch.cuda.is_available():
        gpu_conj = c64.to("cuda:0").conj()
        assert gpu_conj.is_conj() and gpu_conj.is_contiguous()
        with codec.encode_frame({"g": gpu_conj}) as gframe:
            gout = codec.decode(b"".join(bytes(c) for c in gframe.chunks))
        assert torch.equal(gout["g"], c64_conj.resolve_conj())
        gskel, gcpu_ts, gaccel_ts = codec.split_payload(
            {"g": gpu_conj}, small_accel_inline_bytes=0
        )
        assert len(gaccel_ts) == 1 and not gaccel_ts[0].is_conj()
        assert torch.equal(gaccel_ts[0].cpu(), c64_conj.resolve_conj())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_same_gpu_cuda_ipc_preserves_conj_and_neg_views():
    """Wave-5 F1: same-GPU CUDA IPC send, send_tensor, and broadcast preserve conj() and _neg_view()."""
    worker_code = "\n".join(
        [
            "import os, sys, torch",
            "from datetime import timedelta",
            "import torch.distributed as dist",
            "from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec, WorkerAddress",
            "from rlinf.scheduler.transport import AccelPlane",
            "from rlinf.scheduler.transport.cpu_plane import SocketStreamIO",
            "rank = int(sys.argv[1])",
            "port = int(sys.argv[2])",
            "torch.cuda.set_device(0)",
            "host_id = SocketStreamIO.get_host_id()",
            "accel_type = AccelPlane.detect_host_ccl()[0]",
            "other_pid = os.getpid() + 1",
            "addr0 = WorkerAddress('IpcConjNeg', 0)",
            "addr1 = WorkerAddress('IpcConjNeg', 1)",
            "peers = (",
            "    PeerSpec(rank=0, name=addr0.get_name(), ip='127.0.0.1', host_id=host_id, pid=other_pid if rank == 1 else os.getpid(), accelerator_type=accel_type, node_rank=0, global_accelerator_ids=(0,), address=addr0),",
            "    PeerSpec(rank=1, name=addr1.get_name(), ip='127.0.0.1', host_id=host_id, pid=other_pid if rank == 0 else os.getpid(), accelerator_type=accel_type, node_rank=0, global_accelerator_ids=(0,), address=addr1),",
            ")",
            "spec = ConnectionSpec(name=f'ipc_conj_neg_{port}', peers=peers, master_addr='127.0.0.1', master_port=port)",
            "store = dist.TCPStore('127.0.0.1', port, None, is_master=False, timeout=timedelta(seconds=20), wait_for_workers=False)",
            "conn = Connection(spec, rank=rank, store=store, start_work_queues=True, local_device=torch.device('cuda:0'))",
            "base_c = torch.complex(torch.tensor([1.0, 3.0], device='cuda:0'), torch.tensor([2.0, -4.0], device='cuda:0'))",
            "conj_t = base_c.conj()",
            "assert conj_t.is_conj() and conj_t.is_contiguous()",
            "expected_c = conj_t.resolve_conj().clone()",
            "base_f = torch.tensor([1.0, -2.0, 3.0], device='cuda:0')",
            "neg_t = torch._neg_view(base_f)",
            "assert neg_t.is_neg() and neg_t.is_contiguous()",
            "expected_f = neg_t.resolve_neg().clone()",
            "try:",
            "    if rank == 0:",
            "        conn.send({'c': conj_t, 'n': neg_t})",
            "        conn.send_tensor(conj_t)",
            "        conn.send_tensor(neg_t)",
            "        conn.broadcast(conj_t, src_addr=addr0)",
            "        conn.broadcast(neg_t, src_addr=addr0)",
            "    else:",
            "        rx_dict = conn.recv()",
            "        assert torch.equal(rx_dict['c'], expected_c), f'send conj mismatch: {rx_dict[\"c\"]} vs {expected_c}'",
            "        assert torch.equal(rx_dict['n'], expected_f), f'send neg mismatch: {rx_dict[\"n\"]} vs {expected_f}'",
            "        rx_c = torch.empty_like(expected_c)",
            "        conn.recv_tensor(rx_c)",
            "        assert torch.equal(rx_c, expected_c), f'send_tensor conj mismatch: {rx_c} vs {expected_c}'",
            "        rx_f = torch.empty_like(expected_f)",
            "        conn.recv_tensor(rx_f)",
            "        assert torch.equal(rx_f, expected_f), f'send_tensor neg mismatch: {rx_f} vs {expected_f}'",
            "        bc_c = conn.broadcast(None, src_addr=addr0)",
            "        assert torch.equal(bc_c, expected_c), f'broadcast conj mismatch: {bc_c} vs {expected_c}'",
            "        bc_f = conn.broadcast(None, src_addr=addr0)",
            "        assert torch.equal(bc_f, expected_f), f'broadcast neg mismatch: {bc_f} vs {expected_f}'",
            "    print(f'IPC_CONJ_NEG_OK_{rank}')",
            "finally:",
            "    conn.close()",
        ]
    )
    port, _master_store = _open_parent_tcp_store(timeout_s=30)
    p0 = subprocess.Popen(
        [sys.executable, "-c", worker_code, "0", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p1 = subprocess.Popen(
        [sys.executable, "-c", worker_code, "1", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out0, err0 = p0.communicate(timeout=45)
        out1, err1 = p1.communicate(timeout=45)
        assert p0.returncode == 0, f"rank0: {out0}\n{err0}"
        assert p1.returncode == 0, f"rank1: {out1}\n{err1}"
        assert "IPC_CONJ_NEG_OK_0" in out0
        assert "IPC_CONJ_NEG_OK_1" in out1
    finally:
        _cleanup_procs([p0, p1])
        del _master_store


def test_http_concurrent_handshakes_short_timeout_and_cached_accel_model(monkeypatch):
    """Wave-6 F1: concurrent short-timeout handshakes succeed with use_libuv=False and cached model probe."""
    from rlinf.scheduler.transport import accel_plane as ap_mod

    probe_calls = 0
    orig_get_model = ap_mod.AcceleratorUtil.get_accelerator_model

    def _counting_get_model(accel_type):
        nonlocal probe_calls
        probe_calls += 1
        return orig_get_model(accel_type)

    monkeypatch.setattr(
        ap_mod.AcceleratorUtil, "get_accelerator_model", _counting_get_model
    )
    ap_mod.AccelPlane._accel_model_cache.clear()

    async def _run_bursts() -> None:
        for burst in range(3):
            srv = HTTPServer(
                host="127.0.0.1",
                port=0,
                timeout_s=1.0,
            )

            async def _echo(payload: Any) -> Any:
                return payload

            srv.post("/echo", _echo)
            async with srv:
                clients = [
                    HTTPClient(srv.url, transport="connection", timeout_s=15.0)
                    for _ in range(12)
                ]
                try:
                    replies = await asyncio.gather(
                        *(
                            cli.post("/echo", {"burst": burst, "idx": i})
                            for i, cli in enumerate(clients)
                        )
                    )
                    assert [r["idx"] for r in replies] == list(range(12))
                    assert srv._connections
                    for server_conn in srv._connections.values():
                        server_cpu = server_conn._transport._cpu_plane
                        assert server_cpu._timeout_s == 1.0
                        assert server_cpu._connect_timeout_s == 15.0
                finally:
                    await asyncio.gather(*(cli.close() for cli in clients))

    asyncio.run(_run_bursts())
    # Accelerator model is queried at most once per process across 36 concurrent handshakes.
    assert probe_calls <= 1


class _Wave7UnregisteredPayload:
    def __init__(self, value: int) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _Wave7UnregisteredPayload) and self.value == other.value
        )


def test_wave7_http_custom_objects_compression_ndarray_native_and_ipv6_url(monkeypatch):
    """Wave-7: HTTP custom-object/dataclass round-trip, standalone compression, native ndarray, IPv6 URL."""
    import dataclasses

    from rlinf.scheduler import Connection
    from rlinf.scheduler.transport.accel_plane import AccelPlane

    @dataclasses.dataclass
    class _UnregDC:
        x: int
        t: torch.Tensor

    # Custom Python objects and unregistered dataclasses round-trip automatically across HTTP transports
    # while sibling tensors stay on the fast data plane.
    async def _check_http_custom_payloads() -> None:
        srv = HTTPServer(host="127.0.0.1", port=0)

        async def _echo(payload: Any) -> Any:
            return payload

        srv.post("/echo", _echo)
        async with srv:
            for mode in ("connection", "ws-stream", "http-frame"):
                cli = HTTPClient(srv.url, transport=mode)
                try:
                    t = torch.arange(8, dtype=torch.float32)
                    rep = await cli.post(
                        "/echo",
                        {
                            "obj": _Wave7UnregisteredPayload(7),
                            "dc": _UnregDC(3, t),
                            "obj_arr": np.array([{"a": 1}, "b"], dtype=object),
                        },
                    )
                    assert rep["obj"] == _Wave7UnregisteredPayload(7)
                    assert isinstance(rep["dc"], _UnregDC) and rep["dc"].x == 3
                    assert torch.equal(rep["dc"].t, t)
                    assert rep["obj_arr"].dtype == object
                    assert rep["obj_arr"].tolist() == [{"a": 1}, "b"]
                finally:
                    await cli.close()

    asyncio.run(_check_http_custom_payloads())

    # Direct codec/Connection/AccelPlane fallback round-trips.
    codec = BinaryFrameCodec()
    skel_pkl, cpu_ts, accel_ts = codec.split_payload(
        {"x": _Wave7UnregisteredPayload(9)}
    )
    assert codec.reassemble_payload(skel_pkl, cpu_ts, accel_ts) == {
        "x": _Wave7UnregisteredPayload(9)
    }

    conn = Connection(None, start_work_queues=False)
    raw_meta = conn._encode_meta(_Wave7UnregisteredPayload(1))
    assert raw_meta.startswith(b"PKL1")
    assert conn._decode_meta(raw_meta) == _Wave7UnregisteredPayload(1)
    assert torch.equal(
        AccelPlane.unpack_ipc_tensor((lambda: torch.ones(4), ()), "cpu"),
        torch.ones(4),
    )

    # M3: Standalone Connection honors BinaryFrameCodec(compression='lz4'|'zstd').
    big_t = torch.zeros((1024, 1024), dtype=torch.float32)
    for comp_name in ("lz4", "zstd"):
        comp_codec = BinaryFrameCodec(compression=comp_name)
        if comp_codec._get_native_codec(comp_name) is None:
            continue
        probe_conn = Connection(None, codec=comp_codec, start_work_queues=False)
        wire_ts, meta, leases = probe_conn._compress_cpu_tensors([big_t])
        assert leases == []
        assert meta is not None and meta.codec == comp_name
        assert meta.compressed_numel[0] is not None
        assert meta.compressed_numel[0] < big_t.numel() * big_t.element_size() // 10
        restored = probe_conn._decompress_cpu_tensor(
            wire_ts[0],
            tuple(big_t.shape),
            big_t.dtype,
            meta.compressed_numel[0],
            comp_name,
        )
        assert torch.equal(restored, big_t)

        async def _check_http_conn_comp(c_name: str = comp_name) -> None:
            srv_c = HTTPServer(host="127.0.0.1", port=0, compression=c_name)

            async def _echo(payload: Any) -> Any:
                return payload

            srv_c.post("/echo", _echo)
            async with srv_c:
                cli_c = HTTPClient(
                    srv_c.url,
                    transport="connection",
                    compression=c_name,
                )
                try:
                    rep = await cli_c.post("/echo", {"big": big_t})
                    assert torch.equal(rep["big"], big_t)
                finally:
                    await cli_c.close()

        asyncio.run(_check_http_conn_comp())

    # M4: BinaryFrameCodec._compress uses native ctypes for np.ndarray even without Python lz4/zstandard.
    arr = np.zeros((512, 512), dtype=np.float32)
    ro_arr = arr.copy()
    ro_arr.setflags(write=False)
    for comp_name in ("lz4", "zstd"):
        comp_codec = BinaryFrameCodec(compression=comp_name)
        if comp_codec._get_native_codec(comp_name) is None:
            continue
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "lz4", None)
            mp.setitem(sys.modules, "lz4.block", None)
            mp.setitem(sys.modules, "zstandard", None)
            with comp_codec.encode_frame({"a": arr, "ro": ro_arr}) as frame:
                raw_bytes = b"".join(bytes(c) for c in frame.chunks)
            assert len(raw_bytes) < arr.nbytes // 4
            decoded = comp_codec.decode(raw_bytes)
            assert np.array_equal(decoded["a"], arr)
            assert np.array_equal(decoded["ro"], ro_arr)

    # m7: HTTPServer.url rewrites IPv6 wildcard '::' to '[::1]'.
    ipv6_srv = HTTPServer(host="::", port=0)
    ipv6_srv._bound_port = 12345
    assert ipv6_srv.url == "http://[::1]:12345"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="At least 2 CUDA devices required",
)
def test_wave7_multigpu_http_connection_no_duplicate_gpu_nccl_crash():
    """Wave-7 C2: multi-GPU HTTPServer/HTTPClient routes per-tensor UUIDs without NCCL Duplicate GPU."""
    server_code = "\n".join(
        [
            "import asyncio, sys, torch",
            "from rlinf.scheduler import HTTPServer",
            "mode = sys.argv[1]",
            "async def main():",
            "    if mode == 'envserver_gpu1':",
            "        torch.cuda.set_device(1)",
            "        srv = HTTPServer(host='127.0.0.1', port=0, device=None)",
            "        async def _op(payload):",
            "            return {'t': torch.full((64, 64), 7.0, device='cuda:1')}",
            "    else:",
            "        torch.cuda.set_device(0)",
            "        srv = HTTPServer(host='127.0.0.1', port=0, device='cuda:0')",
            "        async def _op(payload):",
            "            return {'val': float(payload['t'].sum().item()), 'dev': str(payload['t'].device)}",
            "    srv.post('/op', _op)",
            "    async with srv:",
            "        print(f'URL={srv.url}', flush=True)",
            "        await asyncio.sleep(30)",
            "asyncio.run(main())",
        ]
    )
    client_code = "\n".join(
        [
            "import asyncio, sys, torch",
            "from rlinf.scheduler import HTTPClient",
            "mode, url = sys.argv[1], sys.argv[2]",
            "async def main():",
            "    torch.cuda.set_device(1)",
            "    cli = HTTPClient(url, transport='connection', device='cuda:1', timeout_s=15.0)",
            "    try:",
            "        if mode == 'envserver_gpu1':",
            "            rep = await cli.post('/op', {'k': 1})",
            "            assert rep['t'].device == torch.device('cuda:1')",
            "            assert float(rep['t'][0, 0].item()) == 7.0",
            "        else:",
            "            # Send a cuda:0 tensor (same physical GPU as server cuda:0) AND a cuda:1 tensor (cross-GPU).",
            "            t0 = torch.ones((64, 64), device='cuda:0') * 2.0",
            "            r0 = await cli.post('/op', {'t': t0})",
            "            assert r0['val'] == 8192.0 and r0['dev'] == 'cuda:0'",
            "            t1 = torch.ones((64, 64), device='cuda:1') * 3.0",
            "            r1 = await cli.post('/op', {'t': t1})",
            "            assert r1['val'] == 12288.0 and r1['dev'] == 'cuda:0'",
            "    finally:",
            "        await cli.close()",
            "    print(f'MULTIGPU_HTTP_OK_{mode}')",
            "asyncio.run(main())",
        ]
    )

    for mode in ("envserver_gpu1", "explicit_cross_dev"):
        srv_p = subprocess.Popen(
            [sys.executable, "-c", server_code, mode],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert srv_p.stdout is not None
            url_line = srv_p.stdout.readline().strip()
            assert url_line.startswith("URL=http://"), (
                f"Server failed ({mode}): {url_line}\n"
                f"{srv_p.stderr.read() if srv_p.stderr else ''}"
            )
            url = url_line.split("=", 1)[1]
            cli_res = subprocess.run(
                [sys.executable, "-c", client_code, mode, url],
                capture_output=True,
                text=True,
                timeout=45,
            )
            assert cli_res.returncode == 0, (
                f"Client failed ({mode}):\n{cli_res.stdout}\n{cli_res.stderr}"
            )
            assert f"MULTIGPU_HTTP_OK_{mode}" in cli_res.stdout
        finally:
            _cleanup_procs([srv_p])


def test_wave8_loopback_binding_auth_handshake_and_split_payload_types(monkeypatch):
    """Wave-8 C2 & M6: loopback CPUTensorGroup binding + authenticated handshake + dtype/Size split parity."""
    from rlinf.scheduler.transport.cpu_plane import CPUTensorGroup, SocketStreamIO

    # C2 (part 1): Explicit loopback stays on loopback even with GLOO_SOCKET_IFNAME set.
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "eth0")
    monkeypatch.setenv("RLINF_COMM_NET_DEVICES", "eth0")
    assert SocketStreamIO.resolve_local_ip("127.0.0.1") == "127.0.0.1"
    assert SocketStreamIO.resolve_local_ip("localhost") == "127.0.0.1"
    assert SocketStreamIO.resolve_local_ip("::1") == "::1"

    # C2 (part 2) + M6: HTTPServer(host='127.0.0.1') binds 127.0.0.1 only, rejects
    # spoofed/duplicate CPU-plane handshakes, and round-trips torch.dtype & torch.Size.
    async def _run() -> None:
        srv = HTTPServer(host="127.0.0.1", port=0)

        async def _echo(payload: Any) -> Any:
            return payload

        srv.post("/echo", _echo)
        async with srv:
            cli = HTTPClient(srv.url, transport="connection", timeout_s=10.0)
            try:
                sample = {
                    "dt": torch.bfloat16,
                    "sz": torch.Size([2, 3, 4]),
                    "n": 42,
                }
                reply = await cli.post("/echo", sample)
                assert reply["dt"] == torch.bfloat16
                assert reply["sz"] == torch.Size([2, 3, 4])
                assert isinstance(reply["sz"], torch.Size)
                assert reply["n"] == 42

                assert len(srv._connections) == 1
                srv_conn = next(iter(srv._connections.values()))
                cpu_plane = srv_conn._transport._cpu_plane
                assert cpu_plane is not None
                tcp_sock = cpu_plane._listen_socks[0]
                bound_ip, bound_port = tcp_sock.getsockname()[:2]
                assert bound_ip == "127.0.0.1", f"Expected 127.0.0.1, got {bound_ip}"

                # Duplicate incoming handshakes for an already-connected channel must be rejected
                # without closing or replacing the live incoming socket.
                rogue = socket.create_connection(("127.0.0.1", bound_port), timeout=2.0)
                try:
                    hdr = CPUTensorGroup._HANDSHAKE_STRUCT.pack(
                        CPUTensorGroup._HANDSHAKE_MAGIC, 1, 0, 1
                    )
                    rogue.sendall(hdr)
                    rogue.settimeout(1.0)
                    assert rogue.recv(16) == b""
                finally:
                    rogue.close()

                # Legitimate client connection must still be alive and functional.
                reply2 = await cli.post("/echo", {"ok": True, "dt": torch.float16})
                assert reply2 == {"ok": True, "dt": torch.float16}
            finally:
                await cli.close()

    asyncio.run(_run())

    # M6 direct codec parity check.
    codec = BinaryFrameCodec()
    skel, cpu_ts, accel_ts = codec.split_payload(
        {"dt": torch.float32, "sz": torch.Size([5, 6])},
    )
    rebuilt = codec.reassemble_payload(skel, cpu_ts, accel_ts)
    assert rebuilt["dt"] == torch.float32
    assert rebuilt["sz"] == torch.Size([5, 6])
    assert isinstance(rebuilt["sz"], torch.Size)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wave8_no_ccl_cross_stream_sync_nccl_options_and_server_device():
    """Wave-8 C1, M3, M5: cross-stream GPU sync on _no_accel_ccl/standalone WQ, fresh NCCL options, server set_device."""
    import threading

    from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec, WorkerAddress
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.scheduler.transport.cpu_plane import SocketStreamIO

    # C1: Same-PID GPU pair forces _no_accel_ccl=True; verify zero cross-stream corruption
    # in BOTH standalone start_work_queues=True (async_op=True) AND start_work_queues=False (sync).
    torch.cuda.set_device(0)
    host_id = SocketStreamIO.get_host_id()
    pid = os.getpid()
    user_stream = torch.cuda.Stream(device=0)
    for use_wq in (True, False):
        port, (store0, store1) = _make_tcp_stores(2, timeout_s=15)
        addr0 = WorkerAddress(f"NoCclA_{use_wq}", 0)
        addr1 = WorkerAddress(f"NoCclB_{use_wq}", 0)
        peers = (
            PeerSpec(
                rank=0,
                name=addr0.get_name(),
                ip="127.0.0.1",
                host_id=host_id,
                pid=pid,
                accelerator_type=AcceleratorType.NV_GPU,
                address=addr0,
            ),
            PeerSpec(
                rank=1,
                name=addr1.get_name(),
                ip="127.0.0.1",
                host_id=host_id,
                pid=pid,
                accelerator_type=AcceleratorType.NV_GPU,
                address=addr1,
            ),
        )
        spec = ConnectionSpec(
            name=f"wave8_noccl_{use_wq}_{port}",
            peers=peers,
            master_addr="127.0.0.1",
            master_port=port,
        )
        c0_box: list[Connection] = []
        c1_box: list[Connection] = []
        t0 = threading.Thread(
            target=lambda: c0_box.append(
                Connection(
                    spec,
                    rank=0,
                    store=store0,
                    start_work_queues=use_wq,
                    local_device=torch.device("cuda:0"),
                )
            )
        )
        t1 = threading.Thread(
            target=lambda: c1_box.append(
                Connection(
                    spec,
                    rank=1,
                    store=store1,
                    start_work_queues=use_wq,
                    local_device=torch.device("cuda:0"),
                )
            )
        )
        t0.start()
        t1.start()
        t0.join(timeout=15)
        t1.join(timeout=15)
        c0, c1 = c0_box[0], c1_box[0]
        try:
            assert c0._transport is not None and not c0._transport.has_accel_ccl
            src = torch.full(
                (16 * 1024 * 1024,), 3.5, dtype=torch.float32, device="cuda:0"
            )
            torch.cuda.synchronize()
            for it in range(8):
                val = float(it + 1)
                src.fill_(val)
                dst = torch.full_like(src, -999.0)
                torch.cuda.synchronize()
                if use_wq:
                    ws = c0.send_tensor(src, async_op=True)
                    wr = c1.recv_tensor(dst, async_op=True)
                    ws.wait()
                    wr.wait()
                else:
                    sender = threading.Thread(target=c0.send_tensor, args=(src,))
                    sender.start()
                    c1.recv_tensor(dst)
                    sender.join(timeout=15)
                # Read immediately on default stream and on a separate user CUDA stream.
                assert float(dst.min().item()) == val
                assert float(dst.max().item()) == val
                with torch.cuda.stream(user_stream):
                    mn = dst.min()
                    mx = dst.max()
                user_stream.synchronize()
                assert float(mn.item()) == val
                assert float(mx.item()) == val
        finally:
            c0.close()
            c1.close()

    if torch.cuda.device_count() < 2:
        return

    # M3: AccelPlane with ConnectionOptions creates distinct ProcessGroupNCCL.Options per PG (no self-cycle).
    m3_code = "\n".join(
        [
            "import sys, torch",
            "from datetime import timedelta",
            "import torch.distributed as dist",
            "from rlinf.scheduler import ConnectionOptions",
            "from rlinf.scheduler.hardware import AcceleratorType",
            "from rlinf.scheduler.transport.accel_plane import AccelPlane",
            "rank = int(sys.argv[1])",
            "port = int(sys.argv[2])",
            "torch.cuda.set_device(rank)",
            "store = dist.TCPStore('127.0.0.1', port, None, is_master=False, timeout=timedelta(seconds=20), wait_for_workers=False)",
            "ap = AccelPlane(rank=rank, world_size=2, num_channels=2, group_name=f'm3_{port}_', accel_type=AcceleratorType.NV_GPU, ccl_backend='nccl', store=store, timeout=timedelta(seconds=20), options=ConnectionOptions(accel_max_ctas=16, is_high_priority_stream=True))",
            "try:",
            "    ap.ensure_initialized()",
            "    base = ap._created_groups[0]",
            "    recv0 = ap._created_groups[1]",
            "    coll0 = ap._created_groups[2]",
            "    b_be = base._get_backend(torch.device(f'cuda:{rank}'))",
            "    r_be = recv0._get_backend(torch.device(f'cuda:{rank}'))",
            "    c_be = coll0._get_backend(torch.device(f'cuda:{rank}'))",
            "    b_opts, r_opts, c_opts = b_be.options, r_be.options, c_be.options",
            "    assert b_opts is not r_opts and r_opts is not c_opts and b_opts is not c_opts",
            "    assert b_opts.split_from is not b_be",
            "    assert b_opts.group_name.endswith('nccl_send_0')",
            "    assert r_opts.group_name.endswith('nccl_recv_0')",
            "    print(f'M3_OK_{rank}')",
            "finally:",
            "    ap.shutdown()",
        ]
    )
    m3_port, _master_store = _open_parent_tcp_store(timeout_s=30)
    p0 = subprocess.Popen(
        [sys.executable, "-c", m3_code, "0", str(m3_port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p1 = subprocess.Popen(
        [sys.executable, "-c", m3_code, "1", str(m3_port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out0, err0 = p0.communicate(timeout=45)
        out1, err1 = p1.communicate(timeout=45)
        assert p0.returncode == 0, f"M3 rank0: {out0}\n{err0}"
        assert p1.returncode == 0, f"M3 rank1: {out1}\n{err1}"
        assert "M3_OK_0" in out0 and "M3_OK_1" in out1
    finally:
        _cleanup_procs([p0, p1])
        del _master_store

    # M5: Standalone HTTPServer(device=None) honors torch.cuda.set_device(1) and leaves cuda:0 untouched.
    m5_srv = "\n".join(
        [
            "import asyncio, torch",
            "from rlinf.scheduler import HTTPServer",
            "async def main():",
            "    torch.cuda.set_device(1)",
            "    _ = torch.empty(1, device='cuda:1')",
            "    srv = HTTPServer(host='127.0.0.1', port=0, device=None)",
            "    async def _op(payload):",
            "        t = payload['t']",
            "        return {'dev': str(t.device), 'cuda0_mem': int(torch.cuda.memory_allocated(0)), 'sum': float(t.sum().item())}",
            "    srv.post('/op', _op)",
            "    async with srv:",
            "        print(f'URL={srv.url}', flush=True)",
            "        await asyncio.sleep(30)",
            "asyncio.run(main())",
        ]
    )
    m5_cli = "\n".join(
        [
            "import asyncio, sys, torch",
            "from rlinf.scheduler import HTTPClient",
            "async def main():",
            "    torch.cuda.set_device(1)",
            "    t = torch.full((200000,), 2.0, device='cuda:1')",
            "    cli = HTTPClient(sys.argv[1], transport='connection', device=None, timeout_s=15.0)",
            "    try:",
            "        rep = await cli.post('/op', {'t': t})",
            "        assert rep['dev'] == 'cuda:1', f'Wrong server recv dev: {rep}'",
            "        assert rep['cuda0_mem'] == 0, f'Unexpected cuda:0 alloc: {rep}'",
            "        assert rep['sum'] == 400000.0",
            "    finally:",
            "        await cli.close()",
            "    print('M5_OK')",
            "asyncio.run(main())",
        ]
    )
    srv_p = subprocess.Popen(
        [sys.executable, "-c", m5_srv],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert srv_p.stdout is not None
        url_line = srv_p.stdout.readline().strip()
        assert url_line.startswith("URL=http://"), (
            f"M5 server failed: {url_line}\n{srv_p.stderr.read() if srv_p.stderr else ''}"
        )
        cli_res = subprocess.run(
            [sys.executable, "-c", m5_cli, url_line.split("=", 1)[1]],
            capture_output=True,
            text=True,
            timeout=45,
        )
        assert cli_res.returncode == 0, (
            f"M5 client failed:\n{cli_res.stdout}\n{cli_res.stderr}"
        )
        assert "M5_OK" in cli_res.stdout
    finally:
        _cleanup_procs([srv_p])


def test_wave9_json_tag_validation_cpu_isolation_and_coll_work_add():
    """Wave-9 C2, M3, m7: JSON tag shape/size validation, CPU-only isolation on GPU host, AsyncCollWork.__add__."""
    import aiohttp

    from rlinf.scheduler.connection.async_work import AsyncCollWork

    # C2: Empty/mismatched/negative/object JSON tensor/ndarray tags must raise ValueError.
    with pytest.raises(ValueError, match="Payload size mismatch"):
        HTTPServer._from_json_compatible(
            {"__rlinf_tensor__": {"dtype": "f32", "shape": [1000], "data": ""}}
        )
    with pytest.raises(ValueError, match="Payload size mismatch"):
        HTTPServer._from_json_compatible(
            {"__rlinf_ndarray__": {"dtype": "float32", "shape": [1000], "data": ""}}
        )
    with pytest.raises(ValueError, match="non-negative ints"):
        HTTPServer._from_json_compatible(
            {"__rlinf_tensor__": {"dtype": "f32", "shape": [-5], "data": ""}}
        )
    with pytest.raises(ValueError, match="unsupported dtype"):
        HTTPServer._from_json_compatible(
            {"__rlinf_ndarray__": {"dtype": "O", "shape": [0], "data": ""}}
        )
    zero_t = HTTPServer._from_json_compatible(
        {"__rlinf_tensor__": {"dtype": "f32", "shape": [0, 3], "data": ""}}
    )
    assert isinstance(zero_t, torch.Tensor) and zero_t.shape == (0, 3)
    zero_np = HTTPServer._from_json_compatible(
        {"__rlinf_ndarray__": {"dtype": "float32", "shape": [0, 3], "data": ""}}
    )
    assert isinstance(zero_np, np.ndarray) and zero_np.shape == (0, 3)

    async def _check_http_400() -> None:
        srv = HTTPServer(host="127.0.0.1", port=0)

        async def _echo(payload: Any) -> Any:
            return payload

        srv.post("/echo", _echo)
        async with srv:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{srv.url}/echo",
                    json={
                        "__rlinf_tensor__": {
                            "dtype": "f32",
                            "shape": [1000000000],
                            "data": "",
                        }
                    },
                ) as resp:
                    assert resp.status == 400

    asyncio.run(_check_http_400())

    # m7: AsyncCollWork.__add__ preserves _transport and _sync_device.
    sentinel_tr = object()
    dev = torch.device("cpu")
    w1 = AsyncCollWork([], transport=sentinel_tr, sync_device=dev)
    w2 = AsyncCollWork([])
    combined_a = w1 + w2
    combined_b = w2 + w1
    assert combined_a._transport is sentinel_tr and combined_a._sync_device == dev
    assert combined_b._transport is sentinel_tr and combined_b._sync_device == dev

    # M3: CPU-pinned Connection and CPU-only worker never initialize CUDA on a GPU host.
    m3_probe = "\n".join(
        [
            "import torch",
            "from types import SimpleNamespace",
            "from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec",
            "from rlinf.scheduler.hardware import AcceleratorType",
            "spec = ConnectionSpec(name='cpu_iso', peers=(PeerSpec(rank=0, name='a', ip='127.0.0.1', accelerator_type=AcceleratorType.NO_ACCEL),), master_addr='127.0.0.1', master_port=0)",
            "c_cpu = Connection(spec, rank=0, local_device=torch.device('cpu'), start_work_queues=True)",
            "try:",
            "    assert c_cpu._has_local_accelerator() is False",
            "    assert c_cpu._torch_platform() is None",
            "    assert c_cpu._resolve_recv_accel_device() == torch.device('cpu')",
            "    assert c_cpu._send_work_queues[0]._has_accelerator is False",
            "    if torch.cuda.is_available():",
            "        assert torch.cuda.is_initialized() is False",
            "finally:",
            "    c_cpu.close()",
            "cpu_worker = SimpleNamespace(has_accelerator=False, torch_platform=torch.cuda, torch_device_type='cpu', _worker_address=None)",
            "c_wk = Connection(spec, rank=0, worker=cpu_worker, start_work_queues=False)",
            "try:",
            "    assert c_wk._has_local_accelerator() is False",
            "    assert c_wk._torch_platform() is None",
            "    assert c_wk._resolve_recv_accel_device() == torch.device('cpu')",
            "    if torch.cuda.is_available():",
            "        assert torch.cuda.is_initialized() is False",
            "finally:",
            "    c_wk.close()",
            "print('CPU_ISO_OK')",
        ]
    )
    res = subprocess.run(
        [sys.executable, "-c", m3_probe],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"M3 CPU isolation failed:\n{res.stdout}\n{res.stderr}"
    assert "CPU_ISO_OK" in res.stdout


def test_wave10_host_id_shm_mount_and_auto_transport_fast_fallback(monkeypatch):
    """Wave-10 M3 & M6: host_id includes /dev/shm identity; unreachable store_port falls back to ws-stream fast."""
    import time

    from rlinf.scheduler.transport.cpu_plane import SocketStreamIO

    # M3: get_host_id() includes /dev/shm st_dev:st_ino when /dev/shm exists.
    host_id = SocketStreamIO.get_host_id()
    if os.path.exists("/dev/shm"):
        st = os.stat("/dev/shm")
        assert f"shm={st.st_dev}:{st.st_ino}" in host_id

    # M6: Unreachable TCPStore port (e.g. Docker -p port-forwarding) must fail fast
    # and fall back to ws-stream without a 15-20s C++ TCPStore retry stall.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        closed_port = int(s.getsockname()[1])

    async def _check_fast_fallback() -> None:
        from aiohttp import web

        srv = HTTPServer(host="127.0.0.1", port=0)

        async def _echo(payload: Any) -> Any:
            return payload

        srv.post("/echo", _echo)

        # Simulate a port-forwarded server whose handshake advertises an unexposed store_port.
        orig_handshake = None
        for res in srv._app.router.resources():
            if res.canonical == HTTPServer.HANDSHAKE_PATH:
                for route in res:
                    if route.method == "POST":
                        orig_handshake = route._handler

                        async def _fake_unreachable_store(
                            request: web.Request, _orig=orig_handshake
                        ) -> web.StreamResponse:
                            resp = await _orig(request)
                            import json

                            data = json.loads(resp.text)
                            data["store_port"] = closed_port
                            return web.json_response(data)

                        route._handler = _fake_unreachable_store
                        break
        assert orig_handshake is not None

        async with srv:
            cli = HTTPClient(srv.url, transport="auto", timeout_s=15.0)
            try:
                t0 = time.monotonic()
                out = await cli.post("/echo", {"ok": 123})
                elapsed = time.monotonic() - t0
                assert out == {"ok": 123}
                assert cli.transport == "ws-stream"
                assert elapsed < 2.0, (
                    f"Auto-fallback to ws-stream stalled for {elapsed:.2f}s"
                )
            finally:
                await cli.close()

    asyncio.run(_check_fast_fallback())


@pytest.mark.cpu_only
def test_wave12_shm_spawn_resource_tracker_and_nested_structured_numpy_dtype(tmp_path):
    """SHMBufferPool.attach across spawned children emits zero resource_tracker KeyErrors; nested structured NumPy dtypes round-trip."""
    # M4: Parent creates SHMBufferPool, spawned child attaches & reads & closes,
    # parent closes & unlinks with zero resource_tracker errors on stderr.
    m4_script = tmp_path / "w12_shm_spawn.py"
    m4_script.write_text(
        "\n".join(
            [
                "import multiprocessing as mp, torch",
                "from rlinf.scheduler import SHMBufferPool",
                "def _child(pool_name, ref_dict):",
                "    from rlinf.scheduler.transport.shm import SHMTensorRef",
                "    with SHMBufferPool.attach(pool_name) as attached:",
                "        ref = SHMTensorRef.from_dict(ref_dict)",
                "        t = attached.get_tensor(ref, copy=True)",
                "        assert t.shape == (8,) and float(t.sum().item()) == 36.0",
                "if __name__ == '__main__':",
                "    ctx = mp.get_context('spawn')",
                "    with SHMBufferPool.create(size_bytes=4096) as pool:",
                "        ref = pool.put_tensor(torch.arange(1, 9, dtype=torch.float32))",
                "        p = ctx.Process(target=_child, args=(pool.name, ref.to_dict()))",
                "        p.start()",
                "        p.join(timeout=20)",
                "        assert p.exitcode == 0, f'child exitcode={p.exitcode}'",
                "    print('W12_SHM_OK')",
            ]
        )
    )
    res = subprocess.run(
        [sys.executable, str(m4_script)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"M4 probe failed:\n{res.stdout}\n{res.stderr}"
    assert "W12_SHM_OK" in res.stdout
    assert "KeyError" not in res.stderr, (
        f"Unexpected resource_tracker error:\n{res.stderr}"
    )
    assert "resource_tracker" not in res.stderr, (
        f"Unexpected resource_tracker warning:\n{res.stderr}"
    )

    nested_dt = np.dtype(
        [
            ("sub", [("x", "<f4"), ("y", ">i2"), ("mat", "<f4", (2, 3))]),
            ("z", "u1"),
        ]
    )
    arr = np.zeros((2,), dtype=nested_dt)
    arr["sub"]["x"] = [1.5, -2.5]
    arr["sub"]["y"] = [10, -20]
    arr["sub"]["mat"][0] = np.arange(6, dtype=np.float32).reshape(2, 3)
    arr["sub"]["mat"][1] = np.arange(6, 12, dtype=np.float32).reshape(2, 3)
    arr["z"] = [7, 42]

    codec = BinaryFrameCodec()
    decoded_frame = codec.decode(codec.encode({"arr": arr}))
    assert decoded_frame["arr"].dtype == nested_dt
    assert np.array_equal(decoded_frame["arr"], arr)

    meta, cpu_tensors, accel_tensors = codec.split_payload({"arr": arr})
    reassembled = codec.reassemble_payload(meta, cpu_tensors, accel_tensors)
    assert reassembled["arr"].dtype == nested_dt
    assert np.array_equal(reassembled["arr"], arr)

    json_rt = HTTPServer._from_json_compatible(
        HTTPServer._to_json_compatible({"arr": arr}, tag_tensors=True)
    )
    assert json_rt["arr"].dtype == nested_dt
    assert np.array_equal(json_rt["arr"], arr)

    with pytest.raises(ValueError, match="unsupported dtype"):
        HTTPServer._from_json_compatible(
            {
                "__rlinf_ndarray__": {
                    "dtype": [["sub", [["obj", "|O"]]]],
                    "shape": [0],
                    "data": "",
                }
            }
        )


@pytest.mark.cpu_only
def test_http_zero_torch_and_zero_ray_standalone_and_mixed_peers(tmp_path):
    """HTTPServer/HTTPClient/BinaryFrameCodec run without torch/ray/numpy and interoperate with PyTorch peers."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")

    blocker_preamble = [
        "import sys",
        "class _BlockDeps:",
        "    def __init__(self, blocked):",
        "        self._blocked = blocked",
        "    def find_spec(self, fullname, path, target=None):",
        "        top = fullname.split('.', 1)[0]",
        "        if top in self._blocked:",
        "            raise ImportError(f'{fullname} intentionally blocked')",
        "        return None",
    ]

    # Part A1: Full HTTPServer + HTTPClient + SyncHTTPClient + WebSocket + NumPy + dataclass with NO torch & NO ray.
    no_torch_script = tmp_path / "no_torch_http.py"
    no_torch_script.write_text(
        "\n".join(
            [
                *blocker_preamble,
                "sys.meta_path.insert(0, _BlockDeps({'torch', 'ray'}))",
                "import asyncio, dataclasses, numpy as np",
                "from rlinf.scheduler import (",
                "    BinaryFrameCodec, HTTPClient, HTTPServer, RPCError,",
                "    StagingRingBuffer, SyncHTTPClient, TransportError, WebSocketStream,",
                ")",
                "assert 'torch' not in sys.modules and 'ray' not in sys.modules",
                "@dataclasses.dataclass",
                "class StepOut:",
                "    step: int",
                "    obs: np.ndarray",
                "async def main():",
                "    ring = StagingRingBuffer(1024)",
                "    with ring.try_acquire(16) as lease:",
                "        assert lease is not None and lease.tensor is None and len(lease.view) == 16",
                "    try:",
                "        HTTPServer(device='cuda:0')",
                "        raise AssertionError('Expected ImportError for device without torch')",
                "    except ImportError:",
                "        pass",
                "    try:",
                "        HTTPClient('http://127.0.0.1:1', transport='connection')",
                "        raise AssertionError('Expected ImportError for connection without torch')",
                "    except ImportError:",
                "        pass",
                "    server = HTTPServer()",
                "    @server.get('/health')",
                "    def health():",
                "        return {'ok': True}",
                "    @server.get('/items')",
                "    def items(params):",
                "        return {'q': params.get('q', '')}",
                "    @server.post('/step')",
                "    def step(data, params):",
                "        if data.get('fail'):",
                "            raise RPCError(422, 'invalid step')",
                "        scale = int(params.get('scale', '1'))",
                "        return StepOut(step=data['step'] + 1, obs=data['arr'] * scale)",
                "    @server.post('/default_arg')",
                "    def default_arg(data, scale=3):",
                "        return {'v': data['v'] * scale}",
                "    @server.delete('/session')",
                "    async def drop_session(params):",
                "        return {'dropped': params.get('id')}",
                "    @server.websocket('/stream')",
                "    async def ws_echo(ws: WebSocketStream):",
                "        msg = await ws.recv()",
                "        await ws.send({'arr': msg['arr'] + 10})",
                "    async with server:",
                "        assert 'connection' not in server.transport_capabilities()['protocols']",
                "        async with HTTPClient(server.url) as client:",
                "            assert await client.get('/health') == {'ok': True}",
                "            assert client.transport == 'ws-stream'",
                "            assert await client.get('/items', params={'q': 'hi'}) == {'q': 'hi'}",
                "            assert await client.delete('/session', params={'id': 's1'}) == {'dropped': 's1'}",
                "            assert await client.post('/default_arg', {'v': 4}) == {'v': 12}",
                "            arr = np.arange(12, dtype=np.float32).reshape(3, 4)",
                "            out = await client.post('/step', {'step': 5, 'arr': arr}, params={'scale': '2'})",
                "            assert isinstance(out, StepOut) and out.step == 6",
                "            assert np.array_equal(out.obs, arr * 2)",
                "            try:",
                "                await client.post('/step', {'fail': True})",
                "                raise AssertionError('Expected RPCError')",
                "            except RPCError as exc:",
                "                assert exc.status == 422 and 'invalid step' in exc.message",
                "            async with client.websocket('/stream') as ws:",
                "                await ws.send({'arr': arr})",
                "                ws_rep = await ws.recv()",
                "                assert np.array_equal(ws_rep['arr'], arr + 10)",
                "        for mode in ('http-frame', 'http-json'):",
                "            async with HTTPClient(server.url, transport=mode) as cli_m:",
                "                assert await cli_m.get('/items', params={'q': mode}) == {'q': mode}",
                "                rep = await cli_m.post('/default_arg', {'v': 5})",
                "                assert rep == {'v': 15} and cli_m.transport == mode",
                "        def _sync_calls():",
                "            with SyncHTTPClient(server.url) as scli:",
                "                assert scli.get('/health') == {'ok': True}",
                "                assert scli.transport == 'ws-stream'",
                "                assert scli.post('/default_arg', {'v': 7}) == {'v': 21}",
                "                assert scli.delete('/session', params={'id': 's2'}) == {'dropped': 's2'}",
                "        await asyncio.to_thread(_sync_calls)",
                "    assert 'torch' not in sys.modules and 'ray' not in sys.modules",
                "    print('ZERO_TORCH_RAY_OK')",
                "asyncio.run(main())",
            ]
        ),
        encoding="utf-8",
    )
    res_a1 = subprocess.run(
        [sys.executable, str(no_torch_script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_a1.returncode == 0, f"stdout={res_a1.stdout}\nstderr={res_a1.stderr}"
    assert "ZERO_TORCH_RAY_OK" in res_a1.stdout

    # Part A2: Pure Python with NO torch, NO ray, AND NO numpy.
    pure_py_script = tmp_path / "pure_python_http.py"
    pure_py_script.write_text(
        "\n".join(
            [
                *blocker_preamble,
                "sys.meta_path.insert(0, _BlockDeps({'torch', 'ray', 'numpy'}))",
                "import asyncio",
                "from rlinf.scheduler import HTTPClient, HTTPServer",
                "async def main():",
                "    srv = HTTPServer()",
                "    srv.post('/echo', lambda d: {'got': d, 'raw': b'abc'})",
                "    async with srv:",
                "        async with HTTPClient(srv.url) as cli:",
                "            rep = await cli.post('/echo', {'n': 123, 't': (1, 'a')})",
                "            assert cli.transport == 'ws-stream'",
                "            assert rep == {'got': {'n': 123, 't': (1, 'a')}, 'raw': b'abc'}",
                "    for dep in ('torch', 'ray', 'numpy'):",
                "        assert dep not in sys.modules, f'Unexpectedly imported {dep}'",
                "    print('PURE_PYTHON_OK')",
                "asyncio.run(main())",
            ]
        ),
        encoding="utf-8",
    )
    res_a2 = subprocess.run(
        [sys.executable, str(pure_py_script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_a2.returncode == 0, f"stdout={res_a2.stdout}\nstderr={res_a2.stderr}"
    assert "PURE_PYTHON_OK" in res_a2.stdout

    # Part B1: Torch-less HTTPServer subprocess <-> PyTorch HTTPClient(transport="auto").
    no_torch_srv = tmp_path / "no_torch_srv.py"
    no_torch_srv.write_text(
        "\n".join(
            [
                *blocker_preamble,
                "sys.meta_path.insert(0, _BlockDeps({'torch', 'ray'}))",
                "import asyncio, json, signal, numpy as np",
                "from rlinf.scheduler import HTTPServer",
                "async def main():",
                "    srv = HTTPServer()",
                "    @srv.post('/scale')",
                "    def scale(data):",
                "        return {'arr': data['arr'] * 3.0, 'tag': data['tag']}",
                "    stop = asyncio.Event()",
                "    loop = asyncio.get_running_loop()",
                "    for s in (signal.SIGTERM, signal.SIGINT):",
                "        loop.add_signal_handler(s, stop.set)",
                "    async with srv:",
                "        print(json.dumps({'url': srv.url}), flush=True)",
                "        await stop.wait()",
                "asyncio.run(main())",
            ]
        ),
        encoding="utf-8",
    )
    srv_proc = subprocess.Popen(
        [sys.executable, str(no_torch_srv)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert srv_proc.stdout is not None
        ready = srv_proc.stdout.readline()
        assert ready, (
            f"Torch-less server failed: {srv_proc.stderr.read() if srv_proc.stderr else ''}"
        )
        no_torch_url = json.loads(ready)["url"]

        async def _call_no_torch_server() -> None:
            async with HTTPClient(no_torch_url, transport="auto") as cli:
                arr = np.arange(8, dtype=np.float32)
                rep = await cli.post("/scale", {"arr": arr, "tag": "mixed-1"})
                assert cli.transport == "ws-stream"
                assert rep["tag"] == "mixed-1"
                assert np.array_equal(rep["arr"], arr * 3.0)

                # Sending a torch.Tensor to a torch-less server returns RPCError(400)
                # cleanly without tearing down the WebSocket stream.
                with pytest.raises(RPCError) as exc_info:
                    await cli.post("/scale", {"arr": torch.ones(4), "tag": "bad"})
                assert exc_info.value.status == 400
                assert "PyTorch" in exc_info.value.message

                rep2 = await cli.post("/scale", {"arr": arr, "tag": "recovered"})
                assert rep2["tag"] == "recovered"
                assert np.array_equal(rep2["arr"], arr * 3.0)

        asyncio.run(_call_no_torch_server())
    finally:
        srv_proc.terminate()
        _cleanup_procs([srv_proc])

    # Part B2: PyTorch HTTPServer in parent <-> Torch-less HTTPClient(transport="auto") subprocess.
    no_torch_cli = tmp_path / "no_torch_cli.py"
    no_torch_cli.write_text(
        "\n".join(
            [
                *blocker_preamble,
                "sys.meta_path.insert(0, _BlockDeps({'torch', 'ray'}))",
                "import asyncio, sys, numpy as np",
                "from rlinf.scheduler import HTTPClient",
                "async def main():",
                "    async with HTTPClient(sys.argv[1], transport='auto') as cli:",
                "        arr = np.arange(6, dtype=np.int32)",
                "        rep = await cli.post('/echo_np', {'arr': arr})",
                "        assert cli.transport == 'ws-stream'",
                "        assert np.array_equal(rep['arr'], arr + 5)",
                "    assert 'torch' not in sys.modules and 'ray' not in sys.modules",
                "    print('MIXED_CLIENT_OK')",
                "asyncio.run(main())",
            ]
        ),
        encoding="utf-8",
    )

    async def _serve_for_no_torch_client() -> None:
        srv = HTTPServer()
        srv.post("/echo_np", lambda d: {"arr": d["arr"] + 5})
        async with srv:
            cli_res = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, str(no_torch_cli), srv.url],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert cli_res.returncode == 0, (
                f"stdout={cli_res.stdout}\nstderr={cli_res.stderr}"
            )
            assert "MIXED_CLIENT_OK" in cli_res.stdout

    asyncio.run(_serve_for_no_torch_client())


@pytest.mark.parametrize("mode", ["connection", "ws-stream", "http-frame", "http-json"])
def test_http_path_templates_and_response_status_across_all_transports(mode):
    """Path templates, query strings, and unified RPCError mapping work across every transport."""
    import threading

    from aiohttp import web

    async def _run():
        srv = HTTPServer()

        @srv.post("/sessions/{sid}/items/{item_id}")
        async def handle_item(data, params):
            if params["sid"] == "gone":
                return web.json_response({"error": "group gone"}, status=410)
            return {
                "sid": params["sid"],
                "item_id": params["item_id"],
                "q": params.get("q"),
                "val": data["val"],
            }

        @srv.get("/groups/{gid}/status")
        def handle_status(params):
            return {
                "gid": params["gid"],
                "flag": params.get("flag"),
                "extra": params.get("extra"),
            }

        @srv.get("/boom")
        def handle_boom():
            raise RuntimeError("handler exploded")

        @srv.get("/bad_reply")
        def handle_bad_reply():
            return {"lock": threading.Lock()}

        async with srv:
            async with HTTPClient(srv.url, transport=mode) as cli:
                res = await cli.post(
                    "/sessions/s-9/items/42",
                    {"val": 123},
                    params={"q": "fast"},
                )
                assert cli.transport == mode
                assert res == {
                    "sid": "s-9",
                    "item_id": "42",
                    "q": "fast",
                    "val": 123,
                }

                # Inline query strings in path work identically across all 4 modes.
                status = await cli.get("/groups/7/status?flag=1&extra=ok")
                assert status == {"gid": "7", "flag": "1", "extra": "ok"}
                merged = await cli.get(
                    "/groups/7/status?flag=1&extra=old", params={"extra": "new"}
                )
                assert merged == {"gid": "7", "flag": "1", "extra": "new"}

                # 410 web.Response, 404 unknown route, 500 unhandled exception, and
                # unencodable replies all raise RPCError without dropping the session.
                with pytest.raises(RPCError) as exc_410:
                    await cli.post("/sessions/gone/items/1", {"val": 0})
                assert exc_410.value.status == 410
                assert "group gone" in str(exc_410.value)

                with pytest.raises(RPCError) as exc_404:
                    await cli.get("/does_not_exist")
                assert exc_404.value.status == 404

                with pytest.raises(RPCError) as exc_500:
                    await cli.get("/boom")
                assert exc_500.value.status == 500
                assert "handler exploded" in str(exc_500.value)

                with pytest.raises(RPCError) as exc_enc:
                    await cli.get("/bad_reply")
                assert exc_enc.value.status == 500
                assert "Failed to encode reply" in str(exc_enc.value)

                # Session remains healthy after errors and reply encoding failures.
                assert await cli.get("/groups/8/status?flag=ok") == {
                    "gid": "8",
                    "flag": "ok",
                    "extra": None,
                }

    asyncio.run(_run())


@pytest.mark.parametrize("mode", ["connection", "ws-stream"])
def test_http_concurrent_multiplexing_out_of_order(mode):
    """Concurrent RPCs on one HTTPClient complete out-of-order without head-of-line blocking."""

    async def _run():
        srv = HTTPServer()
        slow_entered = asyncio.Event()
        slow_release = asyncio.Event()

        @srv.post("/slow")
        async def handle_slow(data):
            slow_entered.set()
            await slow_release.wait()
            return {"tag": data["tag"], "order": "slow"}

        @srv.post("/fast")
        async def handle_fast(data):
            slow_release.set()
            return {"tag": data["tag"], "tensor": data["tensor"] + 1}

        async with srv:
            async with HTTPClient(srv.url, transport=mode) as cli:
                slow_task = asyncio.create_task(cli.post("/slow", {"tag": "first"}))
                await asyncio.wait_for(slow_entered.wait(), timeout=5.0)
                fast_reply = await asyncio.wait_for(
                    cli.post(
                        "/fast",
                        {"tag": "second", "tensor": torch.arange(4, dtype=torch.int64)},
                    ),
                    timeout=5.0,
                )
                slow_reply = await asyncio.wait_for(slow_task, timeout=5.0)
                assert fast_reply["tag"] == "second"
                assert torch.equal(
                    fast_reply["tensor"], torch.arange(1, 5, dtype=torch.int64)
                )
                assert slow_reply == {"tag": "first", "order": "slow"}

    asyncio.run(_run())


def test_binary_frame_codec_fast_path_bigint_and_marker_roundtrip():
    """Fast-path scalar skips preserve >64-bit ints, tuples, and reserved marker escaping."""
    codec = BinaryFrameCodec()
    big = 1 << 100
    payload = {
        "ids": list(range(32)),
        "pairs": [[-0.5, i] for i in range(16)],
        "big_val": big,
        "big_list": [1, big, -big],
        "tup": (1, 2, 3),
    }
    assert codec.decode(codec.encode(payload)) == payload

    split_payload = {**payload, big: "big_key", "__rlf__": "user_key"}
    assert codec.decode(codec.encode(split_payload)) == split_payload
    skel, cpu_t, accel_t = codec.split_payload(split_payload)
    assert codec.reassemble_payload(skel, cpu_t, accel_t) == split_payload
    with pytest.raises(TypeError, match="non-scalar"):
        BinaryFrameCodec(strict_types=True).encode({big: "rejected_in_strict"})


def test_http_inline_fast_path_and_mixed_tensor_roundtrip():
    """Default auto HTTPClient handles interleaved inline scalar and tensor RPCs cleanly."""

    async def _run():
        srv = HTTPServer()

        @srv.post("/scalar")
        async def handle_scalar(data):
            return {"i": data["i"], "echo": data["msg"]}

        @srv.post("/tensor")
        async def handle_tensor(data):
            return {
                "i": data["i"],
                "sum": int(data["t"].sum().item()),
                "t": data["t"] + 1,
            }

        async with srv:
            async with HTTPClient(srv.url) as cli:
                # Warm up the auto-upgraded Connection so inline fast path is active.
                assert await cli.post("/scalar", {"i": -1, "msg": "warmup"}) == {
                    "i": -1,
                    "echo": "warmup",
                }
                tasks = []
                for i in range(64):
                    if i % 8 == 0:
                        t = torch.arange(i, i + 16, dtype=torch.int64)
                        tasks.append(cli.post("/tensor", {"i": i, "t": t}))
                    else:
                        tasks.append(cli.post("/scalar", {"i": i, "msg": f"m-{i}"}))
                replies = await asyncio.gather(*tasks)
                for i, rep in enumerate(replies):
                    assert rep["i"] == i
                    if i % 8 == 0:
                        expected = torch.arange(i, i + 16, dtype=torch.int64)
                        assert rep["sum"] == int(expected.sum().item())
                        assert torch.equal(rep["t"], expected + 1)
                    else:
                        assert rep["echo"] == f"m-{i}"

    asyncio.run(_run())


def test_connect_store_invokes_on_wait_slice_abort():
    """ClusterRendezvous.connect_store checks on_wait_slice on each 500 ms wait slice."""
    import time
    from datetime import timedelta

    import torch.distributed as dist

    from rlinf.scheduler.connection import ClusterRendezvous, ConnectionSpec, PeerSpec
    from rlinf.scheduler.transport import TransportError

    store = dist.TCPStore(
        host_name="127.0.0.1",
        port=0,
        world_size=2,
        is_master=True,
        timeout=timedelta(seconds=10),
        wait_for_workers=False,
    )
    spec = ConnectionSpec(
        name="cg-test-abort-slice",
        peers=(
            PeerSpec(rank=0, name="w0", ip="127.0.0.1"),
            PeerSpec(rank=1, name="w1", ip="127.0.0.1"),
        ),
        master_addr="127.0.0.1",
        master_port=store.port,
    )
    calls = 0

    def _abort_on_first_slice() -> None:
        nonlocal calls
        calls += 1
        raise TransportError("aborted on slice")

    t0 = time.monotonic()
    with pytest.raises(TransportError, match="aborted on slice"):
        ClusterRendezvous.connect_store(
            spec=spec,
            store=store,
            master_port=store.port,
            connect_timeout=timedelta(seconds=30),
            on_wait_slice=_abort_on_first_slice,
        )
    elapsed = time.monotonic() - t0
    assert calls == 1
    assert elapsed < 5.0


def test_connect_store_rechecks_ready_after_slow_wait_slice():
    """A slow on_wait_slice must not fail connect_store if __rlinf_init_ready__ is set."""
    import time
    from datetime import timedelta

    import torch.distributed as dist

    from rlinf.scheduler.connection import ClusterRendezvous, ConnectionSpec, PeerSpec

    store = dist.TCPStore(
        host_name="127.0.0.1",
        port=0,
        world_size=2,
        is_master=True,
        timeout=timedelta(seconds=10),
        wait_for_workers=False,
    )
    assert store.port > 0
    spec = ConnectionSpec(
        name="cg-test-slow-slice",
        peers=(
            PeerSpec(rank=0, name="w0", ip="127.0.0.1"),
            PeerSpec(rank=1, name="w1", ip="127.0.0.1"),
        ),
        master_addr="127.0.0.1",
        master_port=store.port,
    )

    def _slow_slice_then_peer_ready() -> None:
        time.sleep(0.25)
        store.set("__rlinf_init_ready__", "1")

    got = ClusterRendezvous.connect_store(
        spec=spec,
        store=store,
        master_port=store.port,
        connect_timeout=timedelta(seconds=0.2),
        on_wait_slice=_slow_slice_then_peer_ready,
    )
    assert got is store


def test_binary_frame_codec_msgspec_struct_roundtrip():
    """Unregistered msgspec.Struct types (e.g., SGLang >= 0.5.19) round-trip cleanly."""
    msgspec = pytest.importorskip("msgspec")

    class _BaseMsg(msgspec.Struct, kw_only=True):
        pass

    class _SyncMsg(_BaseMsg, kw_only=True):
        pause_mode: str | None = None
        items: list[str] = msgspec.field(default_factory=list)

    codec = BinaryFrameCodec()
    msg = _SyncMsg(pause_mode="retract", items=["a", "b"])
    assert codec.decode(codec.encode(msg)) == msg
    skel, cpu_t, accel_t = codec.split_payload(msg)
    assert codec.reassemble_payload(skel, cpu_t, accel_t) == msg


def test_same_device_cpu_shm_fallback_for_non_ipc_accelerators(monkeypatch):
    """Non-IPC accelerators stage same-device transfers over CPU SHM; pack_ipc_tensor uses dynamic reduce_tensor."""
    import torch.multiprocessing.reductions as mp_reductions

    from rlinf.scheduler.hardware import AcceleratorType, AcceleratorUtil
    from rlinf.scheduler.transport import AccelPlane

    assert AcceleratorUtil.supports_tensor_ipc(AcceleratorType.NV_GPU) is True
    assert AcceleratorUtil.supports_tensor_ipc(AcceleratorType.AMD_GPU) is True
    assert AcceleratorUtil.supports_tensor_ipc(AcceleratorType.MUSA_GPU) is True
    assert isinstance(AcceleratorUtil.supports_tensor_ipc(AcceleratorType.NPU), bool)
    assert AcceleratorUtil.supports_tensor_ipc(AcceleratorType.INTEL_GPU) is False
    assert AcceleratorUtil.supports_tensor_ipc(AcceleratorType.NO_ACCEL) is False

    assert (
        AcceleratorUtil.supports_cached_pinned_host_memory(AcceleratorType.NV_GPU)
        is True
    )
    assert (
        AcceleratorUtil.supports_cached_pinned_host_memory(AcceleratorType.AMD_GPU)
        is True
    )
    assert (
        AcceleratorUtil.supports_cached_pinned_host_memory(AcceleratorType.NPU) is True
    )
    assert (
        AcceleratorUtil.supports_cached_pinned_host_memory(AcceleratorType.NO_ACCEL)
        is True
    )
    assert (
        AcceleratorUtil.supports_cached_pinned_host_memory(AcceleratorType.MUSA_GPU)
        is False
    )

    if not torch.cuda.is_available():
        return

    # Verify pack_ipc_tensor resolves torch.multiprocessing.reductions.reduce_tensor
    # dynamically so lazily-imported backends (e.g. torch_npu) that monkey-patch it work.
    sentinel_called: list[bool] = []

    def _fake_rebuild(*_args):
        return None

    def _patched_reduce(_tensor):
        sentinel_called.append(True)
        return (_fake_rebuild, ("fake-handle",))

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(mp_reductions, "reduce_tensor", _patched_reduce)
        packed = AccelPlane.pack_ipc_tensor(torch.ones(4, device="cuda:0"))
        assert sentinel_called == [True]
        assert packed == (_fake_rebuild, ("fake-handle",))

    worker_code = "\n".join(
        [
            "import os, sys, torch",
            "from datetime import timedelta",
            "import torch.distributed as dist",
            "from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec, WorkerAddress",
            "from rlinf.scheduler.hardware import AcceleratorType",
            "from rlinf.scheduler.transport.cpu_plane import SocketStreamIO",
            "rank = int(sys.argv[1])",
            "port = int(sys.argv[2])",
            "torch.cuda.set_device(0)",
            "host_id = SocketStreamIO.get_host_id()",
            "other_pid = os.getpid() + 1",
            "addr0 = WorkerAddress('NonIpcSameDev', 0)",
            "addr1 = WorkerAddress('NonIpcSameDev', 1)",
            "peers = (",
            "    PeerSpec(rank=0, name=addr0.get_name(), ip='127.0.0.1', host_id=host_id, pid=other_pid if rank == 1 else os.getpid(), accelerator_type=AcceleratorType.INTEL_GPU, device_uuid='shared-dev', address=addr0),",
            "    PeerSpec(rank=1, name=addr1.get_name(), ip='127.0.0.1', host_id=host_id, pid=other_pid if rank == 0 else os.getpid(), accelerator_type=AcceleratorType.INTEL_GPU, device_uuid='shared-dev', address=addr1),",
            ")",
            "spec = ConnectionSpec(name=f'non_ipc_same_{port}', peers=peers, master_addr='127.0.0.1', master_port=port)",
            "store = dist.TCPStore('127.0.0.1', port, None, is_master=False, timeout=timedelta(seconds=20), wait_for_workers=False)",
            "conn = Connection(spec, rank=rank, store=store, start_work_queues=True, local_device=torch.device('cuda:0'))",
            "try:",
            "    assert conn._check_same_device_with_peer() == 1",
            "    assert conn._get_ready_transport().supports_native_tensor_ipc is False",
            "    base = torch.arange(16384, dtype=torch.float32, device='cuda:0')",
            "    empty = torch.empty((0, 4), dtype=torch.float32, device='cuda:0')",
            "    if rank == 0:",
            "        conn.send({'w': base, 'empty': empty})",
            "        conn.send_tensor(base * 2.0)",
            "        conn.broadcast({'b': base * 3.0, 'empty': empty}, src_addr=addr0)",
            "    else:",
            "        rx = conn.recv()",
            "        assert rx['w'].device == torch.device('cuda:0') and torch.equal(rx['w'], base)",
            "        assert rx['empty'].device == torch.device('cuda:0') and rx['empty'].shape == (0, 4)",
            "        dst = torch.empty_like(base)",
            "        conn.recv_tensor(dst)",
            "        assert torch.equal(dst, base * 2.0)",
            "        bc = conn.broadcast(None, src_addr=addr0)",
            "        assert bc['b'].device == torch.device('cuda:0') and torch.equal(bc['b'], base * 3.0)",
            "        assert bc['empty'].device == torch.device('cuda:0') and bc['empty'].shape == (0, 4)",
            "    print(f'NON_IPC_SHM_OK_{rank}')",
            "finally:",
            "    conn.close()",
        ]
    )
    port, _master_store = _open_parent_tcp_store(timeout_s=30)
    p0 = subprocess.Popen(
        [sys.executable, "-c", worker_code, "0", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p1 = subprocess.Popen(
        [sys.executable, "-c", worker_code, "1", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out0, err0 = p0.communicate(timeout=45)
        out1, err1 = p1.communicate(timeout=45)
        assert p0.returncode == 0 and p1.returncode == 0, (
            f"rc=({p0.returncode}, {p1.returncode})\n"
            f"--- rank0 ---\n{out0}\n{err0}\n"
            f"--- rank1 ---\n{out1}\n{err1}"
        )
        assert "NON_IPC_SHM_OK_0" in out0
        assert "NON_IPC_SHM_OK_1" in out1
    finally:
        _cleanup_procs([p0, p1])
        del _master_store


def test_uncached_pinned_host_memory_uses_pageable_d2h_staging(monkeypatch):
    """Accelerators with uncached/WC pinned host memory keep D2H staging pageable and RX pinned."""
    import threading
    from datetime import timedelta

    from rlinf.scheduler.connection import ConnectionSpec, PeerSpec
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.scheduler.transport import AccelPlane, Transport
    from rlinf.scheduler.transport.cpu_plane import SocketStreamIO

    # 1. StagingRingBuffer(pinned=True) stays pageable when host pinned memory is uncached.
    with monkeypatch.context() as mp:
        mp.setattr(
            StagingRingBuffer, "_accelerator_available", staticmethod(lambda: True)
        )
        mp.setattr(
            AccelPlane,
            "detect_host_ccl",
            classmethod(lambda cls: (AcceleratorType.MUSA_GPU, "mccl")),
        )
        ring = StagingRingBuffer(4096, pinned=True)
        assert ring.is_pinned is False
        assert ring._tensor_storage is not None
        assert not ring._tensor_storage.is_pinned()

    # 2. Transport._supports_cached_pinned_host_memory() respects per-rank peer types
    #    and falls back to host detection only when local peer is NO_ACCEL.
    host_id = SocketStreamIO.get_host_id()
    het_spec = ConnectionSpec(
        name="uncached_pinned_het",
        peers=(
            PeerSpec(
                rank=0,
                name="musa_peer",
                ip="127.0.0.1",
                host_id=host_id,
                pid=os.getpid(),
                accelerator_type=AcceleratorType.MUSA_GPU,
            ),
            PeerSpec(
                rank=1,
                name="nv_peer",
                ip="127.0.0.1",
                host_id=host_id,
                pid=os.getpid(),
                accelerator_type=AcceleratorType.NV_GPU,
            ),
        ),
        master_addr="127.0.0.1",
        master_port=29501,
    )
    assert (
        Transport(
            rank=0, num_channels=1, spec=het_spec
        )._supports_cached_pinned_host_memory()
        is False
    )
    assert (
        Transport(
            rank=1, num_channels=1, spec=het_spec
        )._supports_cached_pinned_host_memory()
        is True
    )

    cpu_spec = ConnectionSpec(
        name="uncached_pinned_cpu_fallback",
        peers=(
            PeerSpec(
                rank=0,
                name="cpu0",
                ip="127.0.0.1",
                host_id=host_id,
                pid=os.getpid(),
                accelerator_type=AcceleratorType.NO_ACCEL,
            ),
            PeerSpec(
                rank=1,
                name="cpu1",
                ip="127.0.0.1",
                host_id=host_id,
                pid=os.getpid(),
                accelerator_type=AcceleratorType.NO_ACCEL,
            ),
        ),
        master_addr="127.0.0.1",
        master_port=29502,
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            AccelPlane,
            "detect_host_ccl",
            classmethod(lambda cls: (AcceleratorType.MUSA_GPU, "mccl")),
        )
        assert (
            Transport(
                rank=0, num_channels=1, spec=cpu_spec
            )._supports_cached_pinned_host_memory()
            is False
        )

    # 3. _alloc_bounce_buffer(..., pinned=False) skips empty_pinned and returns pageable uint8.
    with monkeypatch.context() as mp:

        def _forbid_empty_pinned(*_args, **_kwargs):
            raise AssertionError("empty_pinned should not be called when pinned=False")

        mp.setattr(AccelPlane, "empty_pinned", staticmethod(_forbid_empty_pinned))
        pageable_buf = Transport._alloc_bounce_buffer(1024, "musa", pinned=False)
        assert pageable_buf.dtype == torch.uint8 and pageable_buf.numel() == 1024
        assert not pageable_buf.is_pinned()

    cpu_src = torch.arange(16, dtype=torch.float32).view(4, 4).t()
    staged_cpu = AccelPlane.stage_to_cpu(cpu_src, pinned=False)
    assert staged_cpu.is_contiguous() and torch.equal(staged_cpu, cpu_src)
    assert torch.equal(AccelPlane.stage_to_pinned_cpu(cpu_src), cpu_src)

    # 4. Real accelerator verification (CUDA / ROCm / MUSA / NPU):
    #    - stage_to_cpu(pinned=False) stays pageable while stage_to_pinned_cpu stays pinned
    #    - multi-chunk CPU-bounce transfer with num_slots=1 TX pageable + RX pinned round-trips bit-exact
    #    - BinaryFrameCodec D2H ring stays pageable when pinned host memory is uncached
    dev_type = AccelPlane.current_device_type()
    if dev_type is None:
        return

    dev = torch.device(f"{dev_type}:0")
    AccelPlane.set_current_device(dev)

    small_cpu = torch.arange(64, dtype=torch.float32)
    small_dev = small_cpu.to(dev)
    staged_pageable = AccelPlane.stage_to_cpu(small_dev, pinned=False)
    assert staged_pageable.device.type == "cpu"
    assert not staged_pageable.is_pinned()
    assert torch.equal(staged_pageable, small_cpu)

    staged_pinned = AccelPlane.stage_to_pinned_cpu(small_dev)
    assert staged_pinned.device.type == "cpu"
    assert staged_pinned.is_pinned()
    assert torch.equal(staged_pinned, small_cpu)

    # Multi-chunk payload (5+ chunks of 64 KiB with odd tail) over SHM streaming bounce.
    nbytes = 320 * 1024 + 13
    payload_cpu = torch.arange(nbytes, dtype=torch.int64).remainder(251).to(torch.uint8)
    payload_dev = payload_cpu.to(dev)

    port, stores = _make_tcp_stores(2, timeout_s=20)
    spec = ConnectionSpec(
        name=f"uncached_pinned_bounce_{port}",
        peers=(
            PeerSpec(
                rank=0,
                name="tx",
                ip="127.0.0.1",
                host_id=host_id,
                pid=os.getpid(),
                accelerator_type=AcceleratorType.MUSA_GPU,
            ),
            PeerSpec(
                rank=1,
                name="rx",
                ip="127.0.0.1",
                host_id=host_id,
                pid=os.getpid(),
                accelerator_type=AcceleratorType.MUSA_GPU,
            ),
        ),
        master_addr="127.0.0.1",
        master_port=port,
    )
    rx_results: dict[str, torch.Tensor] = {}
    tx_bounce_snapshot: dict[tuple[str, int, str, bool], list[torch.Tensor]] = {}
    rx_bounce_snapshot: dict[tuple[str, int, str, bool], list[torch.Tensor]] = {}
    worker_errs: list[BaseException] = []

    def _bounce_worker(rank: int) -> None:
        AccelPlane.set_current_device(dev)
        tr = Transport(rank=rank, num_channels=1, spec=spec)
        tr.init(store=stores[rank], timeout=timedelta(seconds=20))
        try:
            assert tr._cpu_plane is not None
            tr._cpu_plane._shm_stream_chunk_bytes = 64 * 1024
            if rank == 0:
                tr.send_accel_tensor(payload_dev, channel_id=0, same_device_ipc=False)
                tr.send(small_dev, dev_type, channel_id=0, async_op=False)
                tr.broadcast(small_dev, dev_type, channel_id=0, src=0, async_op=False)
                tx_bounce_snapshot.update(tr._bounce_buffers)
            else:
                dst_u8 = torch.empty(nbytes, dtype=torch.uint8, device=dev)
                tr.recv_accel_tensor_into(dst_u8, channel_id=0, same_device_ipc=False)
                rx_results["bounce"] = dst_u8.cpu()

                dst_send = torch.empty_like(small_dev)
                tr.recv(dst_send, dev_type, channel_id=0, async_op=False)
                rx_results["send"] = dst_send.cpu()

                dst_bcast = torch.empty_like(small_dev)
                tr.broadcast(dst_bcast, dev_type, channel_id=0, src=0, async_op=False)
                rx_results["bcast"] = dst_bcast.cpu()
                rx_bounce_snapshot.update(tr._bounce_buffers)
        except BaseException as exc:
            worker_errs.append(exc)
        finally:
            tr.shutdown()

    t0 = threading.Thread(target=_bounce_worker, args=(0,))
    t1 = threading.Thread(target=_bounce_worker, args=(1,))
    t0.start()
    t1.start()
    t0.join(timeout=30)
    t1.join(timeout=30)
    assert not worker_errs, f"Uncached pinned bounce test failed: {worker_errs!r}"
    assert torch.equal(rx_results["bounce"], payload_cpu)
    assert torch.equal(rx_results["send"], small_cpu)
    assert torch.equal(rx_results["bcast"], small_cpu)

    tx_key = ("p2p_tx", 0, dev_type, False)
    rx_key = ("p2p_rx", 0, dev_type, True)
    assert tx_key in tx_bounce_snapshot and len(tx_bounce_snapshot[tx_key]) == 1
    assert not tx_bounce_snapshot[tx_key][0].is_pinned()
    assert rx_key in rx_bounce_snapshot and len(rx_bounce_snapshot[rx_key]) == 2
    assert all(buf.is_pinned() for buf in rx_bounce_snapshot[rx_key])

    with monkeypatch.context() as mp:
        mp.setattr(
            StagingRingBuffer,
            "_supports_cached_pinned_host_memory",
            staticmethod(lambda: False),
        )
        codec = BinaryFrameCodec()
        encoded = codec.encode({"t": small_dev})
        assert codec._d2h_ring is not None and codec._d2h_ring.is_pinned is False
        decoded = codec.decode(encoded)
        assert torch.equal(decoded["t"], small_cpu)


def test_codec_decode_unaligned_uint8_tensor_ctypes_fallback_no_uaf(monkeypatch):
    """Decoding unaligned tensor/ndarray from a uint8 torch.Tensor survives GC under ctypes fallback."""
    import ctypes
    import gc

    codec = BinaryFrameCodec()
    # Choose a key length that makes data_base unaligned mod 8.
    expected_t = torch.arange(5, dtype=torch.int64)
    expected_np = np.arange(5, 10, dtype=np.int64)
    raw_bytes = bytes(codec.encode({"pad": "x", "t": expected_t, "a": expected_np}))
    prefix_size = codec._PREFIX_STRUCT.size
    _, header_len = codec._PREFIX_STRUCT.unpack_from(raw_bytes, 0)
    if (prefix_size + header_len) % 8 == 0:
        raw_bytes = bytes(
            codec.encode({"pad": "xx", "t": expected_t, "a": expected_np})
        )
        _, header_len = codec._PREFIX_STRUCT.unpack_from(raw_bytes, 0)
    assert (prefix_size + header_len) % 8 != 0

    def _ctypes_only_mv(tensor: Any, nbytes: int) -> memoryview:
        buf = (ctypes.c_ubyte * nbytes).from_address(tensor.data_ptr())
        return memoryview(buf).cast("B")

    monkeypatch.setattr(StagingRingBuffer, "_tensor_memoryview", _ctypes_only_mv)

    def _decode_and_drop() -> dict[str, Any]:
        u8 = torch.tensor(list(raw_bytes), dtype=torch.uint8)
        return codec.decode(u8)

    decoded = _decode_and_drop()
    gc.collect()
    # Spray freshly allocated memory to expose any dangling pointer.
    _spray = [torch.full((len(raw_bytes),), 0x7F, dtype=torch.uint8) for _ in range(32)]
    del _spray
    gc.collect()
    assert torch.equal(decoded["t"], expected_t)
    assert np.array_equal(decoded["a"], expected_np)


def test_http_handshake_burst_and_cpu_group_timeout_and_wildcard_register():
    """Startup burst >16 clients all negotiate connection; from_init_method forwards timeout; 0.0.0.0 registers node_ip."""
    from datetime import timedelta

    from rlinf.scheduler.transport.cpu_plane import CPUTensorGroup

    # 1. CPUTensorGroup.from_init_method forwards connect_timeout_s from timeout.
    grp = CPUTensorGroup.from_init_method(
        init_method="tcp://127.0.0.1:29500",
        rank=0,
        world_size=1,
        num_channels=1,
        group_name="timeout_probe",
        timeout=timedelta(seconds=300),
    )
    try:
        assert grp._timeout_s == 300.0
        assert grp._connect_timeout_s == 300.0
    finally:
        grp.close()

    # 2. 24 concurrent auto clients (> _DEFAULT_MAX_PENDING_HANDSHAKES=16) all upgrade to connection.
    async def _burst() -> None:
        srv = HTTPServer(host="127.0.0.1", port=0)

        @srv.get("/ping")
        def ping():
            return {"ok": True}

        async with srv:
            clients = [HTTPClient(srv.url, transport="auto") for _ in range(24)]
            try:
                results = await asyncio.gather(*(c.get("/ping") for c in clients))
                assert all(r == {"ok": True} for r in results)
                transports = [c.transport for c in clients]
                assert transports == ["connection"] * 24, (
                    f"Expected all 24 clients on connection, got {transports}"
                )
            finally:
                await asyncio.gather(*(c.close() for c in clients))

    asyncio.run(_burst())

    # 3. Worker.create_http_server(host="0.0.0.0", register=True) advertises node_ip, not 127.0.0.1.
    from types import SimpleNamespace

    from rlinf.scheduler.worker.worker import Worker

    async def _wildcard_register() -> None:
        mgr = ConnectionManager()
        worker = Worker.__new__(Worker)
        worker._worker_name = "WildcardWorker:0"
        worker._http_servers = {}
        worker._registered_http_servers = {}
        worker._worker_info = SimpleNamespace(node_ip="10.20.30.40")
        worker._rendezvous = SimpleNamespace(connection_manager=mgr)
        worker._setup_managers = lambda: None
        worker._resolve_http_local_device = lambda: None

        srv = worker.create_http_server(
            "svc_wild", host="0.0.0.0", port=0, register=True
        )
        async with srv:
            assert mgr.get_http_endpoint("svc_wild") == f"http://10.20.30.40:{srv.port}"
        assert mgr.get_http_endpoint("svc_wild") is None

    asyncio.run(_wildcard_register())


def test_codec_strict_types_rejects_pickle_and_dataclass_encode_and_decode():
    """strict_types=True refuses dataclasses and pickled payloads on both encode and decode."""
    import base64

    from rlinf.models.embodiment.reward.vlm_reward_utils.video_transport import (
        VIDEO_INPUT_KEY,
        decode_video_inputs,
    )

    executed: list[bool] = []

    class _SentinelPickle:
        def __reduce__(self):
            return (executed.append, (True,))

    @dataclass
    class _SampleDC:
        x: int

    default_codec = BinaryFrameCodec()
    strict_codec = BinaryFrameCodec(strict_types=True)

    # Default codec (strict_types=False) stays permissive.
    assert default_codec.decode(default_codec.encode(_SampleDC(7))) == _SampleDC(7)

    # strict_types=True rejects dataclass on encode and dataclass/pkl frames on decode.
    with pytest.raises(TypeError, match="strict_types=True"):
        strict_codec.encode(_SampleDC(7))

    dc_frame = default_codec.encode(_SampleDC(7))
    with pytest.raises(ValueError, match="dataclass"):
        strict_codec.decode(dc_frame)

    pkl_frame = default_codec.encode(_SentinelPickle())
    with pytest.raises(ValueError, match="pickled"):
        strict_codec.decode(pkl_frame)
    assert executed == []

    # video_transport preserves its no-pickle contract on crafted frames.
    for frame in (dc_frame, pkl_frame):
        encoded = {VIDEO_INPUT_KEY: base64.b64encode(frame).decode("ascii")}
        with pytest.raises(ValueError):
            decode_video_inputs(encoded)
    assert executed == []


def test_http_non_json_web_response_parity_across_all_modes():
    """Routes returning non-JSON aiohttp web.Response return raw bytes across all 4 modes."""
    from aiohttp import web

    async def _run() -> None:
        srv = HTTPServer(host="127.0.0.1", port=0)

        @srv.get("/media/{digest}")
        async def get_media(params: dict[str, Any]) -> web.Response:
            assert params["digest"] == "abc"
            return web.Response(body=b"\x89PNGraw", content_type="image/png")

        @srv.post("/stream")
        async def post_stream(_data: Any) -> web.Response:
            return web.Response(
                text="data: hello\n\n", content_type="text/event-stream"
            )

        async with srv:
            for mode in ("connection", "ws-stream", "http-frame", "http-json"):
                async with HTTPClient(srv.url, transport=mode) as cli:
                    img = await cli.get("/media/abc")
                    assert cli.transport == mode
                    assert img == b"\x89PNGraw", f"{mode}: got {img!r}"

                    sse = await cli.post("/stream", {"prompt": "hi"})
                    assert sse == b"data: hello\n\n", f"{mode}: got {sse!r}"

    asyncio.run(_run())


def test_http_connection_mid_transfer_send_failure_aborts_cleanly(monkeypatch):
    """Mid-transfer send/IPC failure aborts the Connection instead of injecting a stray RLS1 frame."""
    import pickle

    from rlinf.scheduler.connection.connection import Connection
    from rlinf.scheduler.transport.accel_plane import AccelPlane
    from rlinf.scheduler.transport.errors import TransportError

    # 1. HTTPServer over connection: RuntimeError raised after TAG_STRUCTURED header hits wire
    #    must abort the connection and surface TransportError/EOF/ConnectionError, never UnpicklingError.
    orig_send_raw = Connection._send_raw
    fail_once = {"armed": True}

    def _fail_first_server_tensor(self, tensor, backend, comm_id, **kwargs):
        if fail_once["armed"] and self._rank == 0 and tensor.numel() == 16:
            fail_once["armed"] = False
            raise RuntimeError("simulated mid-transfer IPC/send failure")
        return orig_send_raw(self, tensor, backend, comm_id, **kwargs)

    monkeypatch.setattr(Connection, "_send_raw", _fail_first_server_tensor)

    async def _run_http() -> None:
        srv = HTTPServer(host="127.0.0.1", port=0)

        @srv.post("/tensor")
        def get_tensor(_data):
            return {"t": torch.arange(16, dtype=torch.float32)}

        async with srv:
            async with HTTPClient(srv.url, transport="connection") as cli:
                with pytest.raises(
                    (TransportError, ConnectionError, EOFError, OSError)
                ) as exc_info:
                    await cli.post("/tensor", {"ok": True})
                assert not isinstance(exc_info.value, pickle.UnpicklingError)

    asyncio.run(_run_http())

    # 2. Transport.send_accel_tensor wraps RuntimeError from pack_ipc_tensor into TransportError and aborts.
    from rlinf.scheduler import ConnectionSpec, PeerSpec
    from rlinf.scheduler.hardware import AcceleratorType, AcceleratorUtil
    from rlinf.scheduler.transport import Transport

    spec_ipc = ConnectionSpec(
        name="ipc_abort_probe",
        peers=(
            PeerSpec(
                rank=0,
                name="p0",
                ip="127.0.0.1",
                accelerator_type=AcceleratorType.NV_GPU,
            ),
            PeerSpec(
                rank=1,
                name="p1",
                ip="127.0.0.1",
                accelerator_type=AcceleratorType.NV_GPU,
            ),
        ),
        master_addr="127.0.0.1",
    )
    tr_ipc = Transport(rank=0, num_channels=1, spec=spec_ipc)
    tr_ipc._is_initialized = True
    tr_ipc._cpu_plane = type(
        "_StubCpuPlane",
        (),
        {
            "send_channels": [object()],
            "recv_channels": [object()],
            "abort": lambda self: None,
        },
    )()
    monkeypatch.setattr(
        AcceleratorUtil, "supports_tensor_ipc", staticmethod(lambda _t: True)
    )
    monkeypatch.setattr(
        AccelPlane,
        "pack_ipc_tensor",
        staticmethod(lambda _t: (_ for _ in ()).throw(RuntimeError("ipc limit"))),
    )
    with pytest.raises(TransportError, match="ipc limit"):
        tr_ipc.send_accel_tensor(torch.zeros(4), channel_id=0, same_device_ipc=True)
    assert tr_ipc.is_aborted and "ipc limit" in (tr_ipc.abort_reason or "")


def test_slab_codec_plan_chunks_direct_alignment_and_bf16_unpack():
    """SlabCodec keeps singletons direct, skips empty tensors, aligns to 16B, and casts bf16->fp16."""
    from rlinf.scheduler.transport.slab import SlabCodec

    assert SlabCodec.plan_chunks([], 1024) == []
    assert SlabCodec.plan_chunks([((0, 4), torch.float32)], 1024) == []
    assert SlabCodec.plan_chunks([((8,), torch.float32)], 1024) == [("direct", 0, 32)]
    assert SlabCodec.plan_chunks([((4,), torch.float32), ((4,), torch.float32)], 0) == [
        ("direct", 0, 16),
        ("direct", 1, 16),
    ]

    mixed_specs = [
        ((3,), torch.bool),  # 3B -> offset 0
        ((5,), torch.uint8),  # 5B -> offset 16
        ((0, 2), torch.float32),  # 0B -> skipped
        ((4096,), torch.float32),  # 16384B > 1024 -> direct
        ((7,), torch.bfloat16),  # 14B -> offset 32
        ((4,), torch.int64),  # 32B -> offset 48
    ]
    plan = SlabCodec.plan_chunks(mixed_specs, max_chunk_bytes=1024)
    assert plan[0] == ("direct", 3, 16384)
    assert len(plan) == 2 and plan[1][0] == "slab"
    slab_entries = plan[1][1]
    assert [idx for idx, _, _ in slab_entries] == [0, 1, 4, 5]
    assert all(off % SlabCodec.ALIGN == 0 for _, off, _ in slab_entries)

    # Batched slab unpack must not raw-copy across distinct same-width dtypes (bf16 -> fp16).
    bf16_srcs = [
        torch.tensor([1.0, -2.5, 3.25, 4.5], dtype=torch.bfloat16),
        torch.tensor([5.0, -6.5], dtype=torch.bfloat16),
    ]
    bf16_specs = [(tuple(t.shape), t.dtype) for t in bf16_srcs]
    bf16_plan = SlabCodec.plan_chunks(bf16_specs, max_chunk_bytes=1024)
    assert len(bf16_plan) == 1 and bf16_plan[0][0] == "slab"
    _, bf16_entries, _ = bf16_plan[0]
    bf16_slab = SlabCodec.pack_slab(bf16_entries, bf16_srcs, torch.device("cpu"))
    fp16_outs: list[torch.Tensor | None] = [
        torch.zeros(4, dtype=torch.float16),
        torch.zeros(2, dtype=torch.float16),
    ]
    SlabCodec.unpack_slab_batched(
        bf16_slab, bf16_entries, bf16_specs, torch.device("cpu"), fp16_outs
    )
    for got, src in zip(fp16_outs, bf16_srcs):
        assert got is not None and got.dtype == torch.float16
        assert torch.equal(got, src.to(torch.float16))


def test_transport_preferred_slab_bytes_scales_with_link_and_hbm(monkeypatch):
    """Transport.preferred_slab_bytes scales across link classes and HBM capacities/headroom."""
    from rlinf.scheduler import ConnectionSpec, PeerSpec
    from rlinf.scheduler.hardware import AcceleratorType, AcceleratorUtil
    from rlinf.scheduler.transport import Transport
    from rlinf.scheduler.transport.accel_plane import AccelPlane

    nv_spec = ConnectionSpec(
        name="slab_sz_nv",
        peers=(
            PeerSpec(
                rank=0,
                name="a0",
                ip="127.0.0.1",
                accelerator_type=AcceleratorType.NV_GPU,
            ),
            PeerSpec(
                rank=1,
                name="a1",
                ip="127.0.0.1",
                accelerator_type=AcceleratorType.NV_GPU,
            ),
        ),
        master_addr="127.0.0.1",
    )
    tr_nv = Transport(rank=0, num_channels=1, spec=nv_spec)
    tr_nv._no_accel_ccl = False
    dev_fake = torch.device("privateuseone:0")
    GiB = 1024**3
    MiB = 1024**2
    with monkeypatch.context() as mp:
        mp.setattr(
            AcceleratorUtil, "supports_tensor_ipc", staticmethod(lambda _t: True)
        )
        for free_g, total_g, expected_m in (
            (8, 24, 32),  # 4090D 24 GB
            (16, 80, 128),  # A100/H100 80 GB spacious
            (2, 80, 64),  # A100/H100 80 GB collocated
            (0.5, 80, 16),  # tight HBM clamp
            (40, 141, 256),  # H200 141 GB
            (60, 192, 256),  # B200/GB200 192 GB
            (128, 384, 512),  # next-gen high-HBM cap
        ):
            mp.setattr(
                AccelPlane,
                "mem_get_info",
                classmethod(
                    lambda _cls, _d, f=int(free_g * GiB), t=int(total_g * GiB): (f, t)
                ),
            )
            assert tr_nv.preferred_slab_bytes(dev_fake) == expected_m * MiB
            assert (
                tr_nv.preferred_slab_bytes(dev_fake, same_device_ipc=True)
                == expected_m * MiB
            )
        # Non-native IPC and non-CCL always align to their 32 MiB pool unit.
        mp.setattr(
            AcceleratorUtil, "supports_tensor_ipc", staticmethod(lambda _t: False)
        )
        assert (
            tr_nv.preferred_slab_bytes(dev_fake, same_device_ipc=True)
            == Transport.DEVICE_IPC_SLAB_BYTES
        )
        tr_nv._no_accel_ccl = True
        assert tr_nv.preferred_slab_bytes(dev_fake) == 32 * MiB


def test_cpu_tensor_group_shm_stream_roundtrip():
    """CPUTensorGroup native MODE_SHM_STREAM transfers oversized tensors and byte frames cleanly."""
    import threading
    from datetime import timedelta

    from rlinf.scheduler.transport.cpu_plane import CPUTensorGroup

    port, stream_stores = _make_tcp_stores(2, timeout_s=20)

    payloads = [
        torch.arange(1024, dtype=torch.float32) + 1.0,  # 4 KB inline
        torch.arange(128 * 1024, dtype=torch.float32) + 2.0,  # 512 KB single SHM
        torch.arange(640 * 1024, dtype=torch.float32)
        + 3.0,  # 2.5 MB > 2 MB pool -> MODE_SHM_STREAM!
        torch.arange(256, dtype=torch.uint8),  # 256 B inline (sync_ack)
    ]
    large_bytes = bytes(range(256)) * 6144  # 1.5 MB > 1 MB pool/2 -> MODE_SHM_STREAM
    received: list[torch.Tensor] = []
    received_bytes: list[bytes] = []
    errors: list[BaseException] = []

    def _run_rank(rank: int) -> None:
        grp = CPUTensorGroup(
            store=stream_stores[rank],
            rank=rank,
            world_size=2,
            num_channels=1,
            group_name=f"stream_shm_{port}",
            timeout=timedelta(seconds=20),
            shm_pool_bytes=2 * 1024 * 1024,
        )
        try:
            if rank == 0:
                for idx, tensor in enumerate(payloads):
                    grp.send_channels[0].broadcast(
                        tensor, src=0, sync_ack=(idx == len(payloads) - 1)
                    )
                grp.send_channels[0].send_bytes(large_bytes, dst_rank=1)
                pool = grp._shm_pool_box[0]
                assert pool is not None
                assert len(pool._allocated) == 0, (
                    f"Expected all SHM slots released after MODE_SHM_STREAM, got {pool._allocated}"
                )
            else:
                for ref in payloads:
                    buf = torch.empty_like(ref)
                    grp.recv_channels[0].broadcast(buf, src=0)
                    received.append(buf)
                received_bytes.append(
                    bytes(grp.recv_channels[0].recv_bytes(src_rank=0))
                )
        except BaseException as exc:
            errors.append(exc)
        finally:
            grp.close()

    t0 = threading.Thread(target=_run_rank, args=(0,))
    t1 = threading.Thread(target=_run_rank, args=(1,))
    t0.start()
    t1.start()
    t0.join(timeout=30)
    t1.join(timeout=30)
    assert not errors, f"MODE_SHM_STREAM transfer failed: {errors!r}"
    assert len(received) == len(payloads)
    for got, exp in zip(received, payloads):
        assert torch.equal(got, exp)
    assert received_bytes == [large_bytes]


def test_cpu_tensor_group_shm_stream_peer_reset_during_ack():
    """Peer reset during MODE_SHM_STREAM ACK wait propagates ConnectionResetError / EOFError."""
    import struct
    import threading
    import time
    from datetime import timedelta

    from rlinf.scheduler.transport.cpu_plane import CPUTensorGroup

    err_port, err_stores = _make_tcp_stores(2, timeout_s=20)

    drain_err: list[BaseException] = []

    def _run_reset_case(rank: int) -> None:
        grp = CPUTensorGroup(
            store=err_stores[rank],
            rank=rank,
            world_size=2,
            num_channels=1,
            group_name=f"stream_shm_err_{err_port}",
            timeout=timedelta(seconds=20),
            shm_pool_bytes=2 * 1024 * 1024,
        )
        try:
            if rank == 1:
                time.sleep(0.2)
                for sock in list(grp._incoming_conns.values()):
                    sock.setsockopt(
                        socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                    )
                    sock.close()
            else:
                # 3 MB tensor on a 2 MB pool triggers MODE_SHM_STREAM (512 KB chunks);
                # sender blocks waiting for receiver ACKs when peer resets socket.
                big = torch.ones(3 * 1024 * 1024, dtype=torch.uint8)
                try:
                    grp.send_channels[0].broadcast(big, src=0)
                except BaseException as exc:
                    drain_err.append(exc)
        finally:
            grp.close()

    et0 = threading.Thread(target=_run_reset_case, args=(0,))
    et1 = threading.Thread(target=_run_reset_case, args=(1,))
    et0.start()
    et1.start()
    et0.join(timeout=20)
    et1.join(timeout=20)
    assert len(drain_err) == 1
    assert isinstance(
        drain_err[0], (ConnectionResetError, BrokenPipeError, EOFError)
    ), f"Expected peer reset error during MODE_SHM_STREAM, got {drain_err[0]!r}"


def test_cpu_tensor_group_shm_stream_chunk0_contention_inline_fallback():
    """Chunk-0 SHM contention falls back to inline socket without corrupting the persistent stream."""
    import threading
    from datetime import timedelta

    from rlinf.scheduler.transport.cpu_plane import CPUTensorGroup

    contend_port, contend_stores = _make_tcp_stores(2, timeout_s=20)

    contend_t1 = (
        torch.arange(384 * 1024, dtype=torch.float32) + 7.0
    )  # 1.5 MB (> pool/2)
    contend_stream_bytes = bytes(range(256)) * 4096  # 1 MB (> 256 KB threshold)
    contend_t2 = torch.arange(384 * 1024, dtype=torch.float32) - 3.0  # post-release SHM
    contend_rx: list[Any] = []
    contend_errs: list[BaseException] = []

    def _run_contend_case(rank: int) -> None:
        grp = CPUTensorGroup(
            store=contend_stores[rank],
            rank=rank,
            world_size=2,
            num_channels=1,
            group_name=f"stream_shm_contend_{contend_port}",
            timeout=timedelta(seconds=20),
            shm_pool_bytes=2 * 1024 * 1024,
        )
        try:
            if rank == 0:
                pool = grp._get_or_create_shm_pool()
                # Pin almost the entire 2 MB pool so chunk-0 SHM allocation raises MemoryError.
                hold = pool.put_view(
                    memoryview(bytearray(1900 * 1024)),
                    dtype_name="u8",
                    shape=(1900 * 1024,),
                )
                try:
                    grp.send_channels[0].broadcast(contend_t1, src=0)
                    mv_s = memoryview(contend_stream_bytes)
                    grp.send_channels[0].send_stream(
                        len(mv_s),
                        (
                            mv_s[i : i + 256 * 1024]
                            for i in range(0, len(mv_s), 256 * 1024)
                        ),
                        dst_rank=1,
                        chunk_bytes=256 * 1024,
                    )
                finally:
                    pool.release(hold)
                assert not grp.is_broken
                grp.send_channels[0].broadcast(contend_t2, src=0, sync_ack=True)
                assert len(pool._allocated) == 0
            else:
                b1 = torch.empty_like(contend_t1)
                grp.recv_channels[0].broadcast(b1, src=0)
                s_out = bytearray(len(contend_stream_bytes))
                s_mv = memoryview(s_out)
                s_off = [0]

                def _get_buf(_idx: int, take: int) -> memoryview:
                    return s_mv[s_off[0] : s_off[0] + take]

                def _on_ready(_idx: int, _off: int, take: int) -> None:
                    s_off[0] += take

                grp.recv_channels[0].recv_stream(
                    len(contend_stream_bytes),
                    src_rank=0,
                    chunk_bytes=256 * 1024,
                    get_chunk_buf=_get_buf,
                    on_chunk_ready=_on_ready,
                )
                b2 = torch.empty_like(contend_t2)
                grp.recv_channels[0].broadcast(b2, src=0)
                contend_rx.extend([b1, bytes(s_out), b2])
        except BaseException as exc:
            contend_errs.append(exc)
        finally:
            grp.close()

    ct0 = threading.Thread(target=_run_contend_case, args=(0,))
    ct1 = threading.Thread(target=_run_contend_case, args=(1,))
    ct0.start()
    ct1.start()
    ct0.join(timeout=20)
    ct1.join(timeout=20)
    assert not contend_errs, f"SHM contention fallback failed: {contend_errs!r}"
    assert len(contend_rx) == 3
    assert torch.equal(contend_rx[0], contend_t1)
    assert contend_rx[1] == contend_stream_bytes
    assert torch.equal(contend_rx[2], contend_t2)


def test_cpu_tensor_group_shm_stream_mid_send_exception_evicts_socket():
    """A non-socket exception mid-send_stream evicts the socket and releases SHM slots cleanly."""
    import threading
    from datetime import timedelta

    from rlinf.scheduler.transport.cpu_plane import CPUTensorGroup

    mid_port, mid_stores = _make_tcp_stores(2, timeout_s=20)

    mid_sender_err: list[BaseException] = []
    mid_recv_err: list[BaseException] = []
    mid_sender_broken: list[bool] = []
    mid_sender_leaked: list[int] = []

    def _run_mid_fail_case(rank: int) -> None:
        grp = CPUTensorGroup(
            store=mid_stores[rank],
            rank=rank,
            world_size=2,
            num_channels=1,
            group_name=f"stream_mid_fail_{mid_port}",
            timeout=timedelta(seconds=20),
            shm_pool_bytes=2 * 1024 * 1024,
        )
        try:
            if rank == 0:
                chunk0 = bytearray(512 * 1024)

                def _failing_iter():
                    yield memoryview(chunk0)
                    raise RuntimeError("producer boom after chunk 0")

                try:
                    grp.send_channels[0].send_stream(
                        1024 * 1024, _failing_iter(), dst_rank=1, chunk_bytes=512 * 1024
                    )
                except BaseException as exc:
                    mid_sender_err.append(exc)
                mid_sender_broken.append(grp.is_broken)
                pool = grp._shm_pool_box[0]
                mid_sender_leaked.append(
                    len(pool._allocated) if pool is not None else 0
                )
            else:
                rx_buf = bytearray(512 * 1024)
                rx_mv = memoryview(rx_buf)
                try:
                    grp.recv_channels[0].recv_stream(
                        1024 * 1024,
                        src_rank=0,
                        chunk_bytes=512 * 1024,
                        get_chunk_buf=lambda _i, take: rx_mv[:take],
                        on_chunk_ready=lambda _i, _o, _t: None,
                    )
                except BaseException as exc:
                    mid_recv_err.append(exc)
        finally:
            grp.close()

    mt0 = threading.Thread(target=_run_mid_fail_case, args=(0,))
    mt1 = threading.Thread(target=_run_mid_fail_case, args=(1,))
    mt0.start()
    mt1.start()
    mt0.join(timeout=20)
    mt1.join(timeout=20)
    assert len(mid_sender_err) == 1 and isinstance(mid_sender_err[0], RuntimeError)
    assert "producer boom" in str(mid_sender_err[0])
    assert mid_sender_broken == [True]
    assert mid_sender_leaked == [0]
    assert len(mid_recv_err) == 1 and isinstance(
        mid_recv_err[0], (EOFError, ConnectionResetError, BrokenPipeError)
    )


def test_cpu_tensor_group_shm_stream_concurrent_channels_tight_pool():
    """Concurrent MODE_SHM_STREAM channels reuse fixed upfront slots in a tight SHMBufferPool."""
    import threading
    from datetime import timedelta

    from rlinf.scheduler.transport.cpu_plane import CPUTensorGroup

    conc_port, conc_stores = _make_tcp_stores(2, timeout_s=20)

    conc_src = [
        torch.arange(512 * 1024, dtype=torch.float32) + 1.0,  # 2 MB (4 x 512 KB)
        torch.arange(512 * 1024, dtype=torch.float32) + 5.0,  # 2 MB (4 x 512 KB)
    ]
    conc_rx: dict[int, torch.Tensor] = {}
    conc_errs: list[BaseException] = []

    def _run_conc_case(rank: int) -> None:
        grp = CPUTensorGroup(
            store=conc_stores[rank],
            rank=rank,
            world_size=2,
            num_channels=2,
            group_name=f"stream_shm_conc_{conc_port}",
            timeout=timedelta(seconds=20),
            shm_pool_bytes=2 * 1024 * 1024,
        )
        try:
            if rank == 0:
                pool = grp._get_or_create_shm_pool()
                # Pin 900 KB of the 2 MB pool so at most two 512 KB slots fit
                # across both concurrent channels (1 slot each, no room to re-alloc).
                hold = pool.put_view(
                    memoryview(bytearray(900 * 1024)),
                    dtype_name="u8",
                    shape=(900 * 1024,),
                )
                try:
                    sub_errs: list[BaseException] = []

                    def _tx_ch(ch: int) -> None:
                        try:
                            grp.send_channels[ch].broadcast(conc_src[ch], src=0)
                        except BaseException as exc:
                            sub_errs.append(exc)

                    ch_threads = [
                        threading.Thread(target=_tx_ch, args=(ch,)) for ch in (0, 1)
                    ]
                    for th in ch_threads:
                        th.start()
                    for th in ch_threads:
                        th.join(timeout=20)
                    assert not sub_errs, (
                        f"Concurrent SHM stream tx failed: {sub_errs!r}"
                    )
                finally:
                    pool.release(hold)
                assert not grp.is_broken
                assert len(pool._allocated) == 0
            else:
                sub_errs = []

                def _rx_ch(ch: int) -> None:
                    try:
                        buf = torch.empty_like(conc_src[ch])
                        grp.recv_channels[ch].broadcast(buf, src=0)
                        conc_rx[ch] = buf
                    except BaseException as exc:
                        sub_errs.append(exc)

                ch_threads = [
                    threading.Thread(target=_rx_ch, args=(ch,)) for ch in (0, 1)
                ]
                for th in ch_threads:
                    th.start()
                for th in ch_threads:
                    th.join(timeout=20)
                assert not sub_errs, f"Concurrent SHM stream rx failed: {sub_errs!r}"
        except BaseException as exc:
            conc_errs.append(exc)
        finally:
            grp.close()

    kt0 = threading.Thread(target=_run_conc_case, args=(0,))
    kt1 = threading.Thread(target=_run_conc_case, args=(1,))
    kt0.start()
    kt1.start()
    kt0.join(timeout=20)
    kt1.join(timeout=20)
    assert not conc_errs, f"Concurrent tight-pool SHM streaming failed: {conc_errs!r}"
    for ch in (0, 1):
        assert torch.equal(conc_rx[ch], conc_src[ch])


def test_cpu_tensor_group_shm_stream_honors_receiver_chunk_bytes():
    """MODE_SHM_STREAM receive honors smaller receiver chunk_bytes when sender emits larger slices."""
    import threading
    from datetime import timedelta

    from rlinf.scheduler.transport.cpu_plane import CPUTensorGroup

    sub_port, sub_stores = _make_tcp_stores(2, timeout_s=20)

    sub_payload = bytes(i % 251 for i in range(1024 * 1024))
    sub_rx = bytearray(len(sub_payload))
    sub_seen_takes: list[int] = []
    sub_errs: list[BaseException] = []

    def _run_subchunk_case(rank: int) -> None:
        grp = CPUTensorGroup(
            store=sub_stores[rank],
            rank=rank,
            world_size=2,
            num_channels=1,
            group_name=f"stream_subchunk_{sub_port}",
            timeout=timedelta(seconds=20),
            shm_pool_bytes=2 * 1024 * 1024,
            shm_stream_chunk_bytes=(512 * 1024 if rank == 0 else 256 * 1024),
        )
        try:
            if rank == 0:
                mv = memoryview(sub_payload)
                grp.send_channels[0].send_stream(
                    len(sub_payload),
                    (
                        mv[o : o + 512 * 1024]
                        for o in range(0, len(sub_payload), 512 * 1024)
                    ),
                    dst_rank=1,
                    chunk_bytes=512 * 1024,
                )
            else:
                slot_buf = bytearray(256 * 1024)
                slot_mv = memoryview(slot_buf)

                def _get_buf(_idx: int, take: int) -> memoryview:
                    assert take <= 256 * 1024
                    sub_seen_takes.append(take)
                    return slot_mv[:take]

                def _on_ready(_idx: int, off: int, take: int) -> None:
                    sub_rx[off : off + take] = slot_mv[:take]

                grp.recv_channels[0].recv_stream(
                    len(sub_payload),
                    src_rank=0,
                    chunk_bytes=256 * 1024,
                    get_chunk_buf=_get_buf,
                    on_chunk_ready=_on_ready,
                )
        except BaseException as exc:
            sub_errs.append(exc)
        finally:
            grp.close()

    st0 = threading.Thread(target=_run_subchunk_case, args=(0,))
    st1 = threading.Thread(target=_run_subchunk_case, args=(1,))
    st0.start()
    st1.start()
    st0.join(timeout=20)
    st1.join(timeout=20)
    assert not sub_errs, f"Mismatched SHM stream sub-chunking failed: {sub_errs!r}"
    assert bytes(sub_rx) == sub_payload
    assert sub_seen_takes == [256 * 1024] * 4


def test_cpu_tensor_group_shm_stream_rejects_excess_chunks():
    """Stream senders reject excess chunks before writing past total_nbytes on SHM and inline paths."""
    import threading
    from datetime import timedelta

    from rlinf.scheduler.transport.cpu_plane import CPUTensorGroup

    for total_nbytes, chunks_sizes, chunk_bytes in (
        (300 * 1024, (256 * 1024, 94 * 1024), 256 * 1024),
        (1024, (512, 512, 256), 512),
    ):
        ovf_port, ovf_stores = _make_tcp_stores(2, timeout_s=20)

        ovf_tx_err: list[BaseException] = []
        ovf_rx_trailing: list[bytes] = []

        def _run_overflow_case(
            rank: int,
            *,
            _port: int = ovf_port,
            _stores: list[Any] = ovf_stores,
            _total: int = total_nbytes,
            _sizes: tuple[int, ...] = chunks_sizes,
            _chunk: int = chunk_bytes,
            _tx_err: list[BaseException] = ovf_tx_err,
            _trailing: list[bytes] = ovf_rx_trailing,
        ) -> None:
            grp = CPUTensorGroup(
                store=_stores[rank],
                rank=rank,
                world_size=2,
                num_channels=1,
                group_name=f"stream_ovf_{_port}",
                timeout=timedelta(seconds=20),
                shm_pool_bytes=2 * 1024 * 1024,
            )
            try:
                if rank == 0:
                    try:
                        grp.send_channels[0].send_stream(
                            _total,
                            (memoryview(bytearray(sz)) for sz in _sizes),
                            dst_rank=1,
                            chunk_bytes=_chunk,
                        )
                    except BaseException as exc:
                        _tx_err.append(exc)
                else:
                    buf = bytearray(_chunk)
                    mv = memoryview(buf)
                    try:
                        grp.recv_channels[0].recv_stream(
                            _total,
                            src_rank=0,
                            chunk_bytes=_chunk,
                            get_chunk_buf=lambda _i, take: mv[:take],
                            on_chunk_ready=lambda _i, _o, _t: None,
                        )
                        sock = grp._incoming_conns.get((0, 0, 0))
                        if sock is not None:
                            sock.settimeout(0.5)
                            _trailing.append(sock.recv(64))
                    except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
                        _trailing.append(b"")
            finally:
                grp.close()

        ot0 = threading.Thread(target=_run_overflow_case, args=(0,))
        ot1 = threading.Thread(target=_run_overflow_case, args=(1,))
        ot0.start()
        ot1.start()
        ot0.join(timeout=20)
        ot1.join(timeout=20)
        assert len(ovf_tx_err) == 1 and isinstance(ovf_tx_err[0], RuntimeError)
        assert "byte count mismatch" in str(ovf_tx_err[0])
        assert ovf_rx_trailing == [b""]


def test_coalesced_accel_ipc_ccl_and_pipelined_shm_multi_tensor_roundtrip():
    """Multi-tensor >32 MB payloads round-trip bit-exact over pipelined CPU-SHM, coalesced CUDA IPC, and concurrent 3-rank broadcast."""
    if not torch.cuda.is_available():
        pytest.skip(
            "CUDA device required for accelerator coalescing and SHM pipeline test."
        )

    # Subtest A: 2-process non-IPC same-device pipelined flat-slab CPU-SHM (120 mixed tensors + 40 MB oversized tensor)
    # and native CUDA IPC flat-slab coalescing (120 mixed tensors spanning >64 MB across 2 slabs).
    worker_2rank = "\n".join(
        [
            "import os, sys, torch",
            "from collections import OrderedDict",
            "from datetime import timedelta",
            "import torch.distributed as dist",
            "from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec, WorkerAddress",
            "from rlinf.scheduler.hardware import AcceleratorType",
            "from rlinf.scheduler.transport.cpu_plane import SocketStreamIO",
            "mode = sys.argv[1]",
            "rank = int(sys.argv[2])",
            "port = int(sys.argv[3])",
            "torch.cuda.set_device(0)",
            "host_id = SocketStreamIO.get_host_id()",
            "other_pid = os.getpid() + 1",
            "accel_type = AcceleratorType.INTEL_GPU if mode == 'non_ipc' else AcceleratorType.NV_GPU",
            "addr0 = WorkerAddress(f'Coal_{mode}', 0)",
            "addr1 = WorkerAddress(f'Coal_{mode}', 1)",
            "peers = (",
            "    PeerSpec(rank=0, name=addr0.get_name(), ip='127.0.0.1', host_id=host_id, pid=other_pid if rank == 1 else os.getpid(), node_rank=0, global_accelerator_ids=(0,), accelerator_type=accel_type, device_uuid='shared-dev-0', address=addr0),",
            "    PeerSpec(rank=1, name=addr1.get_name(), ip='127.0.0.1', host_id=host_id, pid=other_pid if rank == 0 else os.getpid(), node_rank=0, global_accelerator_ids=(0,), accelerator_type=accel_type, device_uuid='shared-dev-0', address=addr1),",
            ")",
            "spec = ConnectionSpec(name=f'coal_{mode}_{port}', peers=peers, master_addr='127.0.0.1', master_port=port)",
            "store = dist.TCPStore('127.0.0.1', port, None, is_master=False, timeout=timedelta(seconds=30), wait_for_workers=False)",
            "conn = Connection(spec, rank=rank, store=store, start_work_queues=True, require_contiguous=False, local_device=torch.device('cuda:0'))",
            "try:",
            "    g = torch.Generator(device='cuda:0').manual_seed(2026)",
            "    sd = OrderedDict()",
            "    sd['empty'] = torch.empty((0, 4), dtype=torch.float32, device='cuda:0')",
            "    sd['flag'] = torch.tensor([True, False, True], dtype=torch.bool, device='cuda:0')",
            "    sd['u8'] = torch.arange(17, dtype=torch.uint8, device='cuda:0')",
            "    sd['i64'] = torch.arange(9, dtype=torch.int64, device='cuda:0') * 13",
            "    sd['noncontig'] = torch.arange(120, dtype=torch.float32, device='cuda:0').view(10, 12).t()",
            "    # Include a 40 MB tensor (> 32 MB SHM pool half) + 115 medium bf16/fp32 tensors (~75 MB total).",
            "    sd['oversized'] = torch.randn((10 * 1024 * 1024,), dtype=torch.float32, device='cuda:0', generator=g)",
            "    for i in range(115):",
            "        dt = torch.bfloat16 if i % 2 == 0 else torch.float32",
            "        sd[f'layer.{i}.w'] = torch.randn((256, 512), dtype=dt, device='cuda:0', generator=g)",
            "    oversized_ref = sd['oversized'] * 2.0",
            "    if rank == 0:",
            "        conn.send(sd)",
            "        conn.send_tensor(oversized_ref)",
            "        conn.broadcast(sd, src_addr=addr0)",
            "    else:",
            "        rx = conn.recv()",
            "        assert list(rx.keys()) == list(sd.keys())",
            "        for k, exp in sd.items():",
            "            assert rx[k].device == torch.device('cuda:0') and rx[k].dtype == exp.dtype and rx[k].shape == exp.shape",
            "            assert torch.equal(rx[k], exp), f'{mode} P2P mismatch on {k}'",
            "        dst_oversized = torch.empty_like(oversized_ref)",
            "        conn.recv_tensor(dst_oversized)",
            "        assert torch.equal(dst_oversized, oversized_ref)",
            "        bc = conn.broadcast(None, src_addr=addr0)",
            "        for k, exp in sd.items():",
            "            assert torch.equal(bc[k], exp), f'{mode} bcast mismatch on {k}'",
            "    print(f'COAL_{mode}_OK_{rank}')",
            "finally:",
            "    conn.close()",
        ]
    )

    for mode in ("non_ipc", "cuda_ipc"):
        port, _master_store = _open_parent_tcp_store(timeout_s=45)
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", worker_2rank, mode, str(r), str(port)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for r in (0, 1)
        ]
        try:
            outs = [p.communicate(timeout=60) for p in procs]
            for r, (out, err) in enumerate(outs):
                assert procs[r].returncode == 0, (
                    f"{mode} rank {r} failed rc={procs[r].returncode}\n{out}\n{err}"
                )
                assert f"COAL_{mode}_OK_{r}" in out
        finally:
            _cleanup_procs(procs)
            del _master_store

    # Subtest B: 3-rank concurrent same-GPU IPC + cross-GPU NCCL coalesced broadcast (requires >=2 GPUs).
    if torch.cuda.device_count() < 2:
        return

    worker_3rank = "\n".join(
        [
            "import os, sys, torch",
            "from collections import OrderedDict",
            "from datetime import timedelta",
            "import torch.distributed as dist",
            "from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec, WorkerAddress",
            "from rlinf.scheduler.hardware import AcceleratorType",
            "from rlinf.scheduler.transport.cpu_plane import SocketStreamIO",
            "rank = int(sys.argv[1])",
            "port = int(sys.argv[2])",
            "sub_port_ipc = int(sys.argv[3])",
            "sub_port_ccl = int(sys.argv[4])",
            "dev_idx = 0 if rank in (0, 1) else 1",
            "torch.cuda.set_device(dev_idx)",
            "dev = torch.device(f'cuda:{dev_idx}')",
            "host_id = SocketStreamIO.get_host_id()",
            "addrs = [WorkerAddress('FanOut', i) for i in range(3)]",
            "peers = (",
            "    PeerSpec(rank=0, name=addrs[0].get_name(), ip='127.0.0.1', host_id=host_id, pid=1000, node_rank=0, global_accelerator_ids=(0,), accelerator_type=AcceleratorType.NV_GPU, device_uuid='dev-0', address=addrs[0]),",
            "    PeerSpec(rank=1, name=addrs[1].get_name(), ip='127.0.0.1', host_id=host_id, pid=1001, node_rank=0, global_accelerator_ids=(0,), accelerator_type=AcceleratorType.NV_GPU, device_uuid='dev-0', address=addrs[1]),",
            "    PeerSpec(rank=2, name=addrs[2].get_name(), ip='127.0.0.1', host_id=host_id, pid=1002, node_rank=0, global_accelerator_ids=(1,), accelerator_type=AcceleratorType.NV_GPU, device_uuid='dev-1', address=addrs[2]),",
            ")",
            "created_subs = []",
            "def sub_factory(sub_addrs, *, name, start_work_queues=False):",
            "    sub_ranks = [addrs.index(a) for a in sub_addrs]",
            "    sub_rank = sub_ranks.index(rank)",
            "    sub_peers = tuple(PeerSpec(rank=i, name=peers[r].name, ip=peers[r].ip, host_id=peers[r].host_id, pid=peers[r].pid, node_rank=0, global_accelerator_ids=peers[r].global_accelerator_ids, accelerator_type=AcceleratorType.NV_GPU, device_uuid=peers[r].device_uuid, address=peers[r].address) for i, r in enumerate(sub_ranks))",
            "    use_port = sub_port_ipc if sub_ranks == [0, 1] else sub_port_ccl",
            "    sub_spec = ConnectionSpec(name=name, peers=sub_peers, master_addr='127.0.0.1', master_port=use_port)",
            "    sub_store = dist.TCPStore('127.0.0.1', use_port, None, is_master=False, timeout=timedelta(seconds=30), wait_for_workers=False)",
            "    sub_c = Connection(sub_spec, rank=sub_rank, store=sub_store, start_work_queues=start_work_queues, local_device=dev)",
            "    created_subs.append(sub_c)",
            "    return sub_c",
            "spec = ConnectionSpec(name=f'fanout3_{port}', peers=peers, master_addr='127.0.0.1', master_port=port)",
            "store = dist.TCPStore('127.0.0.1', port, None, is_master=False, timeout=timedelta(seconds=30), wait_for_workers=False)",
            "conn = Connection(spec, rank=rank, store=store, start_work_queues=True, local_device=dev, sub_connection_factory=sub_factory)",
            "try:",
            "    g = torch.Generator(device=dev).manual_seed(777)",
            "    expected = OrderedDict()",
            "    expected['empty'] = torch.empty((0, 3), dtype=torch.float32, device=dev)",
            "    for i in range(96):",
            "        dt = torch.bfloat16 if i % 2 == 0 else torch.float32",
            "        expected[f'p.{i}'] = torch.randn((256, 512), dtype=dt, device=dev, generator=g)",
            "    expected['cpu_meta'] = torch.arange(8, dtype=torch.int64)",
            "    out = conn.broadcast(expected if rank == 0 else None, src_addr=addrs[0])",
            "    assert list(out.keys()) == list(expected.keys())",
            "    for k, exp in expected.items():",
            "        if k == 'cpu_meta':",
            "            assert out[k].is_cpu and torch.equal(out[k], exp)",
            "        else:",
            "            assert out[k].device == dev and torch.equal(out[k], exp), f'rank {rank} mismatch on {k}'",
            "    print(f'FANOUT3_OK_{rank}')",
            "finally:",
            "    for sc in created_subs:",
            "        sc.close()",
            "    conn.close()",
        ]
    )
    store_pairs = [_open_parent_tcp_store(timeout_s=45) for _ in range(3)]
    ports = [p for p, _ in store_pairs]
    _master_stores = [st for _, st in store_pairs]
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_3rank, str(r), *(str(p) for p in ports)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for r in (0, 1, 2)
    ]
    try:
        outs = [p.communicate(timeout=60) for p in procs]
        for r, (out, err) in enumerate(outs):
            assert procs[r].returncode == 0, (
                f"3-rank fanout rank {r} failed rc={procs[r].returncode}\n{out}\n{err}"
            )
            assert f"FANOUT3_OK_{r}" in out
    finally:
        _cleanup_procs(procs)
        del _master_stores, store_pairs

    # Subtest C: 3-rank non-CCL _broadcast_accel_coalesced(sync_after=False) must
    # report needs_sync=True on receivers (so diff_dev_repr schedules stream sync).
    import threading

    from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec, WorkerAddress
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.scheduler.transport.cpu_plane import SocketStreamIO

    nccl_port, nccl_stores = _make_tcp_stores(3, timeout_s=20)

    host_id = SocketStreamIO.get_host_id()
    addrs3 = [WorkerAddress("NonCcl3", i) for i in range(3)]
    peers3 = tuple(
        PeerSpec(
            rank=i,
            name=addrs3[i].get_name(),
            ip="127.0.0.1",
            host_id=host_id,
            pid=2000 + i,
            node_rank=0,
            global_accelerator_ids=(i,),
            accelerator_type=AcceleratorType.INTEL_GPU,
            address=addrs3[i],
        )
        for i in range(3)
    )
    spec3 = ConnectionSpec(
        name=f"nonccl3_{nccl_port}",
        peers=peers3,
        master_addr="127.0.0.1",
        master_port=nccl_port,
    )
    dev0 = torch.device("cuda:0")
    src_tensors = [
        torch.arange(256, dtype=torch.float32, device=dev0),
        torch.arange(512, dtype=torch.bfloat16, device=dev0) - 3.0,
    ]
    specs3 = [(tuple(t.shape), t.dtype) for t in src_tensors]
    needs_sync_by_rank: dict[int, bool] = {}
    errs3: list[BaseException] = []
    done_barrier = threading.Barrier(3)

    def _run_nonccl3(rank: int) -> None:
        torch.cuda.set_device(0)
        c = None
        try:
            c = Connection(
                spec3,
                rank=rank,
                store=nccl_stores[rank],
                start_work_queues=False,
                local_device=dev0,
            )
            bufs = (
                src_tensors
                if rank == 0
                else [torch.empty(sh, dtype=dt, device=dev0) for sh, dt in specs3]
            )
            if rank == 0:
                needs_sync = c._send_accel_list(
                    bufs,
                    comm_id=0,
                    collective=True,
                    src_rank=0,
                    slab_bytes=32 * 1024 * 1024,
                    sync_after=False,
                )
            else:
                _, needs_sync = c._recv_accel_list(
                    specs3,
                    dev0,
                    comm_id=0,
                    collective=True,
                    src_rank=0,
                    out_tensors=bufs,
                    slab_bytes=32 * 1024 * 1024,
                    sync_after=False,
                )
            needs_sync_by_rank[rank] = needs_sync
            if needs_sync:
                c._sync_accel_devices(bufs)
            for got, exp in zip(bufs, src_tensors):
                assert torch.equal(got, exp)
            done_barrier.wait(timeout=20)
        except BaseException as exc:
            errs3.append(exc)
            done_barrier.abort()
        finally:
            if c is not None:
                c.close()

    threads3 = [threading.Thread(target=_run_nonccl3, args=(r,)) for r in range(3)]
    for t in threads3:
        t.start()
    for t in threads3:
        t.join(timeout=30)
    assert not errs3, f"3-rank non-CCL broadcast failed: {errs3!r}"
    assert needs_sync_by_rank == {0: False, 1: True, 2: True}


class _FakeAscendCLLib:
    """In-process CPU-memory fake of libascendcl.so aclrtIpcMem* C ABI with thread-local ACL context."""

    ACL_ERROR_RT_CONTEXT_NULL = 107002

    def __init__(
        self,
        *,
        fail_import: bool = False,
        fail_set_pid: bool = False,
        reject_import_flags: set[int] | None = None,
        max_allocs: int | None = None,
        on_import: Any = None,
    ):
        import threading

        self.fail_import = fail_import
        self.fail_set_pid = fail_set_pid
        self.reject_import_flags = set(reject_import_flags or ())
        self.max_allocs = max_allocs
        self.on_import = on_import
        self.allocs: dict[int, Any] = {}
        self.exported: dict[bytes, tuple[int, int]] = {}
        self.imported: set[bytes] = set()
        self.events: list[tuple[str, Any]] = []
        self.import_flags_seen: list[int] = []
        self._next_id = 0
        self._lock = threading.Lock()
        self._tls = threading.local()

    def set_device(self, dev: torch.device) -> None:
        self._tls.device = dev

    def _has_ctx(self) -> bool:
        return getattr(self._tls, "device", None) is not None

    def aclrtMalloc(self, dev_ptr_ref, size, _policy):
        import ctypes

        if not self._has_ctx():
            return self.ACL_ERROR_RT_CONTEXT_NULL
        with self._lock:
            if self.max_allocs is not None and len(self.allocs) >= self.max_allocs:
                return 207001
            buf = (ctypes.c_ubyte * int(size))()
            addr = ctypes.addressof(buf)
            self.allocs[addr] = buf
            dev_ptr_ref._obj.value = addr
            self.events.append(("malloc", addr))
        return 0

    def aclrtFree(self, dev_ptr):
        if not self._has_ctx():
            return self.ACL_ERROR_RT_CONTEXT_NULL
        addr = int(dev_ptr.value)
        with self._lock:
            # Exporter must not free while an importer still holds a key to this ptr.
            assert all(
                not (k in self.imported and p == addr)
                for k, (p, _) in self.exported.items()
            ), "aclrtFree called before importer closed IPC key"
            self.allocs.pop(addr)
            self.events.append(("free", addr))
        return 0

    def aclrtIpcMemGetExportKey(self, dev_ptr, size, key_buf, key_len, flag):
        if not self._has_ctx():
            return self.ACL_ERROR_RT_CONTEXT_NULL
        with self._lock:
            self._next_id += 1
            key = f"ascend-ipc-key-{self._next_id}-f{int(flag)}".encode("ascii")
            assert len(key) < int(key_len)
            key_buf.value = key
            self.exported[key] = (int(dev_ptr.value), int(size))
            self.events.append(("export", key))
        return 0

    def aclrtIpcMemSetImportPid(self, key_buf, pid_arr, num):
        self.events.append(
            ("set_pid", (bytes(key_buf.value), int(pid_arr[0]), int(num)))
        )
        return 507001 if self.fail_set_pid else 0

    def aclrtIpcMemImportByKey(self, dev_ptr_ref, key, flags):
        if not self._has_ctx():
            return self.ACL_ERROR_RT_CONTEXT_NULL
        if self.on_import is not None:
            self.on_import()
        key_b = bytes(key)
        flag_i = int(flags)
        with self._lock:
            self.import_flags_seen.append(flag_i)
            if self.fail_import or flag_i in self.reject_import_flags:
                self.events.append(("import_fail", key_b))
                return 207000 if flag_i in self.reject_import_flags else 507002
            addr, _ = self.exported[key_b]
            self.imported.add(key_b)
            dev_ptr_ref._obj.value = addr
            self.events.append(("import", key_b))
        return 0

    def aclrtIpcMemClose(self, key):
        if not self._has_ctx():
            return self.ACL_ERROR_RT_CONTEXT_NULL
        key_b = bytes(key)
        with self._lock:
            if key_b in self.imported:
                self.imported.remove(key_b)
                self.events.append(("close_rx", key_b))
            else:
                self.exported.pop(key_b, None)
                self.events.append(("close_tx", key_b))
        return 0

    def aclrtMemcpyAsync(self, dst_ptr, dst_max, src_ptr, count, kind, _stream):
        import ctypes

        from rlinf.scheduler.hardware.accelerators.ascend_npu import AscendIpcRuntime

        if not self._has_ctx():
            return self.ACL_ERROR_RT_CONTEXT_NULL
        assert int(kind) == AscendIpcRuntime.ACL_MEMCPY_DEVICE_TO_DEVICE
        assert int(count) <= int(dst_max)
        ctypes.memmove(int(dst_ptr.value), int(src_ptr.value), int(count))
        return 0

    def aclrtSynchronizeStream(self, _stream):
        if not self._has_ctx():
            return self.ACL_ERROR_RT_CONTEXT_NULL
        return 0

    def aclrtDeviceGetBareTgid(self, pid_ref):
        pid_ref._obj.value = 42424
        return 0


def test_ascend_ipc_runtime_alignment_flags_and_discovery(monkeypatch):
    """AscendIpcRuntime aligns slabs to 2 MiB, adapts import flags, discovers libacl_rt, and defers close."""
    import ctypes
    import threading

    from rlinf.scheduler.hardware.accelerators.ascend_npu import AscendIpcRuntime
    from rlinf.scheduler.transport.slab import DeviceIpcSlabSession

    lib_fallback = _FakeAscendCLLib(fail_set_pid=True)
    rt_fb = AscendIpcRuntime(
        lib_fallback,
        stream_provider=lambda _d: 1,
        device_setter=lib_fallback.set_device,
    )
    assert rt_fb.get_peer_pid() == 42424
    dev_cpu = torch.device("cpu")
    ptr, key = rt_fb.alloc_exported_slab(4096, dev_cpu, peer_pid=9999)
    assert key.endswith(b"-f1")
    # Sub-2 MiB allocations round up to 2 MiB for Ascend 910B/910C/950 page checks.
    assert lib_fallback.exported[key][1] == AscendIpcRuntime.ACL_IPC_ALIGN_BYTES
    assert (
        AscendIpcRuntime._align_ipc_size(AscendIpcRuntime.ACL_IPC_ALIGN_BYTES)
        == AscendIpcRuntime.ACL_IPC_ALIGN_BYTES
    )
    session = DeviceIpcSlabSession(
        role="tx", runtime=rt_fb, device=dev_cpu, slab_bytes=4096, slabs=[(ptr, key)]
    )
    # Close requested on a fresh thread while another transfer holds session.use()
    # must defer release until use() exits, and still bind ACL device context cleanly.
    with session.use() as borrowed:
        assert borrowed == [(ptr, key)]
        closer = threading.Thread(target=session.close)
        closer.start()
        closer.join(timeout=5)
        assert len(lib_fallback.allocs) == 1
    assert len(lib_fallback.allocs) == 0

    # 1b. Import flag adaptation: retry ENABLE_PEER_ACCESS (1) when DEFAULT (0)
    #     fails and cache the working flag; report both flag errors when both fail.
    lib_peer_flag = _FakeAscendCLLib(reject_import_flags={0})
    rt_peer = AscendIpcRuntime(
        lib_peer_flag,
        stream_provider=lambda _d: 1,
        device_setter=lib_peer_flag.set_device,
    )
    p1, k1 = rt_peer.alloc_exported_slab(4096, dev_cpu, peer_pid=1234)
    p2, k2 = rt_peer.alloc_exported_slab(4096, dev_cpu, peer_pid=1234)
    try:
        assert rt_peer.import_slab(k1, dev_cpu) == p1
        assert rt_peer.import_slab(k2, dev_cpu) == p2
        # First import fell back 0 -> 1; second import used cached flag=1 directly.
        assert lib_peer_flag.import_flags_seen == [0, 1, 1]
    finally:
        rt_peer.close_imported_slab(k1, dev_cpu)
        rt_peer.close_imported_slab(k2, dev_cpu)
        rt_peer.free_exported_slab(p1, k1, dev_cpu)
        rt_peer.free_exported_slab(p2, k2, dev_cpu)

    lib_both_fail = _FakeAscendCLLib(reject_import_flags={0, 1})
    rt_both_fail = AscendIpcRuntime(
        lib_both_fail,
        stream_provider=lambda _d: 1,
        device_setter=lib_both_fail.set_device,
    )
    pf, kf = rt_both_fail.alloc_exported_slab(4096, dev_cpu)
    try:
        with pytest.raises(RuntimeError, match=r"flag=0: rc=207000.*flag=1: rc=207000"):
            rt_both_fail.import_slab(kf, dev_cpu)
    finally:
        rt_both_fail.free_exported_slab(pf, kf, dev_cpu)

    # 1c. Library discovery skips legacy libs lacking aclrtIpcMem* symbols and
    #     finds CANN 8.5/9.x libacl_rt.so under /usr/local/Ascend/cann/lib64/.
    class _LegacyLib:
        aclrtMalloc = object()

    valid_cann9_lib = _FakeAscendCLLib()
    probed_paths: list[str] = []

    def _fake_cdll(path: str):
        probed_paths.append(path)
        if path == "libascendcl.so":
            return _LegacyLib()
        if path == "/usr/local/Ascend/cann/lib64/libacl_rt.so":
            return valid_cann9_lib
        raise OSError(f"missing {path}")

    with monkeypatch.context() as mp:
        mp.delenv("ASCEND_HOME_PATH", raising=False)
        mp.delenv("ASCEND_TOOLKIT_HOME", raising=False)
        mp.setattr(ctypes, "CDLL", _fake_cdll)
        assert AscendIpcRuntime._load_ascendcl() is valid_cann9_lib
    assert probed_paths == [
        "libacl_rt.so",
        "libascendcl.so",
        "/usr/local/Ascend/cann/lib64/libacl_rt.so",
    ]


def _run_ascend_ipc_pair(
    monkeypatch,
    fake_lib: _FakeAscendCLLib,
    expect_disabled: bool,
    *,
    native_ipc: bool = False,
) -> None:
    import threading

    from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec, WorkerAddress
    from rlinf.scheduler.hardware import AcceleratorType, AcceleratorUtil
    from rlinf.scheduler.hardware.accelerators.ascend_npu import AscendIpcRuntime
    from rlinf.scheduler.transport import Transport
    from rlinf.scheduler.transport.cpu_plane import SocketStreamIO

    rt = AscendIpcRuntime(
        fake_lib,
        stream_provider=lambda _d: 1,
        device_setter=fake_lib.set_device,
    )
    with monkeypatch.context() as mp:
        mp.setattr(Transport, "DEVICE_IPC_SLAB_BYTES", 4096)
        mp.setattr(
            AcceleratorUtil,
            "get_device_ipc_runtime",
            staticmethod(lambda _t: rt),
        )
        mp.setattr(
            AcceleratorUtil,
            "supports_tensor_ipc",
            staticmethod(lambda _t: native_ipc),
        )
        if native_ipc:
            from rlinf.scheduler.transport.accel_plane import AccelPlane

            mp.setattr(
                AccelPlane,
                "pack_ipc_tensor",
                staticmethod(
                    lambda _t: (_ for _ in ()).throw(
                        AssertionError(
                            "native tensor IPC must not preempt DeviceIpcRuntime"
                        )
                    )
                ),
            )

        port, pair_stores = _make_tcp_stores(2, timeout_s=20)
        host_id = SocketStreamIO.get_host_id()
        addr0 = WorkerAddress("AscendIpc", 0)
        addr1 = WorkerAddress("AscendIpc", 1)
        peers = (
            PeerSpec(
                rank=0,
                name=addr0.get_name(),
                ip="127.0.0.1",
                host_id=host_id,
                pid=1111,
                accelerator_type=AcceleratorType.NPU,
                device_uuid="npu-0",
                address=addr0,
            ),
            PeerSpec(
                rank=1,
                name=addr1.get_name(),
                ip="127.0.0.1",
                host_id=host_id,
                pid=2222,
                accelerator_type=AcceleratorType.NPU,
                device_uuid="npu-0",
                address=addr1,
            ),
        )
        spec = ConnectionSpec(
            name=f"ascend_ipc_{port}",
            peers=peers,
            master_addr="127.0.0.1",
            master_port=port,
        )

        # Spans 4 chunks of 4 KB + small mixed dtypes + 0-byte + non-contiguous tensor.
        tensors_step1 = [
            torch.empty((0, 2), dtype=torch.float32),
            torch.tensor([True, False, True], dtype=torch.bool),
            torch.arange(3500, dtype=torch.float32),
            torch.arange(60, dtype=torch.float32).view(5, 12).t(),
        ]
        tensors_step2 = [
            torch.arange(1800, dtype=torch.int64) * 3,
            torch.linspace(-1.0, 1.0, 512, dtype=torch.bfloat16),
        ]
        conns: dict[int, Connection] = {}
        rx_steps: list[list[torch.Tensor]] = []
        errs: list[BaseException] = []

        def _worker(rank: int) -> None:
            c = Connection(
                spec,
                rank=rank,
                store=pair_stores[rank],
                start_work_queues=False,
                local_device=torch.device("cpu"),
            )
            conns[rank] = c
            try:
                if rank == 0:
                    c._send_accel_list(
                        tensors_step1,
                        comm_id=0,
                        same_device_ipc=True,
                        slab_bytes=4096,
                    )
                    c._send_accel_list(
                        tensors_step2,
                        comm_id=1,
                        same_device_ipc=True,
                        slab_bytes=4096,
                    )
                else:
                    specs1 = [(tuple(t.shape), t.dtype) for t in tensors_step1]
                    specs2 = [(tuple(t.shape), t.dtype) for t in tensors_step2]
                    out1, _ = c._recv_accel_list(
                        specs1,
                        torch.device("cpu"),
                        comm_id=0,
                        same_device_ipc=True,
                        slab_bytes=4096,
                    )
                    out2 = [torch.empty_like(t) for t in tensors_step2]
                    c._recv_accel_list(
                        specs2,
                        torch.device("cpu"),
                        comm_id=1,
                        same_device_ipc=True,
                        out_tensors=out2,
                        slab_bytes=4096,
                    )
                    rx_steps.extend([out1, out2])
            except BaseException as exc:
                errs.append(exc)

        t0 = threading.Thread(target=_worker, args=(0,))
        t1 = threading.Thread(target=_worker, args=(1,))
        t0.start()
        t1.start()
        t0.join(timeout=20)
        t1.join(timeout=20)
        try:
            assert not errs, f"Ascend IPC transfer failed: {errs!r}"
            assert len(rx_steps) == 2
            for exp_list, got_list in zip((tensors_step1, tensors_step2), rx_steps):
                assert len(got_list) == len(exp_list)
                for exp, got in zip(exp_list, got_list):
                    assert got.dtype == exp.dtype and got.shape == exp.shape
                    assert torch.equal(got, exp)
            assert conns[0]._get_ready_transport().supports_native_tensor_ipc is False
            assert (
                conns[0]
                ._get_ready_transport()
                .preferred_slab_bytes(
                    torch.device("privateuseone:0"), same_device_ipc=True
                )
                == 4096
            )
            assert (
                conns[0]._get_ready_transport().device_ipc_slab_disabled
                is expect_disabled
            )
            assert (
                conns[1]._get_ready_transport().device_ipc_slab_disabled
                is expect_disabled
            )
            if not expect_disabled:
                malloc_count = sum(1 for ev, _ in fake_lib.events if ev == "malloc")
                import_count = sum(1 for ev, _ in fake_lib.events if ev == "import")
                assert malloc_count == 2 and import_count == 2
        finally:
            for close_rank in (1, 0):
                if close_rank in conns:
                    ct = threading.Thread(target=conns[close_rank].close)
                    ct.start()
                    ct.join(timeout=10)
        assert len(fake_lib.allocs) == 0, (
            f"Leaked device IPC slabs after close: {fake_lib.allocs}"
        )
        assert len(fake_lib.imported) == 0


def test_ascend_ipc_p2p_slab_roundtrip_and_fallback(monkeypatch):
    """Persistent double-buffered Ascend IPC slabs round-trip cleanly and fall back on import rejection."""
    from rlinf.scheduler import ConnectionSpec, PeerSpec
    from rlinf.scheduler.hardware import AcceleratorType, AcceleratorUtil
    from rlinf.scheduler.transport import Transport

    _run_ascend_ipc_pair(
        monkeypatch, _FakeAscendCLLib(fail_import=False), expect_disabled=False
    )
    _run_ascend_ipc_pair(
        monkeypatch,
        _FakeAscendCLLib(fail_import=False),
        expect_disabled=False,
        native_ipc=True,
    )
    _run_ascend_ipc_pair(
        monkeypatch, _FakeAscendCLLib(fail_import=True), expect_disabled=True
    )

    # Native per-tensor IPC remains the fallback when no DeviceIpcRuntime is available.
    fallback_spec = ConnectionSpec(
        name="native_ipc_fallback_probe",
        peers=(
            PeerSpec(
                rank=0,
                name="np0",
                ip="127.0.0.1",
                accelerator_type=AcceleratorType.NPU,
            ),
            PeerSpec(
                rank=1,
                name="np1",
                ip="127.0.0.1",
                accelerator_type=AcceleratorType.NPU,
            ),
        ),
        master_addr="127.0.0.1",
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            AcceleratorUtil, "get_device_ipc_runtime", staticmethod(lambda _t: None)
        )
        mp.setattr(
            AcceleratorUtil, "supports_tensor_ipc", staticmethod(lambda _t: True)
        )
        assert (
            Transport(
                rank=0, num_channels=1, spec=fallback_spec
            ).supports_native_tensor_ipc
            is True
        )


def _make_npu_pair_spec(prefix: str, port: int, pids: tuple[int, int]) -> Any:
    from rlinf.scheduler import ConnectionSpec, PeerSpec, WorkerAddress
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.scheduler.transport.cpu_plane import SocketStreamIO

    host_id = SocketStreamIO.get_host_id()
    a0, a1 = WorkerAddress(prefix, 0), WorkerAddress(prefix, 1)
    return ConnectionSpec(
        name=f"{prefix.lower()}_{port}",
        peers=(
            PeerSpec(
                rank=0,
                name=a0.get_name(),
                ip="127.0.0.1",
                host_id=host_id,
                pid=pids[0],
                accelerator_type=AcceleratorType.NPU,
                device_uuid="npu-0",
                address=a0,
            ),
            PeerSpec(
                rank=1,
                name=a1.get_name(),
                ip="127.0.0.1",
                host_id=host_id,
                pid=pids[1],
                accelerator_type=AcceleratorType.NPU,
                device_uuid="npu-0",
                address=a1,
            ),
        ),
        master_addr="127.0.0.1",
        master_port=port,
    )


def test_ascend_ipc_per_lane_oom_fallback_isolation(monkeypatch):
    """OOM on one Ascend IPC lane falls back only that lane while keeping established lane slabs active."""
    import threading

    from rlinf.scheduler import Connection
    from rlinf.scheduler.hardware import AcceleratorUtil
    from rlinf.scheduler.hardware.accelerators.ascend_npu import AscendIpcRuntime
    from rlinf.scheduler.transport import Transport

    oom_lib = _FakeAscendCLLib(max_allocs=2)
    oom_rt = AscendIpcRuntime(
        oom_lib,
        stream_provider=lambda _d: 1,
        device_setter=oom_lib.set_device,
    )
    with monkeypatch.context() as mp:
        mp.setattr(Transport, "DEVICE_IPC_SLAB_BYTES", 4096)
        mp.setattr(
            AcceleratorUtil, "get_device_ipc_runtime", staticmethod(lambda _t: oom_rt)
        )
        mp.setattr(
            AcceleratorUtil, "supports_tensor_ipc", staticmethod(lambda _t: False)
        )
        oom_port, oom_stores = _make_tcp_stores(2, timeout_s=20)
        oom_spec = _make_npu_pair_spec("AscendOom", oom_port, (5111, 5222))
        oom_fwd1 = [torch.arange(2048, dtype=torch.float32)]
        oom_rev = [torch.arange(2048, dtype=torch.float32) + 7.0]
        oom_fwd2 = [torch.arange(2048, dtype=torch.float32) + 19.0]
        oom_conns: dict[int, Connection] = {}
        oom_rx: dict[str, list[torch.Tensor]] = {}
        oom_errs: list[BaseException] = []

        def _oom_worker(rank: int) -> None:
            c = Connection(
                oom_spec,
                rank=rank,
                store=oom_stores[rank],
                start_work_queues=False,
                local_device=torch.device("cpu"),
            )
            oom_conns[rank] = c
            try:
                spec_one = [((2048,), torch.float32)]
                if rank == 0:
                    c._send_accel_list(
                        oom_fwd1, comm_id=0, same_device_ipc=True, slab_bytes=4096
                    )
                    out_rev, _ = c._recv_accel_list(
                        spec_one,
                        torch.device("cpu"),
                        comm_id=0,
                        same_device_ipc=True,
                        slab_bytes=4096,
                    )
                    oom_rx["rev"] = out_rev
                    c._send_accel_list(
                        oom_fwd2, comm_id=0, same_device_ipc=True, slab_bytes=4096
                    )
                else:
                    out_fwd1, _ = c._recv_accel_list(
                        spec_one,
                        torch.device("cpu"),
                        comm_id=0,
                        same_device_ipc=True,
                        slab_bytes=4096,
                    )
                    oom_rx["fwd1"] = out_fwd1
                    c._send_accel_list(
                        oom_rev, comm_id=0, same_device_ipc=True, slab_bytes=4096
                    )
                    out_fwd2, _ = c._recv_accel_list(
                        spec_one,
                        torch.device("cpu"),
                        comm_id=0,
                        same_device_ipc=True,
                        slab_bytes=4096,
                    )
                    oom_rx["fwd2"] = out_fwd2
            except BaseException as exc:
                oom_errs.append(exc)

        ot0 = threading.Thread(target=_oom_worker, args=(0,))
        ot1 = threading.Thread(target=_oom_worker, args=(1,))
        ot0.start()
        ot1.start()
        ot0.join(timeout=20)
        ot1.join(timeout=20)
        try:
            assert not oom_errs, f"Per-lane OOM fallback failed: {oom_errs!r}"
            assert torch.equal(oom_rx["fwd1"][0], oom_fwd1[0])
            assert torch.equal(oom_rx["rev"][0], oom_rev[0])
            assert torch.equal(oom_rx["fwd2"][0], oom_fwd2[0])
            tr0 = oom_conns[0]._get_ready_transport()
            tr1 = oom_conns[1]._get_ready_transport()
            # Forward lane stayed active (reusing its 2 slabs) while reverse lane cached None.
            assert tr0._device_ipc_sessions[("p2p_tx", 0, 0)] is not None
            assert tr0._device_ipc_sessions[("p2p_rx", 0, 0)] is None
            assert tr1._device_ipc_sessions[("p2p_rx", 0, 0)] is not None
            assert tr1._device_ipc_sessions[("p2p_tx", 0, 0)] is None
            assert not tr0.device_ipc_slab_disabled
            assert not tr1.device_ipc_slab_disabled
            assert sum(1 for ev, _ in oom_lib.events if ev == "malloc") == 2
        finally:
            for close_rank in (1, 0):
                if close_rank in oom_conns:
                    oom_conns[close_rank].close()
        assert len(oom_lib.allocs) == 0
        assert len(oom_lib.imported) == 0


def test_ascend_ipc_mid_handshake_disconnect_releases_slabs(monkeypatch):
    """Peer disconnect mid-handshake releases exported Ascend IPC slabs immediately without leaking HBM."""
    import contextlib
    import threading

    from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec, WorkerAddress
    from rlinf.scheduler.hardware import AcceleratorType, AcceleratorUtil
    from rlinf.scheduler.hardware.accelerators.ascend_npu import AscendIpcRuntime
    from rlinf.scheduler.transport import Transport
    from rlinf.scheduler.transport.cpu_plane import SocketStreamIO

    drop_conns: dict[int, Connection] = {}
    drop_lib = _FakeAscendCLLib(fail_import=True)

    def _drop_rx_on_import() -> None:
        rx_c = drop_conns.get(1)
        if rx_c is not None:
            rx_c.close()

    drop_lib.on_import = _drop_rx_on_import
    drop_rt = AscendIpcRuntime(
        drop_lib,
        stream_provider=lambda _d: 1,
        device_setter=drop_lib.set_device,
    )
    with monkeypatch.context() as mp:
        mp.setattr(Transport, "DEVICE_IPC_SLAB_BYTES", 4096)
        mp.setattr(
            AcceleratorUtil, "get_device_ipc_runtime", staticmethod(lambda _t: drop_rt)
        )
        mp.setattr(
            AcceleratorUtil, "supports_tensor_ipc", staticmethod(lambda _t: False)
        )
        drop_port, drop_stores = _make_tcp_stores(2, timeout_s=20)

        host_id = SocketStreamIO.get_host_id()
        da0 = WorkerAddress("AscendDrop", 0)
        da1 = WorkerAddress("AscendDrop", 1)
        drop_spec = ConnectionSpec(
            name=f"ascend_drop_{drop_port}",
            peers=(
                PeerSpec(
                    rank=0,
                    name=da0.get_name(),
                    ip="127.0.0.1",
                    host_id=host_id,
                    pid=3111,
                    accelerator_type=AcceleratorType.NPU,
                    device_uuid="npu-0",
                    address=da0,
                ),
                PeerSpec(
                    rank=1,
                    name=da1.get_name(),
                    ip="127.0.0.1",
                    host_id=host_id,
                    pid=3222,
                    accelerator_type=AcceleratorType.NPU,
                    device_uuid="npu-0",
                    address=da1,
                ),
            ),
            master_addr="127.0.0.1",
            master_port=drop_port,
        )
        drop_tx_err: list[BaseException] = []
        tx_allocs_before_close: list[int] = []

        def _drop_worker(rank: int) -> None:
            c = Connection(
                drop_spec,
                rank=rank,
                store=drop_stores[rank],
                start_work_queues=False,
                local_device=torch.device("cpu"),
            )
            drop_conns[rank] = c
            try:
                if rank == 0:
                    try:
                        c._send_accel_list(
                            [torch.arange(2048, dtype=torch.float32)],
                            comm_id=0,
                            same_device_ipc=True,
                            slab_bytes=4096,
                        )
                    except BaseException as exc:
                        drop_tx_err.append(exc)
                    tx_allocs_before_close.append(len(drop_lib.allocs))
                else:
                    with contextlib.suppress(BaseException):
                        c._recv_accel_list(
                            [((2048,), torch.float32)],
                            torch.device("cpu"),
                            comm_id=0,
                            same_device_ipc=True,
                            slab_bytes=4096,
                        )
            finally:
                c.close()

        dt0 = threading.Thread(target=_drop_worker, args=(0,))
        dt1 = threading.Thread(target=_drop_worker, args=(1,))
        dt0.start()
        dt1.start()
        dt0.join(timeout=20)
        dt1.join(timeout=20)
    assert len(drop_tx_err) == 1
    assert tx_allocs_before_close == [0], (
        f"Exported device IPC slabs leaked on peer drop: {tx_allocs_before_close}"
    )
    assert len(drop_lib.allocs) == 0


def test_ascend_ipc_shutdown_registration_and_vendor_reducer_remap(monkeypatch):
    """Registering a slab session on a shutdown Transport closes it; vendor reducers remap device index."""
    from rlinf.scheduler import ConnectionSpec, PeerSpec
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.scheduler.hardware.accelerators.ascend_npu import AscendIpcRuntime
    from rlinf.scheduler.transport import Transport
    from rlinf.scheduler.transport.slab import DeviceIpcSlabSession
    from rlinf.scheduler.transport.transport import TransportError

    race_lib = _FakeAscendCLLib()
    race_rt = AscendIpcRuntime(
        race_lib,
        stream_provider=lambda _d: 1,
        device_setter=race_lib.set_device,
    )
    race_spec = ConnectionSpec(
        name="ascend_race_close",
        peers=(
            PeerSpec(
                rank=0,
                name="r0",
                ip="127.0.0.1",
                accelerator_type=AcceleratorType.NPU,
            ),
            PeerSpec(
                rank=1,
                name="r1",
                ip="127.0.0.1",
                accelerator_type=AcceleratorType.NPU,
            ),
        ),
        master_addr="127.0.0.1",
    )
    race_tr = Transport(rank=0, num_channels=1, spec=race_spec)
    race_tr.shutdown()
    orphan_session = DeviceIpcSlabSession.create_tx(
        runtime=race_rt,
        device=torch.device("cpu"),
        slab_bytes=4096,
        peer_pid=None,
    )
    assert len(race_lib.allocs) == 2
    with pytest.raises(TransportError):
        race_tr._register_device_ipc_session(("p2p", 0, 0), orphan_session)
    assert len(race_lib.allocs) == 0
    assert len(race_tr._device_ipc_sessions) == 0

    # 3. Vendor IPC reducer tuple (e.g. torch_npu rebuild_npu_tensor) remaps sender's
    #    storage_device / device argument to receiver's local device index.
    from rlinf.scheduler.transport.accel_plane import AccelPlane

    seen_devices: list[Any] = []

    def _fake_rebuild_npu_int(
        tensor_cls,
        tensor_size,
        tensor_stride,
        tensor_offset,
        storage_cls,
        dtype,
        storage_device,
        storage_handle,
    ):
        del (
            tensor_cls,
            tensor_stride,
            tensor_offset,
            storage_cls,
            storage_handle,
        )
        seen_devices.append(storage_device)
        return torch.ones(tensor_size, dtype=dtype)

    def _fake_rebuild_vendor_dev(tensor_size, dtype, device, handle):
        del handle
        seen_devices.append(device)
        return torch.full(tensor_size, 2.0, dtype=dtype)

    # Out-of-tree backends (torch_musa, torch_npu) rename PrivateUse1, so derive
    # expected string/device representations from the active runtime device type.
    dev_zero = torch.device("privateuseone:0")
    dev_int = torch.device("privateuseone:2")
    dev_obj = torch.device("privateuseone:3")
    dev_str = torch.device("privateuseone:1")
    with monkeypatch.context() as mp:
        mp.setattr(AccelPlane, "set_current_device", classmethod(lambda cls, _d: None))
        with AccelPlane.open_ipc_tensor(
            (
                _fake_rebuild_npu_int,
                (torch.Tensor, (4,), (1,), 0, object, torch.float32, 0, b"handle"),
            ),
            dev_int,
        ) as t_int:
            assert torch.equal(t_int, torch.ones(4, dtype=torch.float32))
        with AccelPlane.open_ipc_tensor(
            (
                _fake_rebuild_vendor_dev,
                ((3,), torch.float32, dev_zero, b"h2"),
            ),
            dev_obj,
        ) as t_dev:
            assert torch.equal(t_dev, torch.full((3,), 2.0, dtype=torch.float32))
        with AccelPlane.open_ipc_tensor(
            (
                _fake_rebuild_vendor_dev,
                ((2,), torch.float32, str(dev_zero), b"h3"),
            ),
            dev_str,
        ) as t_str:
            assert torch.equal(t_str, torch.full((2,), 2.0, dtype=torch.float32))

    assert seen_devices == [2, dev_obj, str(dev_str)]


def test_open_ipc_tensor_syncs_stream_before_release(monkeypatch):
    """AccelPlane.open_ipc_tensor synchronizes the accelerator stream before releasing the handle."""
    from rlinf.scheduler.transport.accel_plane import AccelPlane

    if torch.cuda.is_available():
        import weakref

        dev_cuda = torch.device("cuda:0")
        events_order: list[str] = []
        orig_sync = AccelPlane.sync_current_stream

        def _tracked_sync(cls, device):
            events_order.append("sync")
            orig_sync(device)

        def _make_cuda_remote(_tag: str) -> torch.Tensor:
            t = torch.ones(16, dtype=torch.float32, device=dev_cuda)
            weakref.finalize(t, events_order.append, "release")
            return t

        with monkeypatch.context() as mp:
            mp.setattr(AccelPlane, "sync_current_stream", classmethod(_tracked_sync))
            with AccelPlane.open_ipc_tensor((_make_cuda_remote, ("ok",)), dev_cuda):
                pass
            assert events_order == ["sync", "release"]

            events_order.clear()
            with pytest.raises(ValueError, match="unpack failed"):
                with AccelPlane.open_ipc_tensor(
                    (_make_cuda_remote, ("err",)), dev_cuda
                ):
                    raise ValueError("unpack failed")
            assert events_order == ["sync", "release"]


def test_same_device_ipc_cpu_bounce_preserves_sync_ack(monkeypatch):
    """same_device_ipc CPU-bounce fallback preserves delivery sync_ack on <256 KB inline payloads."""
    import threading

    from rlinf.scheduler import Connection
    from rlinf.scheduler.hardware import AcceleratorUtil
    from rlinf.scheduler.transport.cpu_plane import CPUTensorChannel

    seen_sync_acks: list[bool] = []
    orig_send_stream = CPUTensorChannel.send_stream

    def _spy_send_stream(self, *args, **kwargs):
        seen_sync_acks.append(bool(kwargs.get("sync_ack", False)))
        return orig_send_stream(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(
            AcceleratorUtil, "get_device_ipc_runtime", staticmethod(lambda _t: None)
        )
        mp.setattr(
            AcceleratorUtil, "supports_tensor_ipc", staticmethod(lambda _t: False)
        )
        mp.setattr(CPUTensorChannel, "send_stream", _spy_send_stream)
        ack_port, ack_stores = _make_tcp_stores(2, timeout_s=20)
        ack_spec = _make_npu_pair_spec("BounceAck", ack_port, (4111, 4222))
        small_t = torch.arange(4096, dtype=torch.float32)  # 16 KB (< 256 KB inline)
        ack_rx: list[torch.Tensor] = []
        ack_errs: list[BaseException] = []

        def _ack_worker(rank: int) -> None:
            c = Connection(
                ack_spec,
                rank=rank,
                store=ack_stores[rank],
                start_work_queues=False,
                local_device=torch.device("cpu"),
            )
            c._require_delivery_ack = True
            try:
                if rank == 0:
                    c._send_accel_list([small_t], comm_id=0, same_device_ipc=True)
                else:
                    out, _ = c._recv_accel_list(
                        [(tuple(small_t.shape), small_t.dtype)],
                        torch.device("cpu"),
                        comm_id=0,
                        same_device_ipc=True,
                    )
                    ack_rx.extend(out)
            except BaseException as exc:
                ack_errs.append(exc)
            finally:
                c.close()

        at0 = threading.Thread(target=_ack_worker, args=(0,))
        at1 = threading.Thread(target=_ack_worker, args=(1,))
        at0.start()
        at1.start()
        at0.join(timeout=20)
        at1.join(timeout=20)
    assert not ack_errs, f"same_device_ipc bounce sync_ack check failed: {ack_errs!r}"
    assert seen_sync_acks == [True]
    assert len(ack_rx) == 1 and torch.equal(ack_rx[0], small_t)


def test_non_ccl_sync_broadcast_and_dma_fault_propagation(monkeypatch):
    """Sync non-CCL broadcast returns dst and final-chunk DMA sync faults propagate as TransportError."""
    import threading
    from datetime import timedelta

    from rlinf.scheduler import ConnectionSpec, PeerSpec
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.scheduler.transport import Transport, TransportError
    from rlinf.scheduler.transport.accel_plane import AccelPlane
    from rlinf.scheduler.transport.cpu_plane import SocketStreamIO

    if torch.cuda.is_available():
        bcast_port, bcast_stores = _make_tcp_stores(2, timeout_s=20)

        host_id = SocketStreamIO.get_host_id()
        bcast_spec = ConnectionSpec(
            name=f"sync_bcast_dma_{bcast_port}",
            peers=(
                PeerSpec(
                    rank=0,
                    name="b0",
                    ip="127.0.0.1",
                    host_id=host_id,
                    pid=5111,
                    accelerator_type=AcceleratorType.INTEL_GPU,
                ),
                PeerSpec(
                    rank=1,
                    name="b1",
                    ip="127.0.0.1",
                    host_id=host_id,
                    pid=5222,
                    accelerator_type=AcceleratorType.INTEL_GPU,
                ),
            ),
            master_addr="127.0.0.1",
            master_port=bcast_port,
        )
        cuda_dev = torch.device("cuda:0")
        cuda_src = torch.arange(1024, dtype=torch.float32, device=cuda_dev) + 2.0
        bcast_got: list[tuple[torch.Tensor, torch.Tensor]] = []
        dma_fault_err: list[BaseException] = []
        sync_bcast_errs: list[BaseException] = []

        class _FailingSyncEvent:
            def record(self, stream=None) -> None:
                del stream

            def synchronize(self) -> None:
                raise RuntimeError("injected final-chunk DMA sync fault")

        orig_create_event = AccelPlane.create_event

        def _rx_failing_create_event(cls, dev):
            if threading.current_thread().name == "rx-dma-fault":
                return _FailingSyncEvent()
            return orig_create_event(dev)

        def _bcast_dma_worker(rank: int) -> None:
            torch.cuda.set_device(0)
            tr = Transport(rank=rank, num_channels=1, spec=bcast_spec)
            tr.init(store=bcast_stores[rank], timeout=timedelta(seconds=20))
            try:
                # 5a. Sync Transport.broadcast on _no_accel_ccl synchronizes and returns dst.
                if rank == 0:
                    tr.broadcast(cuda_src, "cuda", channel_id=0, src=0, async_op=False)
                else:
                    dst = torch.empty_like(cuda_src)
                    _, returned = tr.broadcast(
                        dst, "cuda", channel_id=0, src=0, async_op=False
                    )
                    bcast_got.append((dst, returned))

                # 5b. Final-chunk DMA event sync error on _recv_accel_via_cpu_bounce propagates.
                if rank == 0:
                    tr.send_accel_tensor(cuda_src, channel_id=0, same_device_ipc=False)
                else:
                    dst2 = torch.empty_like(cuda_src)
                    try:
                        tr.recv_accel_tensor_into(
                            dst2, channel_id=0, same_device_ipc=False
                        )
                    except BaseException as exc:
                        dma_fault_err.append(exc)
            except BaseException as exc:
                sync_bcast_errs.append(exc)
            finally:
                tr.shutdown()

        with monkeypatch.context() as mp:
            mp.setattr(
                AccelPlane, "create_event", classmethod(_rx_failing_create_event)
            )
            bt0 = threading.Thread(target=_bcast_dma_worker, args=(0,), name="tx-dma")
            bt1 = threading.Thread(
                target=_bcast_dma_worker, args=(1,), name="rx-dma-fault"
            )
            bt0.start()
            bt1.start()
            bt0.join(timeout=20)
            bt1.join(timeout=20)
        assert not sync_bcast_errs, (
            f"Non-CCL sync broadcast failed: {sync_bcast_errs!r}"
        )
        assert len(bcast_got) == 1
        dst_b, ret_b = bcast_got[0]
        assert ret_b is dst_b and torch.equal(dst_b, cuda_src)
        assert len(dma_fault_err) == 1 and isinstance(dma_fault_err[0], TransportError)
        assert "injected final-chunk DMA sync fault" in str(dma_fault_err[0])


def _local_conn_echo_worker(conn: Any) -> None:
    """Spawned child worker for LocalConnection cross-process tests."""
    import time

    import numpy as np

    try:
        while True:
            try:
                cmd, payload = conn.recv()
            except EOFError:
                break
            if cmd == "stop":
                conn.send(("ok", None))
                break
            if cmd == "echo":
                conn.send(("ok", payload))
            elif cmd == "make_large":
                nbytes, fill = payload
                arr = np.full((nbytes,), fill, dtype=np.uint8)
                conn.send(("ok", {"arr": arr, "fill": fill}))
            elif cmd == "make_mixed_gpu":
                import torch as _t

                fill = int(payload)
                gpu_t = _t.full((128, 128, 3), fill, dtype=_t.uint8, device="cuda:0")
                gpu_f = _t.full((16, 4), float(fill), dtype=_t.float32, device="cuda:0")
                gpu_b = _t.tensor([True, False, True], dtype=_t.bool, device="cuda:0")
                gpu_empty = _t.empty((0, 3), dtype=_t.int64, device="cuda:0")
                cpu_a = np.full((128, 128, 6), fill, dtype=np.uint8)
                conn.send(
                    (
                        "ok",
                        {
                            "gpu": gpu_t,
                            "gpu_f": gpu_f,
                            "gpu_b": gpu_b,
                            "gpu_empty": gpu_empty,
                            "cpu": cpu_a,
                            "tag": f"step-{fill}",
                        },
                    )
                )
            elif cmd == "sleep":
                time.sleep(float(payload))
                conn.send(("ok", "awake"))
    finally:
        conn.close()


class _LocalConnListSub(list):
    pass


class _LocalConnNamedTuple(NamedTuple):
    x: Any


@dataclass
class _LocalConnExtraAttrBox:
    tag: str


def test_local_connection_pair_shm_growth_accel_ipc_and_dead_peer_cleanup(tmp_path):
    """LocalConnection / Connection.pair covers SHM growth, buffer isolation, SIGKILL cleanup, CUDA IPC, and zero-torch standalone."""
    import multiprocessing as mp
    import signal
    import threading
    import time
    from pathlib import Path

    from rlinf.scheduler import Connection, LocalConnection

    ctx = mp.get_context("spawn")

    # 1. Connection.pair() delegates to LocalConnection.pair(); test inline,
    #    closures, tuples, SHM offload + pool growth, and multi-step buffer safety.
    p_conn, c_conn = Connection.pair()
    assert isinstance(p_conn, LocalConnection) and isinstance(c_conn, LocalConnection)
    proc = ctx.Process(target=_local_conn_echo_worker, args=(c_conn,))
    proc.start()
    c_conn.close()
    try:
        # Inline small payload + tuple/list/closure fidelity.
        # Allow generous first-message wait for cold spawned worker import (e.g. aarch64 Ascend).
        p_conn.send(("echo", (1, [2, 3], {"fn": lambda x: x + 7})))
        assert p_conn.poll(timeout=30.0)
        tag, rep = p_conn.recv(timeout=30.0)
        assert tag == "ok" and type(rep) is tuple and rep[0] == 1 and rep[1] == [2, 3]
        assert rep[2]["fn"](5) == 12

        # Pre-send serialization error leaves the connection aligned.
        with pytest.raises(TypeError):
            p_conn.send(("echo", threading.Lock()))
        p_conn.send(("echo", "still-aligned"))
        assert p_conn.recv(timeout=5.0) == ("ok", "still-aligned")

        # Multi-step SHM retention (no aliasing across recycled buffers) + pool growth
        # (256 KiB -> 3 MiB exceeds initial 2 MiB pool and replaces it cleanly).
        held = []
        for idx, sz in enumerate((256 * 1024, 300 * 1024, 3 * 1024 * 1024)):
            p_conn.send(("make_large", (sz, idx + 11)))
            assert LocalConnection.wait([p_conn], timeout=15.0) == [p_conn]
            tag, res = p_conn.recv(timeout=15.0)
            assert tag == "ok" and res["fill"] == idx + 11
            held.append((sz, idx + 11, res["arr"]))
        for sz, fill, arr in held:
            assert arr.shape == (sz,) and int(arr[0]) == fill and int(arr[-1]) == fill
        held.clear()

        # Timeout leaves connection intact when waiting on a slow worker.
        p_conn.send(("sleep", 0.3))
        assert LocalConnection.wait([p_conn], timeout=0.05) == []
        assert p_conn.recv(timeout=5.0) == ("ok", "awake")

        # Cross-process CUDA IPC + sibling CPU SHM when a GPU is available.
        if torch.cuda.is_available():
            p_conn.send(("make_mixed_gpu", 42))
            tag, gpu_res = p_conn.recv(timeout=10.0)
            assert tag == "ok" and gpu_res["tag"] == "step-42"
            assert gpu_res["gpu"].device.type == "cuda"
            assert int(gpu_res["gpu"][0, 0, 0].item()) == 42
            assert gpu_res["gpu_f"].device.type == "cuda"
            assert float(gpu_res["gpu_f"][-1, -1].item()) == pytest.approx(42.0)
            assert gpu_res["gpu_b"].device.type == "cuda"
            assert gpu_res["gpu_b"].tolist() == [True, False, True]
            assert gpu_res["gpu_empty"].device.type == "cuda"
            assert gpu_res["gpu_empty"].shape == (0, 3)
            assert int(gpu_res["cpu"][0, 0, 0]) == 42
            saved_gpu = gpu_res["gpu"]
        else:
            saved_gpu = None

        p_conn.send(("stop", None))
        assert p_conn.recv(timeout=10.0) == ("ok", None)
    finally:
        p_conn.close()
        proc.join(timeout=15.0)
    assert proc.exitcode == 0
    if saved_gpu is not None:
        # Receiver-owned GPU tensor remains valid after child process exits.
        assert int(saved_gpu[-1, -1, -1].item()) == 42

    # 2. SIGKILL dead-peer cleanup reaps orphaned child /dev/shm segment.
    p_kill, c_kill = LocalConnection.pair()
    kill_proc = ctx.Process(target=_local_conn_echo_worker, args=(c_kill,))
    kill_proc.start()
    c_kill.close()
    try:
        p_kill.send(("make_large", (256 * 1024, 5)))
        tag, res = p_kill.recv(timeout=30.0)
        assert tag == "ok" and int(res["arr"][0]) == 5
        peer_pool_name = p_kill._peer_pool_name
        assert peer_pool_name is not None
        assert Path(f"/dev/shm/{peer_pool_name}").exists()
        os.kill(kill_proc.pid, signal.SIGKILL)
        kill_proc.join(timeout=10.0)
        assert kill_proc.exitcode == -signal.SIGKILL
        # Orphaned segment still exists until supervising end cleans up with peer_dead=True.
        assert Path(f"/dev/shm/{peer_pool_name}").exists()
        p_kill.close(peer_dead=True)
        assert not Path(f"/dev/shm/{peer_pool_name}").exists()
    finally:
        p_kill.close(peer_dead=True)
        if kill_proc.is_alive():
            kill_proc.kill()
            kill_proc.join(timeout=2.0)

    # 3. Zero-torch / zero-ray standalone check for LocalConnection SHM round-trip.
    standalone_script = tmp_path / "local_conn_no_torch.py"
    standalone_script.write_text(
        "\n".join(
            [
                "import multiprocessing as mp, sys, numpy as np",
                "from rlinf.scheduler.connection import LocalConnection",
                "assert 'torch' not in sys.modules and 'ray' not in sys.modules",
                "def child(c):",
                "    arr = c.recv()",
                "    c.send(arr + 1)",
                "    c.close()",
                "if __name__ == '__main__':",
                "    p, c = LocalConnection.pair()",
                "    proc = mp.get_context('spawn').Process(target=child, args=(c,))",
                "    proc.start(); c.close()",
                "    src = np.arange(64 * 1024, dtype=np.int32)",
                "    p.send(src)",
                "    dst = p.recv()",
                "    p.close(); proc.join(timeout=15)",
                "    assert proc.exitcode == 0 and np.array_equal(dst, src + 1)",
                "    assert 'torch' not in sys.modules and 'ray' not in sys.modules",
                "    print('LOCAL_CONN_NO_TORCH_OK')",
            ]
        ),
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parents[2]
    res_sub = subprocess.run(
        [sys.executable, str(standalone_script)],
        cwd=str(repo_root),
        env={**os.environ, "PYTHONPATH": str(repo_root)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res_sub.returncode == 0, f"stdout={res_sub.stdout}\nstderr={res_sub.stderr}"
    assert "LOCAL_CONN_NO_TORCH_OK" in res_sub.stdout

    # 4. Full-duplex concurrent/pipelined SHM sends, timeout semantics, and
    #    container-subclass accelerator tensor preservation.
    a, b = LocalConnection.pair()
    try:
        # Non-positive timeouts rejected on send/recv (poll/wait allow timeout=0.0).
        with pytest.raises(ValueError):
            a.recv(timeout=-0.1)
        with pytest.raises(ValueError):
            a.send("x", timeout=-0.1)
        with pytest.raises(ValueError):
            a.recv(timeout=0.0)
        with pytest.raises(ValueError):
            a.send("x", timeout=0.0)

        # Pipelined peer message sent before large SHM send is buffered, not consumed as ACK.
        b.send("pipelined-hello")
        big_a = np.arange(100 * 1024, dtype=np.uint8)
        recv_big_holder: list[Any] = []

        def _recv_b() -> None:
            recv_big_holder.append(b.recv(timeout=5.0))

        t_b = threading.Thread(target=_recv_b)
        t_b.start()
        a.send(big_a, timeout=5.0)
        t_b.join(timeout=5.0)
        assert not t_b.is_alive()
        assert np.array_equal(recv_big_holder[0], big_a)
        assert a.poll(timeout=0.0) is True
        assert LocalConnection.wait([a], timeout=0.0) == [a]
        assert a.recv(timeout=5.0) == "pipelined-hello"

        # Simultaneous bidirectional large SHM sends complete without deadlock or corruption.
        big_1 = np.full(128 * 1024, 17, dtype=np.uint8)
        big_2 = np.full(128 * 1024, 29, dtype=np.uint8)
        errs: list[BaseException] = []

        def _send_end(conn: LocalConnection, arr: np.ndarray) -> None:
            try:
                conn.send(arr, timeout=5.0)
            except BaseException as exc:  # pragma: no cover - diagnostic
                errs.append(exc)

        t1 = threading.Thread(target=_send_end, args=(a, big_1))
        t2 = threading.Thread(target=_send_end, args=(b, big_2))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not t1.is_alive() and not t2.is_alive() and not errs
        assert np.array_equal(a.recv(timeout=5.0), big_2)
        assert np.array_equal(b.recv(timeout=5.0), big_1)

        # Tight recv timeout that expires during a large SHM copy still sends
        # _ACK_SHM_FRAME without deadlocking a blocking sender, and restores
        # socket timeout cleanly.
        big_shm = np.arange(16 * 1024 * 1024, dtype=np.uint8)
        shm_send_err: list[BaseException] = []

        def _send_blocking_shm() -> None:
            try:
                a.send(big_shm)
            except BaseException as exc:  # pragma: no cover - diagnostic
                shm_send_err.append(exc)

        t_shm = threading.Thread(target=_send_blocking_shm)
        t_shm.start()
        assert b.poll(timeout=5.0) is True
        received_shm = b.recv(timeout=0.0002)
        t_shm.join(timeout=5.0)
        assert not t_shm.is_alive() and not shm_send_err
        assert np.array_equal(received_shm, big_shm)
        assert b._sock is not None and b._sock.gettimeout() is None

        # An exception during SHM attach/copy closes the receiver so a blocking
        # sender waiting in _wait_ack unblocks immediately with EOFError rather
        # than deadlocking or receiving a false-positive completion ACK.
        bad_pool = b"rlinf_missing_shm_pool_ack_test"
        bad_hdr = LocalConnection._HEADER_STRUCT.pack(
            LocalConnection._MODE_SHM,
            LocalConnection._FLAG_PLAIN,
            len(bad_pool),
            64,
            0,
        )
        assert a._sock is not None
        LocalConnection._send_chunks(a._sock, [bad_hdr, bad_pool])
        with pytest.raises(FileNotFoundError):
            b.recv(timeout=5.0)
        assert b.closed
        with pytest.raises(EOFError):
            a._wait_ack(
                a._sock, LocalConnection._ACK_SHM, deadline=time.monotonic() + 2.0
            )
    finally:
        a.close()
        b.close()

    # Outer decode failure on a _FLAG_IPC_ACK frame closes the receiver so a
    # blocking sender waiting in _wait_ack(_ACK_IPC) unblocks with EOFError.
    a_err, b_err = LocalConnection.pair()
    try:
        corrupt_body = b"NOT_RLF1_BODY"
        corrupt_hdr = LocalConnection._HEADER_STRUCT.pack(
            LocalConnection._MODE_INLINE,
            LocalConnection._FLAG_ACCEL | LocalConnection._FLAG_IPC_ACK,
            0,
            len(corrupt_body),
            0,
        )
        assert a_err._sock is not None
        LocalConnection._send_chunks(a_err._sock, [corrupt_hdr, corrupt_body])
        with pytest.raises(ValueError, match="Invalid binary frame magic"):
            b_err.recv(timeout=5.0)
        assert b_err.closed
        with pytest.raises(EOFError):
            a_err._wait_ack(
                a_err._sock, LocalConnection._ACK_IPC, deadline=time.monotonic() + 2.0
            )
    finally:
        a_err.close()
        b_err.close()
    # Dual-ACK frame (_MODE_SHM + _FLAG_IPC_ACK) failing during SHM attach
    # closes the receiver so the sender's _wait_ack unblocks with EOFError.
    a_dual, b_dual = LocalConnection.pair()
    try:
        dual_bad_pool = b"rlinf_missing_shm_pool_dual_ack_test"
        dual_bad_hdr = LocalConnection._HEADER_STRUCT.pack(
            LocalConnection._MODE_SHM,
            LocalConnection._FLAG_ACCEL | LocalConnection._FLAG_IPC_ACK,
            len(dual_bad_pool),
            64,
            0,
        )
        assert a_dual._sock is not None
        LocalConnection._send_chunks(a_dual._sock, [dual_bad_hdr, dual_bad_pool])
        with pytest.raises(FileNotFoundError):
            b_dual.recv(timeout=5.0)
        assert b_dual.closed
        with pytest.raises(EOFError):
            a_dual._wait_ack(
                a_dual._sock, LocalConnection._ACK_SHM, deadline=time.monotonic() + 2.0
            )
    finally:
        a_dual.close()
        b_dual.close()

    a, b = LocalConnection.pair()
    try:
        # BinaryFrameCodec.contains_accelerator_tensor allocates zero cyclic GC objects.
        import gc

        sample_np = ("call", ("step", (np.zeros((4, 4), dtype=np.float32),), {}))
        gc.collect()
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            for _ in range(200):
                assert BinaryFrameCodec.contains_accelerator_tensor(sample_np) is False
            leaked_cycles = gc.collect()
        finally:
            if was_enabled:
                gc.enable()
        assert leaked_cycles == 0

        # Accelerator tensors in container subclasses, sets, OrderedDict attrs,
        # dict keys, and dataclass extra attrs preserve device across LocalConnection.
        if torch.cuda.is_available():
            from collections import OrderedDict

            gpu_v = torch.arange(16, dtype=torch.float32, device="cuda:0")
            box = _LocalConnExtraAttrBox(tag="extra")
            box.extra_gpu = gpu_v  # type: ignore[attr-defined]
            od_extra = OrderedDict([("k", 1)])
            od_extra.gpu_attr = gpu_v  # type: ignore[attr-defined]
            for sample in (
                _LocalConnListSub([gpu_v]),
                _LocalConnNamedTuple(gpu_v),
                {gpu_v},
                {gpu_v: "val"},
                od_extra,
                box,
            ):
                assert BinaryFrameCodec.contains_accelerator_tensor(sample) is True

            # Verify cross-process round-trip preserves CUDA device on subclasses
            # AND never deadlocks the sender when recv timeout expires during unpack.
            p_sub, c_sub = LocalConnection.pair()
            sub_proc = ctx.Process(target=_local_conn_echo_worker, args=(c_sub,))
            sub_proc.start()
            c_sub.close()
            try:
                p_sub.send(
                    (
                        "echo",
                        (
                            _LocalConnListSub([gpu_v]),
                            _LocalConnNamedTuple(gpu_v),
                            {gpu_v},
                            box,
                        ),
                    )
                )
                tag, echoed = p_sub.recv(timeout=10.0)
                assert tag == "ok"
                e_list, e_nt, e_set, e_box = echoed
                assert e_list[0].device.type == "cuda"
                assert e_nt[0].device.type == "cuda"
                assert next(iter(e_set)).device.type == "cuda"
                assert e_box.extra_gpu.device.type == "cuda"

                # Coalesced multi-tensor GPU IPC unpacks into independent storages
                # (small reward tensor must NOT pin the multi-MiB frame slab in VRAM),
                # and empty GPU tensors need no IPC ACK.
                p_sub.send(("make_mixed_gpu", 3))
                tag_blk, gpu_blk = p_sub.recv()
                assert tag_blk == "ok" and gpu_blk["gpu"].device.type == "cuda"
                assert gpu_blk["gpu_f"].untyped_storage().nbytes() == (
                    gpu_blk["gpu_f"].numel() * gpu_blk["gpu_f"].element_size()
                )
                assert p_sub._sock is not None and p_sub._sock.gettimeout() is None

                empty_gpu = torch.empty((0, 4), dtype=torch.float32, device="cuda:0")
                p_sub.send(("echo", empty_gpu), timeout=5.0)
                tag_e, empty_out = p_sub.recv(timeout=5.0)
                assert tag_e == "ok" and empty_out.device.type == "cuda"
                assert tuple(empty_out.shape) == (0, 4)

                # Non-IPC accelerator fallback routes directly via CPU SHM without
                # invoking pack_ipc_tensor or requiring an IPC ACK.
                from rlinf.scheduler.transport.accel_plane import AccelPlane

                orig_supports = AccelPlane.supports_native_ipc
                orig_pack = AccelPlane.pack_ipc_tensor
                pack_called = False

                def _fail_pack(*_a: Any, **_kw: Any) -> Any:
                    nonlocal pack_called
                    pack_called = True
                    raise AssertionError(
                        "pack_ipc_tensor must not run when unsupported"
                    )

                AccelPlane.supports_native_ipc = classmethod(lambda _cls: False)  # type: ignore[assignment]
                AccelPlane.pack_ipc_tensor = classmethod(_fail_pack)  # type: ignore[assignment]
                try:
                    t_big = torch.arange(1024, dtype=torch.float32, device="cuda:0")
                    t_small = torch.tensor([9.5], dtype=torch.float32, device="cuda:0")
                    p_sub.send(("echo", {"big": t_big, "small": t_small}), timeout=5.0)
                    tag_cpu, out_cpu = p_sub.recv(timeout=5.0)
                    assert tag_cpu == "ok" and not pack_called
                    assert out_cpu["big"].device.type == "cuda"
                    assert out_cpu["small"].device.type == "cuda"
                    assert out_cpu["small"].untyped_storage().nbytes() == 4
                    assert torch.equal(out_cpu["big"].cpu(), t_big.cpu())
                finally:
                    AccelPlane.supports_native_ipc = orig_supports  # type: ignore[assignment]
                    AccelPlane.pack_ipc_tensor = orig_pack  # type: ignore[assignment]

                # Tight timeout after header arrival still delivers IPC ACK cleanly.
                p_sub.send(("make_mixed_gpu", 7))
                assert p_sub.poll(timeout=10.0) is True
                tag2, gpu_res2 = p_sub.recv(timeout=0.0005)
                assert tag2 == "ok" and gpu_res2["gpu"].device.type == "cuda"
                assert p_sub._sock is not None and p_sub._sock.gettimeout() is None
                # Worker must not be deadlocked in _wait_ack; follow-up echo succeeds immediately.
                p_sub.send(("echo", "post-tight-ipc"))
                assert p_sub.recv(timeout=5.0) == ("ok", "post-tight-ipc")

                p_sub.send(("stop", None))
                assert p_sub.recv(timeout=5.0) == ("ok", None)
            finally:
                p_sub.close()
                sub_proc.join(timeout=5.0)
            assert sub_proc.exitcode == 0

        # SHMBufferPool.put_chunks rejects non-empty chunks when total_bytes=0,
        # and unlink_name is idempotent without resource_tracker errors.
        tiny_pool = SHMBufferPool.create(4096)
        try:
            with pytest.raises(ValueError, match="total_bytes=0"):
                tiny_pool.put_chunks([b"abc"], total_bytes=0)
            SHMBufferPool.unlink_name("rlinf_nonexistent_shm_segment_idempotent")
            SHMBufferPool.unlink_name("rlinf_nonexistent_shm_segment_idempotent")
        finally:
            tiny_pool.close()
    finally:
        a.close()
        b.close()


def test_codec_bulk_buffer_offload_and_exttype_roundtrip():
    """Unified ExtType + Bulk Buffer handles large bytes/bytearray/memoryview/array and strict_types."""
    import array
    from collections import OrderedDict

    import msgpack

    @dataclass
    class _NestedPart:
        part_id: int
        input_ids: list[int]
        tags: tuple[int, ...]
        seen: set[int]
        meta: OrderedDict

    @dataclass
    class _AgentGroup:
        group_id: int
        parts: list[_NestedPart]
        image_blobs: dict[str, bytes]
        small_blob: bytes
        mutable_buf: bytearray
        small_mutable: bytearray
        mv_buf: memoryview
        arr_i64: array.array
        arr_small: array.array
        literal_marker: dict[str, str]

    big_bytes = bytes(range(256)) * 512  # 128 KiB >= 64 KiB bulk threshold
    big_ba = bytearray(b"A" * (96 * 1024))
    big_mv_backing = bytearray(b"B" * (80 * 1024))
    big_arr = array.array("q", range(12000))  # 96 KiB >= 64 KiB
    small_arr = array.array("i", [1, -2, 3])
    od = OrderedDict([("a", 1), ("b", 2), ("c", 3)])
    od._custom_meta = {"ver": 2}  # type: ignore[attr-defined]

    sample = _AgentGroup(
        group_id=7,
        parts=[
            _NestedPart(
                part_id=i,
                input_ids=list(range(i * 10, i * 10 + 64)),
                tags=(1, 2, 3, 4, 5, i),
                seen={10, 20, 30, 40, 50, i},
                meta=od,
            )
            for i in range(4)
        ],
        image_blobs={"img0": big_bytes, "img1": big_bytes[::-1]},
        small_blob=b"tiny",
        mutable_buf=big_ba,
        small_mutable=bytearray(b"sm"),
        mv_buf=memoryview(big_mv_backing),
        arr_i64=big_arr,
        arr_small=small_arr,
        literal_marker={"__rlf__": "user_value", "ok": "1"},
    )

    for comp in ("none", "lz4"):
        codec = BinaryFrameCodec(compression=comp, min_compress_bytes=4096)
        chunks, total_bytes, owners = codec.encode_chunks(sample)
        assert total_bytes == sum(len(c) for c in chunks)
        # Header (chunks[1]) stays compact while bulk buffers live in chunks[2:]
        # (and compress cleanly under LZ4).
        if comp == "none":
            assert total_bytes > 500_000
        else:
            assert total_bytes < 200_000
        assert len(chunks[1]) < 65_536
        assert len(chunks) >= 7  # prefix + header + >=5 bulk blobs
        owners.clear()

        # Decoding immutable bytes must preserve all types without requiring bytearray(raw).
        frame_bytes = bytes(codec.encode(sample))
        dec = codec.decode(frame_bytes)
        assert isinstance(dec, _AgentGroup)
        assert dec.group_id == 7
        assert len(dec.parts) == 4
        assert dec.parts[2].input_ids == sample.parts[2].input_ids
        assert dec.parts[2].tags == sample.parts[2].tags
        assert dec.parts[2].seen == sample.parts[2].seen
        assert type(dec.parts[2].meta) is OrderedDict
        assert getattr(dec.parts[2].meta, "_custom_meta", None) == {"ver": 2}
        assert dec.image_blobs == sample.image_blobs
        assert dec.small_blob == b"tiny"
        assert isinstance(dec.mutable_buf, bytearray) and dec.mutable_buf == big_ba
        dec.mutable_buf[0] = 99  # must remain writable
        assert isinstance(
            dec.small_mutable, bytearray
        ) and dec.small_mutable == bytearray(b"sm")
        assert dec.mv_buf == bytes(big_mv_backing)
        assert isinstance(dec.arr_i64, array.array) and dec.arr_i64.typecode == "q"
        assert dec.arr_i64 == big_arr
        assert isinstance(dec.arr_small, array.array) and dec.arr_small.typecode == "i"
        assert dec.arr_small == small_arr
        assert dec.literal_marker == {"__rlf__": "user_value", "ok": "1"}

    # RLS1 split_payload_chunks keeps bulk non-tensor buffers in trailing slab
    # chunks (so cpu_tensors stays empty for tensor-free payloads) and routes
    # only torch.Tensor / np.ndarray to cpu_tensors.
    codec = BinaryFrameCodec()
    skel_chunks, cpu_ts, accel_ts, owners = codec.split_payload_chunks(sample)
    assert skel_chunks[0].startswith(b"RLS1")
    assert len(skel_chunks[1]) < 65_536
    assert len(skel_chunks) >= 7  # prefix + header + 5 bulk non-tensor blobs
    assert sum(len(c) for c in skel_chunks) > 500_000
    assert len(cpu_ts) == 0 and len(accel_ts) == 0
    skel = codec._coalesce_chunks_bytes(skel_chunks)
    owners.clear()
    rebuilt = codec.reassemble_payload(skel, cpu_ts, accel_ts)
    assert rebuilt.image_blobs == sample.image_blobs
    assert isinstance(rebuilt.mutable_buf, bytearray) and rebuilt.mutable_buf == big_ba
    assert rebuilt.arr_i64 == big_arr
    assert rebuilt.arr_small == small_arr
    assert rebuilt.literal_marker == {"__rlf__": "user_value", "ok": "1"}

    # Mixed payload: tensors/ndarrays go to cpu_tensors, bulk bytes stay in trailing slab.
    mixed_t = torch.arange(24, dtype=torch.float32)
    mixed_np = np.arange(16, dtype=np.int64)
    m_chunks, m_cpu, m_accel, m_owners = codec.split_payload_chunks(
        {"t": mixed_t, "np": mixed_np, "blob": big_bytes}
    )
    assert len(m_cpu) == 2 and len(m_accel) == 0
    assert len(m_chunks) == 3  # prefix + header + 1 bulk bytes chunk
    m_skel = codec._coalesce_chunks_bytes(m_chunks)
    m_owners.clear()
    m_rebuilt = codec.reassemble_payload(m_skel, m_cpu, m_accel)
    assert torch.equal(m_rebuilt["t"], mixed_t)
    assert np.array_equal(m_rebuilt["np"], mixed_np)
    assert m_rebuilt["blob"] == big_bytes

    # Small bytes stay inline in RLS1 (zero extra slab chunks or cpu_tensor slots).
    small_chunks, small_cpu, small_accel, small_owners = codec.split_payload_chunks(
        {"k": b"short"}
    )
    assert len(small_chunks) == 2 and small_cpu == [] and small_accel == []
    small_skel = codec._coalesce_chunks_bytes(small_chunks)
    small_owners.clear()
    assert codec.reassemble_payload(small_skel, small_cpu, small_accel) == {
        "k": b"short"
    }

    # Decoding immutable bytes containing an uncompressed tensor still yields a writable tensor.
    t_orig = torch.arange(32, dtype=torch.float32)
    t_frame_bytes = bytes(codec.encode({"t": t_orig}))
    t_dec = codec.decode(t_frame_bytes)["t"]
    assert torch.equal(t_dec, t_orig)
    t_dec[0] = -1.0  # must be writable, not read-only bytes view
    assert float(t_dec[0].item()) == -1.0

    # strict_types=True allows large bytes (built-in) via EXT_BYTES, rejects bytearray/array.
    strict_codec = BinaryFrameCodec(strict_types=True)
    strict_frame = bytes(strict_codec.encode({"blob": big_bytes, "n": 42}))
    strict_dec = strict_codec.decode(strict_frame)
    assert strict_dec == {"blob": big_bytes, "n": 42}
    with pytest.raises(TypeError, match="strict_types=True"):
        strict_codec.encode({"ba": big_ba})
    with pytest.raises(TypeError, match="strict_types=True"):
        strict_codec.encode({"arr": big_arr})

    # Unknown ExtType code raises ValueError cleanly.
    bad_hdr = msgpack.packb(msgpack.ExtType(99, b"bad"), use_bin_type=True)
    bad_frame = codec._PREFIX_STRUCT.pack(b"RLF1", len(bad_hdr)) + bad_hdr
    with pytest.raises(ValueError, match="Unknown binary frame extension code"):
        codec.decode(bad_frame)

    # Heterogeneous list (>32 elements starting with ints) containing mismatched
    # numpy/torch shapes round-trips cleanly without triggering __add__ side effects.
    hetero = [0] * 40 + [
        np.zeros(3, dtype=np.float32),
        np.zeros(4, dtype=np.float32),
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(5, dtype=torch.int64),
    ]
    hetero_dec = codec.decode(bytes(codec.encode(hetero)))
    assert hetero_dec[:40] == [0] * 40
    assert np.array_equal(hetero_dec[40], hetero[40])
    assert np.array_equal(hetero_dec[41], hetero[41])
    assert torch.equal(hetero_dec[42], hetero[42])
    assert torch.equal(hetero_dec[43], hetero[43])

    # Zero-byte multi-dim memoryview and non-contiguous memoryview slice round-trip.
    zero_2d_mv = memoryview(np.zeros((0, 4), dtype=np.float32))
    noncontig_mv = memoryview(bytearray(range(100)))[::2]
    mv_dec = codec.decode(bytes(codec.encode({"z": zero_2d_mv, "nc": noncontig_mv})))
    assert mv_dec == {"z": b"", "nc": noncontig_mv.tobytes()}

    # Non-integer slice bounds raise ValueError (never TypeError from string addition).
    bad_slice_hdr = msgpack.packb(
        msgpack.ExtType(
            BinaryFrameCodec._ExtCode.BYTES,
            msgpack.packb(("bad", 4, 4, "none"), use_bin_type=True),
        ),
        use_bin_type=True,
    )
    bad_slice_frame = (
        codec._PREFIX_STRUCT.pack(b"RLF1", len(bad_slice_hdr)) + bad_slice_hdr
    )
    with pytest.raises(ValueError, match="out of bounds"):
        codec.decode(bad_slice_frame)


def test_connection_broadcast_tensor_free_src_rank_returns_original():
    """Real 2-rank Connection.broadcast on src_rank returns original object without reassembling."""
    import threading as _threading

    from rlinf.scheduler.connection.connection import Connection
    from rlinf.scheduler.connection.spec import ConnectionSpec, PeerSpec
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.scheduler.transport import SocketStreamIO

    port, bcast_stores = _make_tcp_stores(2, timeout_s=30)

    host_id = SocketStreamIO.get_host_id()
    spec = ConnectionSpec(
        name=f"test_bcast_tensor_free_{port}",
        master_addr="127.0.0.1",
        master_port=port,
        peers=(
            PeerSpec(
                rank=0,
                name="rank0",
                ip="127.0.0.1",
                host_id=host_id,
                accelerator_type=AcceleratorType.NO_ACCEL,
            ),
            PeerSpec(
                rank=1,
                name="rank1",
                ip="127.0.0.1",
                host_id=host_id,
                accelerator_type=AcceleratorType.NO_ACCEL,
            ),
        ),
    )
    payload = {"ids": [1, 2, 3], "tag": "hello", "blob": b"X" * (96 * 1024)}
    results: dict[int, Any] = {}
    errors: list[BaseException] = []

    def _worker(rank: int) -> None:
        conn = Connection(
            spec,
            rank=rank,
            store=bcast_stores[rank],
            worker_addresses=["rank0", "rank1"],
            start_work_queues=False,
            local_device=None,
        )
        try:
            if rank == 0:
                orig_reassemble = conn._wire_codec.reassemble_payload

                def _fail_if_called(*_args, **_kwargs):
                    raise AssertionError(
                        "src_rank should not reassemble tensor-free broadcast"
                    )

                conn._wire_codec.reassemble_payload = _fail_if_called  # type: ignore[method-assign]
                try:
                    results[rank] = conn.broadcast(payload, src_addr="rank0")
                finally:
                    conn._wire_codec.reassemble_payload = orig_reassemble  # type: ignore[method-assign]
            else:
                results[rank] = conn.broadcast(None, src_addr="rank0")
        except BaseException as exc:
            errors.append(exc)
        finally:
            conn.close()

    t0 = _threading.Thread(target=_worker, args=(0,))
    t1 = _threading.Thread(target=_worker, args=(1,))
    t0.start()
    t1.start()
    t0.join(timeout=30)
    t1.join(timeout=30)
    assert not errors, f"Broadcast worker errors: {errors!r}"
    assert results[0] is payload
    assert results[1] == payload


def test_broadcast_mid_transfer_abort_vs_reassemble_error():
    """Mid-broadcast wire errors abort active parent/child transports; post-wire reassemble errors do not."""
    import threading as _threading

    from rlinf.scheduler.connection.connection import Connection
    from rlinf.scheduler.connection.spec import (
        ConnectionOptions,
        ConnectionSpec,
        PeerSpec,
    )
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.scheduler.transport import SocketStreamIO, TransportError

    host_id = SocketStreamIO.get_host_id()

    # Part 1: 3-rank ring broadcast exercises real child sub-connections reusing parent comm_id,
    # then verifies a mid-broadcast failure on rank 1 aborts both parent and active child transports
    # so rank 2 unblocks promptly instead of hanging on the child wait.
    port3, stores3 = _make_tcp_stores(3, timeout_s=30)
    spec3 = ConnectionSpec(
        name=f"test_ring_bcast_abort_{port3}",
        master_addr="127.0.0.1",
        master_port=port3,
        peers=tuple(
            PeerSpec(
                rank=r,
                name=f"r{r}",
                ip="127.0.0.1",
                host_id=host_id,
                accelerator_type=AcceleratorType.NO_ACCEL,
                address=f"r{r}",
            )
            for r in range(3)
        ),
    )
    sub_ports_and_stores: dict[str, tuple[int, list[Any]]] = {}
    sub_lock = _threading.Lock()

    def _make_sub_factory(my_addr: str):
        def _factory(
            addrs: list[Any], *, name: str, start_work_queues: bool = False
        ) -> Connection:
            with sub_lock:
                if name not in sub_ports_and_stores:
                    sub_ports_and_stores[name] = _make_tcp_stores(
                        len(addrs), timeout_s=30
                    )
                sub_port, sub_stores = sub_ports_and_stores[name]
            sub_rank = addrs.index(my_addr)
            sub_spec = ConnectionSpec(
                name=name,
                master_addr="127.0.0.1",
                master_port=sub_port,
                peers=tuple(
                    PeerSpec(
                        rank=i,
                        name=str(a),
                        ip="127.0.0.1",
                        host_id=host_id,
                        accelerator_type=AcceleratorType.NO_ACCEL,
                        address=a,
                    )
                    for i, a in enumerate(addrs)
                ),
            )
            return Connection(
                sub_spec,
                rank=sub_rank,
                store=sub_stores[sub_rank],
                worker_addresses=list(addrs),
                start_work_queues=start_work_queues,
                local_device=None,
            )

        return _factory

    ring_opts = ConnectionOptions(use_ring_broadcast=True)
    payload1 = {
        "a": torch.arange(8, dtype=torch.float32),
        "b": torch.arange(12, dtype=torch.int64) * 3,
    }
    round1_out: dict[int, Any] = {}
    round2_err: dict[int, BaseException] = {}
    rank1_state: dict[str, bool] = {}

    def _ring_worker(rank: int) -> None:
        conn = Connection(
            spec3,
            rank=rank,
            store=stores3[rank],
            worker_addresses=["r0", "r1", "r2"],
            sub_connection_factory=_make_sub_factory(f"r{rank}"),
            start_work_queues=False,
            local_device=None,
        )
        try:
            round1_out[rank] = conn.broadcast(
                payload1 if rank == 0 else None, src_addr="r0", options=ring_opts
            )
            if rank == 1:
                orig_bcast_list = conn._broadcast_tensor_list

                def _fail_once(*_args, **_kwargs):
                    raise TransportError("injected mid-broadcast failure")

                conn._broadcast_tensor_list = _fail_once  # type: ignore[method-assign]
                try:
                    conn.broadcast(None, src_addr="r0", options=ring_opts)
                except BaseException as exc:
                    round2_err[rank] = exc
                finally:
                    conn._broadcast_tensor_list = orig_bcast_list  # type: ignore[method-assign]
                rank1_state["parent_aborted"] = bool(
                    conn._transport is not None and conn._transport.is_aborted
                )
                child_subs = conn.get_child_sub_groups()
                rank1_state["has_children"] = len(child_subs) >= 2
                rank1_state["all_children_aborted"] = all(
                    sub._transport is not None and sub._transport.is_aborted
                    for sub in child_subs
                )
            else:
                try:
                    conn.broadcast(
                        payload1 if rank == 0 else None,
                        src_addr="r0",
                        options=ring_opts,
                    )
                except BaseException as exc:
                    round2_err[rank] = exc
        finally:
            for sub in conn.get_child_sub_groups():
                sub.close()
            conn.close()

    threads3 = [_threading.Thread(target=_ring_worker, args=(r,)) for r in range(3)]
    for t in threads3:
        t.start()
    for t in threads3:
        t.join(timeout=20)
        assert not t.is_alive(), (
            "Ring broadcast worker hung after mid-broadcast failure"
        )

    for r in (1, 2):
        assert torch.equal(round1_out[r]["a"], payload1["a"])
        assert torch.equal(round1_out[r]["b"], payload1["b"])
    assert isinstance(round2_err.get(1), TransportError)
    assert isinstance(round2_err.get(2), TransportError)
    assert rank1_state == {
        "parent_aborted": True,
        "has_children": True,
        "all_children_aborted": True,
    }

    # Part 2: Post-wire reassemble_payload errors must NOT abort a healthy transport.
    port2, stores2 = _make_tcp_stores(2, timeout_s=30)
    spec2 = ConnectionSpec(
        name=f"test_bcast_reassemble_err_{port2}",
        master_addr="127.0.0.1",
        master_port=port2,
        peers=(
            PeerSpec(
                rank=0,
                name="rank0",
                ip="127.0.0.1",
                host_id=host_id,
                accelerator_type=AcceleratorType.NO_ACCEL,
            ),
            PeerSpec(
                rank=1,
                name="rank1",
                ip="127.0.0.1",
                host_id=host_id,
                accelerator_type=AcceleratorType.NO_ACCEL,
            ),
        ),
    )
    good_payload = {"v": torch.tensor([1.0, 2.0, 3.0])}
    part2_errors: list[BaseException] = []
    part2_out: dict[str, Any] = {}

    def _reassemble_worker(rank: int) -> None:
        conn = Connection(
            spec2,
            rank=rank,
            store=stores2[rank],
            worker_addresses=["rank0", "rank1"],
            start_work_queues=False,
            local_device=None,
        )
        try:
            if rank == 0:
                conn.broadcast(good_payload, src_addr="rank0")
                conn.broadcast(good_payload, src_addr="rank0")
            else:
                orig_reassemble = conn._wire_codec.reassemble_payload

                def _fail_reassemble(*_args, **_kwargs):
                    raise ValueError("local reassemble error")

                conn._wire_codec.reassemble_payload = _fail_reassemble  # type: ignore[method-assign]
                try:
                    with pytest.raises(ValueError, match="local reassemble error"):
                        conn.broadcast(None, src_addr="rank0")
                finally:
                    conn._wire_codec.reassemble_payload = orig_reassemble  # type: ignore[method-assign]

                part2_out["aborted_after_reassemble_err"] = (
                    conn._get_ready_transport().is_aborted
                )
                part2_out["second_round"] = conn.broadcast(None, src_addr="rank0")
        except BaseException as exc:
            part2_errors.append(exc)
        finally:
            conn.close()

    t0 = _threading.Thread(target=_reassemble_worker, args=(0,))
    t1 = _threading.Thread(target=_reassemble_worker, args=(1,))
    t0.start()
    t1.start()
    t0.join(timeout=20)
    t1.join(timeout=20)
    assert not part2_errors, f"Post-wire reassemble test failed: {part2_errors!r}"
    assert part2_out["aborted_after_reassemble_err"] is False
    assert torch.equal(part2_out["second_round"]["v"], good_payload["v"])


def test_websocket_and_http_frame_zero_copy_bytes_and_writable_tensors():
    """HTTP-frame and WebSocketStream round-trip large bytes, array.array, and writable tensors."""
    import array

    big_bytes = os.urandom(128 * 1024)
    big_arr = array.array("d", [float(i) * 0.5 for i in range(10000)])

    async def _run() -> None:
        srv = HTTPServer(host="127.0.0.1", port=0)

        @srv.post("/echo")
        def echo(data):
            return data

        @srv.websocket("/stream")
        async def stream(ws):
            msg = await ws.recv()
            await ws.send(msg)

        async with srv:
            req = {
                "blob": big_bytes,
                "arr": big_arr,
                "t": torch.arange(16, dtype=torch.float32),
            }
            async with HTTPClient(srv.url, transport="http-frame") as cli:
                resp = await cli.post("/echo", req)
                assert resp["blob"] == big_bytes
                assert isinstance(resp["arr"], array.array) and resp["arr"] == big_arr
                assert torch.equal(resp["t"], req["t"])
                resp["t"][0] = 123.0
                assert float(resp["t"][0].item()) == 123.0

            async with HTTPClient(srv.url, transport="ws-stream") as cli:
                async with cli.websocket("/stream") as ws:
                    await ws.send(req)
                    got = await ws.recv()
                    assert got["blob"] == big_bytes
                    assert isinstance(got["arr"], array.array) and got["arr"] == big_arr
                    assert torch.equal(got["t"], req["t"])
                    got["t"][0] = 456.0
                    assert float(got["t"][0].item()) == 456.0

    asyncio.run(_run())


def test_shm_put_chunks_and_connection_batched_bulk_bytes():
    """SHMBufferPool.put_chunks and Connection send_bytes_chunks batch multi-blob transfers."""
    c0 = b"header-"
    c1 = bytearray(b"A" * 4096)
    c2 = memoryview(b"B" * 8192)
    expected = bytes(c0) + bytes(c1) + bytes(c2)

    with SHMBufferPool.create(size_bytes=64 * 1024) as pool:
        zero_2d_mv = memoryview(np.zeros((0, 4), dtype=np.float32))
        noncontig_mv = memoryview(bytearray(b"0123456789"))[::2]
        full_expected = expected + noncontig_mv.tobytes()
        ref = pool.put_chunks(
            [c0, b"", zero_2d_mv, c1, c2, noncontig_mv],
            total_bytes=len(full_expected),
        )
        assert ref.nbytes == len(full_expected)
        out = bytearray(len(full_expected))
        pool.copy_into(ref, memoryview(out))
        assert bytes(out) == full_expected
        # read_with exposes a read-only zero-copy view and releases it cleanly
        # before returning so pool.close() never hits BufferError.
        got_via_read_with = pool.read_with(ref, lambda mv: (mv.readonly, bytes(mv)))
        assert got_via_read_with == (True, full_expected)
        # Even when BinaryFrameCodec raises on a corrupt SHM slice, derived
        # memoryviews are released before unwinding so pool.close() never raises BufferError.
        codec = BinaryFrameCodec()
        with pytest.raises(ValueError, match="Invalid binary frame magic"):
            pool.read_with(ref, codec.decode)
        with pytest.raises(ValueError, match="Invalid split skeleton header"):
            pool.read_with(ref, lambda mv: codec.reassemble_payload(mv, [], []))
        pool.release(ref)

        # Zero-byte multi-dim memoryview is accepted when total_bytes=0.
        empty_ref = pool.put_chunks([b"", zero_2d_mv], total_bytes=0)
        assert empty_ref.nbytes == 0

        with pytest.raises(ValueError, match="expected total_bytes"):
            pool.put_chunks([c0], total_bytes=len(c0) + 1)
        with pytest.raises(ValueError, match="exceed total_bytes"):
            pool.put_chunks([c0, c1], total_bytes=len(c0))

    # Real 2-rank Connection over SHM (>256 KiB): batched multi-blob bytes (tensor-free
    # fast path) and mixed tensor + bulk bytes (TAG_STRUCTURED gather-write meta path).
    blobs = [os.urandom(96 * 1024) for _ in range(8)]
    tensor_payload = torch.arange(64, dtype=torch.float32)

    async def _run() -> None:
        srv = HTTPServer(host="127.0.0.1", port=0)

        @srv.post("/echo")
        def echo(data):
            return data

        async with srv:
            async with HTTPClient(srv.url, transport="connection") as cli:
                pure_resp = await cli.post(
                    "/echo", {"imgs": blobs, "ids": list(range(500))}
                )
                assert pure_resp["imgs"] == blobs
                assert pure_resp["ids"] == list(range(500))

                mixed_resp = await cli.post(
                    "/echo", {"imgs": blobs[:4], "t": tensor_payload}
                )
                assert mixed_resp["imgs"] == blobs[:4]
                assert torch.equal(mixed_resp["t"], tensor_payload)

    asyncio.run(_run())


def test_recv_bytes_decode_decoder_error_keeps_transport_healthy_and_presplit_retry_keeps_owners():
    """Decoder exceptions in recv_bytes_decode must not abort Transport, and failed presplit send preserves owners."""
    import threading as _threading
    from datetime import timedelta as _timedelta

    from rlinf.scheduler.connection.connection import Connection
    from rlinf.scheduler.connection.spec import ConnectionSpec, PeerSpec
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.scheduler.transport import SocketStreamIO, Transport, TransportError

    # 1. Transport.recv_bytes_decode isolates decoder ValueError from transport I/O errors
    #    on both SHM (>= 256 KiB) and inline (< 256 KiB) frames without aborting Transport.
    port, peer_stores = _make_tcp_stores(2, timeout_s=30)

    host_id = SocketStreamIO.get_host_id()
    spec = ConnectionSpec(
        name=f"test_decode_isolation_{port}",
        master_addr="127.0.0.1",
        master_port=port,
        peers=(
            PeerSpec(
                rank=0,
                name="s",
                ip="127.0.0.1",
                host_id=host_id,
                accelerator_type=AcceleratorType.NO_ACCEL,
            ),
            PeerSpec(
                rank=1,
                name="r",
                ip="127.0.0.1",
                host_id=host_id,
                accelerator_type=AcceleratorType.NO_ACCEL,
            ),
        ),
    )
    large_blob = b"Z" * (300 * 1024)
    small_blob = b"ok-after-decoder-error"
    errs: list[BaseException] = []
    got_final: list[bytes] = []

    def _peer(rank: int) -> None:
        tr = Transport(rank=rank, num_channels=1, spec=spec)
        tr.init(store=peer_stores[rank], timeout=_timedelta(seconds=30))
        try:
            if rank == 0:
                tr.send_bytes(large_blob, channel_id=0)
                tr.send_bytes(small_blob, channel_id=0)
            else:

                def _bad_decoder(_mv: memoryview) -> None:
                    raise ValueError("synthetic decoder failure")

                with pytest.raises(ValueError, match="synthetic decoder failure"):
                    tr.recv_bytes_decode(_bad_decoder, channel_id=0)
                assert tr._aborted is False
                got_final.append(bytes(tr.recv_bytes(channel_id=0)))
        except BaseException as exc:
            errs.append(exc)
        finally:
            tr.close()

    t0 = _threading.Thread(target=_peer, args=(0,))
    t1 = _threading.Thread(target=_peer, args=(1,))
    t0.start()
    t1.start()
    t0.join(timeout=30)
    t1.join(timeout=30)
    assert not errs, f"Transport peer errors: {errs!r}"
    assert got_final == [small_blob]

    # 2. Connection._atomic_send never mutates caller-supplied presplit (neither on
    #    retryable TransportError nor on completion); caller retains ownership.
    codec = BinaryFrameCodec()
    presplit = codec.split_payload_chunks({"blob": b"K" * (128 * 1024)})
    assert len(presplit[3]) == 1

    class _FlakyTransport:
        def __init__(self) -> None:
            self.calls = 0

        def send_bytes_chunks(self, _chunks, **_kwargs) -> None:
            self.calls += 1
            if self.calls == 1:
                raise TransportError("transient failure")

    flaky = _FlakyTransport()
    conn = Connection.__new__(Connection)
    conn._require_contiguous = False
    conn._small_accel_inline_bytes = 0
    conn._wire_codec = codec
    conn._net_emu_manager = None
    conn._require_delivery_ack = False
    conn._ensure_initialized = lambda options=None: None
    conn._get_ready_transport = lambda: flaky

    with pytest.raises(TransportError, match="transient failure"):
        conn._atomic_send(
            work=None,
            object=None,
            comm_id=0,
            presplit=presplit,
        )
    assert len(presplit[3]) == 1  # owners intact for retry
    conn._atomic_send(work=None, object=None, comm_id=0, presplit=presplit)
    assert flaky.calls == 2
    assert len(presplit[0]) == 3 and len(presplit[3]) == 1
    codec._release_chunks(presplit[0], presplit[3])
    assert len(presplit[0]) == 0 and len(presplit[3]) == 0


class _CodecTestNamedTuple(tuple):
    pass


class _CodecTestTypedTuple(NamedTuple):
    x: int
    y: str


class _CodecTestIntEnum(enum.IntEnum):
    ALPHA = 1


class _CodecTestOrderedDict(OrderedDict):
    pass


class _CodecTestDict(dict):
    pass


class _CodecTestList(list):
    pass


class _CodecTestSet(set):
    pass


class _CodecTestBytes(bytes):
    pass


class _CodecTestByteArray(bytearray):
    pass


def test_codec_preserves_builtin_subclasses_and_rejects_malformed_exttypes():
    """RLS1/RLF1 preserve built-in subclasses via PKL and reject malformed ExtType frames."""
    codec = BinaryFrameCodec()
    samples: list[Any] = [
        _CodecTestTypedTuple(1, "hi"),
        _CodecTestNamedTuple((1, 2)),
        defaultdict(list, {"k": [1, 2]}),
        _CodecTestOrderedDict([("a", 1), ("b", 2)]),
        _CodecTestIntEnum.ALPHA,
        {_CodecTestIntEnum.ALPHA: "val"},
        _CodecTestDict(a=1),
        _CodecTestList([1, 2]),
        _CodecTestSet({1, 2}),
        _CodecTestBytes(b"abc"),
        _CodecTestByteArray(b"abc"),
    ]
    for obj in samples:
        skel, cpu_t, accel_t = codec.split_payload(obj)
        rebuilt = codec.reassemble_payload(skel, cpu_t, accel_t)
        decoded = codec.decode(bytes(codec.encode(obj)))
        for out in (rebuilt, decoded):
            if type(obj) is dict:
                assert type(next(iter(out.keys()))) is type(next(iter(obj.keys())))
            else:
                assert type(out) is type(obj)
            assert out == obj

    # Malformed inline BYTEARRAY/MEMORYVIEW/ARRAY/KV_DICT/TUPLE ExtType payloads must raise ValueError.
    malformed_cases = [
        (BinaryFrameCodec._ExtCode.BYTEARRAY, msgpack.packb([0, 10_000_000_000])),
        (BinaryFrameCodec._ExtCode.MEMORYVIEW, msgpack.packb([0, 10_000_000_000])),
        (BinaryFrameCodec._ExtCode.BYTEARRAY, msgpack.packb([])),
        (BinaryFrameCodec._ExtCode.ARRAY, msgpack.packb([123, 0, b"1234"])),
        (BinaryFrameCodec._ExtCode.KV_DICT, msgpack.packb([1])),
        (BinaryFrameCodec._ExtCode.TUPLE, msgpack.packb("not-a-list")),
        (BinaryFrameCodec._ExtCode.TENSOR, msgpack.packb([1])),
    ]
    for code, bad_data in malformed_cases:
        hdr = msgpack.packb(msgpack.ExtType(code, bad_data), use_bin_type=True)
        frame = codec._PREFIX_STRUCT.pack(b"RLF1", len(hdr)) + hdr
        with pytest.raises(ValueError):
            codec.decode(frame)


def test_codec_and_connection_release_buffer_exports_without_cycles_or_async_races():
    """Codec encode/decode/frame release and Connection sync/async send never leak buffer exports."""
    import array
    import gc
    import threading as _threading
    import warnings as _warnings
    import weakref as _weakref
    from datetime import timedelta as _timedelta

    from rlinf.scheduler.connection.connection import Connection
    from rlinf.scheduler.connection.spec import ConnectionSpec, PeerSpec
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.scheduler.transport import SocketStreamIO, Transport

    codec = BinaryFrameCodec()

    # 1. Cycle-free encode / split_payload / encode_frame / decode release exports deterministically.
    gc.collect()
    gc.disable()
    try:
        for size in (100_000, 300_000):
            ba = bytearray(b"A" * size)
            ar = array.array("i", [7] * (size // 4))
            _ = codec.encode({"ba": ba, "ar": ar})
            ba.append(1)
            ar.append(2)

            _ = codec.split_payload({"ba": ba, "ar": ar})
            ba.append(1)
            ar.append(2)

            with codec.encode_frame({"ba": ba, "ar": ar}) as _frame:
                pass
            ba.append(1)
            ar.append(2)

        with SHMBufferPool.create(size_bytes=400_000) as pool:
            mv_h = pool._shm.buf[:300_000].cast("H")
            with codec.encode_frame(mv_h) as _shm_frame:
                pass
            mv_h.release()

        caller_mv = memoryview(bytearray(b"M" * 100_000))
        _ = codec.encode({"mv": caller_mv})
        _ = codec.split_payload({"mv": caller_mv})
        assert len(caller_mv) == 100_000
        caller_mv.release()

        raw_bytes = bytes(codec.encode({"x": 1, "y": "hello"}))
        rt = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
        rt_ref = _weakref.ref(rt)
        _ = codec.decode(rt)
        del rt
        assert rt_ref() is None
    finally:
        gc.enable()
        gc.collect()

    # 2. Thread-safe, warning-free LZ4/Zstd compression on read-only bytes.
    for comp in ("lz4", "zstd"):
        cc = BinaryFrameCodec(compression=comp)
        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter("always")
            raw = bytes(cc.encode({"b": b"Q" * 100_000, "t": torch.ones(5000)}))
            dec = cc.decode(raw)
            assert dec["b"] == b"Q" * 100_000
            assert len(caught) == 0

    # 3. Real Connection(start_work_queues=True) sync + async Path 2/3 allow immediate resize & edit.
    port, (st0, st1) = _make_tcp_stores(2, timeout_s=20)

    host_id = SocketStreamIO.get_host_id()
    spec = ConnectionSpec(
        name=f"test_buf_lifecycle_{port}",
        master_addr="127.0.0.1",
        master_port=port,
        peers=(
            PeerSpec(
                rank=0,
                name="r0",
                ip="127.0.0.1",
                host_id=host_id,
                pid=1,
                accelerator_type=AcceleratorType.NO_ACCEL,
            ),
            PeerSpec(
                rank=1,
                name="r1",
                ip="127.0.0.1",
                host_id=host_id,
                pid=2,
                accelerator_type=AcceleratorType.NO_ACCEL,
            ),
        ),
    )
    conns: list[Any] = [None, None]
    t0 = _threading.Thread(
        target=lambda: conns.__setitem__(
            0, Connection(spec, rank=0, store=st0, start_work_queues=True)
        )
    )
    t1 = _threading.Thread(
        target=lambda: conns.__setitem__(
            1, Connection(spec, rank=1, store=st1, start_work_queues=True)
        )
    )
    t0.start()
    t1.start()
    t0.join(timeout=20)
    t1.join(timeout=20)
    c0, c1 = conns
    try:
        # Sync Path 2
        b_sync = bytearray(b"S" * 100_000)
        a_sync = array.array("i", [5] * 25_000)
        recvd_sync: list[Any] = []
        rt = _threading.Thread(target=lambda: recvd_sync.append(c1.recv()))
        rt.start()
        c0.send({"b": b_sync, "a": a_sync}, async_op=False)
        rt.join(timeout=20)
        assert recvd_sync[0]["b"] == b_sync and recvd_sync[0]["a"] == a_sync
        b_sync.append(1)
        a_sync.append(1)

        # Async Path 2: mutate & resize before receiver reads or work.wait()
        b_async = bytearray(b"A" * 100_000)
        a_async = array.array("i", [9] * 25_000)
        exp_b = bytes(b_async)
        exp_a = array.array("i", a_async)
        w2 = c0.send({"b": b_async, "a": a_async}, async_op=True)
        b_async[:] = b"Z" * 100_000
        b_async.append(1)
        a_async[0] = -1
        a_async.append(2)
        got2 = c1.recv()
        w2.wait()
        assert got2["b"] == exp_b and got2["a"] == exp_a

        # Async Path 3 (mixed tensor + bulk mutable buffers)
        b3 = bytearray(b"P" * 100_000)
        a3 = array.array("i", [3] * 25_000)
        exp_b3 = bytes(b3)
        w3 = c0.send({"b": b3, "a": a3, "t": torch.arange(8)}, async_op=True)
        b3.append(1)
        a3.append(1)
        got3 = c1.recv()
        w3.wait()
        assert got3["b"] == exp_b3 and torch.equal(got3["t"], torch.arange(8))

        # Async read-only memoryview cases (F4):
        # (a) memoryview(bytearray).toreadonly() mutated after send returns,
        # (b) memoryview(bytes) released immediately after send returns,
        # (c) read-only cast("H") SHM view released & pool closed before recv/wait.
        ba_ro = bytearray(b"A" * 300_000)
        mv_ba_ro = memoryview(ba_ro).toreadonly()
        mv_bytes_ro = memoryview(b"B" * 100_000)
        shm_pool = SHMBufferPool.create(size_bytes=400_000)
        try:
            shm_pool._shm.buf[:300_000] = b"C" * 300_000
            mv_shm_ro = shm_pool._shm.buf[:300_000].cast("H").toreadonly()
            w_ro = c0.send(
                {"ba_ro": mv_ba_ro, "bytes_ro": mv_bytes_ro, "shm_ro": mv_shm_ro},
                async_op=True,
            )
            mv_ba_ro.release()
            ba_ro[:] = b"Z" * 300_000
            ba_ro.append(1)
            mv_bytes_ro.release()
            mv_shm_ro.release()
            shm_pool.close()
        finally:
            shm_pool.close()
        got_ro = c1.recv()
        w_ro.wait()
        assert got_ro["ba_ro"] == b"A" * 300_000
        assert got_ro["bytes_ro"] == b"B" * 100_000
        assert got_ro["shm_ro"] == b"C" * 300_000

        # Detaching an in-flight async send on close(drain_timeout=...) must not
        # mutate presplit[0] underneath the detached worker thread (F5).
        entered_send = _threading.Event()
        release_send = _threading.Event()
        observed_lens: list[tuple[int, int]] = []
        tr = c0._transport
        assert tr is not None
        orig_send_chunks = tr.send_bytes_chunks

        def _blocking_send_chunks(chunks, **kwargs) -> None:
            before = len(chunks)
            entered_send.set()
            release_send.wait(timeout=5.0)
            after = len(chunks)
            observed_lens.append((before, after))
            orig_send_chunks(chunks, **kwargs)

        tr.send_bytes_chunks = _blocking_send_chunks  # type: ignore[method-assign]
        try:
            w_detach = c0.send({"blob": b"X" * 100_000}, async_op=True)
            assert entered_send.wait(timeout=5.0)
            c0.close(drain_timeout=0.05)
            assert w_detach.done()
            release_send.set()
            # Give the detached thread a moment to observe `chunks` after close().
            import time as _time

            deadline = _time.monotonic() + 2.0
            while not observed_lens and _time.monotonic() < deadline:
                _time.sleep(0.01)
            assert observed_lens and observed_lens[0][0] == observed_lens[0][1] == 3
        finally:
            release_send.set()
            tr.send_bytes_chunks = orig_send_chunks  # type: ignore[method-assign]
    finally:
        c0.close()
        c1.close()

    # Failed sync/async sends on closed Connections still release presplit buffer exports.
    a_fail = array.array("i", [1] * 25_000)
    try:
        c0.send({"arr": a_fail}, async_op=False)
        raise AssertionError("expected send failure on closed Connection")
    except Exception:
        a_fail.append(2)

    with SHMBufferPool.create(size_bytes=400_000) as pool:
        mv_ro = pool._shm.buf[:300_000].cast("H").toreadonly()
        w_fail = c0.send({"mv": mv_ro}, async_op=True)
        try:
            w_fail.wait()
            raise AssertionError("expected async send failure on closed Connection")
        except Exception:
            mv_ro.release()
            pool.close()

    # Standalone (start_work_queues=False) failed sync send also releases presplit exports.
    port_sa, (st_sa0, st_sa1) = _make_tcp_stores(2, timeout_s=10)
    spec_sa = ConnectionSpec(
        name=f"test_buf_fail_sa_{port_sa}",
        master_addr="127.0.0.1",
        master_port=port_sa,
        peers=spec.peers,
    )
    sa_conns: list[Any] = [None, None]
    ts0 = _threading.Thread(
        target=lambda: sa_conns.__setitem__(
            0, Connection(spec_sa, rank=0, store=st_sa0, start_work_queues=False)
        )
    )
    ts1 = _threading.Thread(
        target=lambda: sa_conns.__setitem__(
            1, Connection(spec_sa, rank=1, store=st_sa1, start_work_queues=False)
        )
    )
    ts0.start()
    ts1.start()
    ts0.join(timeout=15)
    ts1.join(timeout=15)
    sa_conns[0].close()
    sa_conns[1].close()
    a_sa = array.array("i", [1] * 25_000)
    try:
        sa_conns[0].send({"arr": a_sa}, async_op=False)
        raise AssertionError("expected standalone send failure on closed Connection")
    except Exception:
        a_sa.append(2)

    # Cyclic containers raise RecursionError instead of hanging in _stage_device_tensors.
    cyc: list[Any] = []
    cyc.append(cyc)
    with pytest.raises(RecursionError):
        codec.encode(cyc)

    # Decoding uncompressed tensors from contiguous uint8 slices with non-zero storage_offset.
    t_payload = {"kkkk": torch.arange(8, dtype=torch.float32)}
    t_raw = codec.encode(t_payload)
    backing = torch.zeros(len(t_raw) + 8, dtype=torch.uint8)
    for off in range(8):
        sl = backing[off : off + len(t_raw)]
        sl.copy_(torch.frombuffer(bytearray(t_raw), dtype=torch.uint8))
        assert sl.storage_offset() == off
        dec = codec.decode(sl)
        assert torch.equal(dec["kkkk"], t_payload["kkkk"])

    # 4. world_size=1 recv_bytes_decode isolates decoder ValueError without aborting Transport.
    port1, (st_ws1,) = _make_tcp_stores(1, timeout_s=10)
    spec1 = ConnectionSpec(
        name=f"test_ws1_decode_{port1}",
        master_addr="127.0.0.1",
        master_port=port1,
        peers=(
            PeerSpec(
                rank=0,
                name="r0",
                ip="127.0.0.1",
                host_id=host_id,
                accelerator_type=AcceleratorType.NO_ACCEL,
            ),
        ),
    )
    tr1 = Transport(rank=0, num_channels=1, spec=spec1)
    tr1.init(store=st_ws1, timeout=_timedelta(seconds=10))
    try:
        with pytest.raises(ValueError, match="ws1-boom"):
            tr1.recv_bytes_decode(
                lambda _mv: (_ for _ in ()).throw(ValueError("ws1-boom")),
                channel_id=0,
            )
        assert tr1._aborted is False
    finally:
        tr1.close()


def test_local_connection_timeout_poisoning_uuid_mapping_and_writable_no_torch_decode():
    """Verify LocalConnection stream poisoning on mid-frame timeout, no false-positive ACK,
    physical UUID device resolution, and writable compressed ndarray decode without torch."""
    from rlinf.scheduler.connection import LocalConnection

    # 1. Pre-byte-0 idle recv timeout stays resumable; mid-frame timeout poisons the stream.
    parent, child = LocalConnection.pair()
    try:
        with pytest.raises(TimeoutError):
            parent.recv(timeout=0.05)
        assert not parent.closed
        child.send({"ok": 42})
        assert parent.recv(timeout=2.0) == {"ok": 42}

        # Send a truncated 16-byte header (inline mode expecting 1024 payload bytes, no body)
        # so parent times out mid-frame and poisons itself instead of leaving stream desynced.
        hdr = LocalConnection._HEADER_STRUCT.pack(
            LocalConnection._MODE_INLINE, LocalConnection._FLAG_PLAIN, 0, 1024, 0
        )
        assert child._sock is not None
        child._sock.sendall(hdr)
        with pytest.raises(TimeoutError):
            parent.recv(timeout=0.05)
        assert parent.closed
        with pytest.raises(OSError, match="closed"):
            parent.recv(timeout=0.05)
    finally:
        parent.close()
        child.close()

    # 2. Failed SHM frame read closes the receiver instead of emitting a fake _ACK_SHM_FRAME.
    p2, c2 = LocalConnection.pair()
    try:
        # Send SHM header claiming a 16-byte pool name, but send no pool name bytes.
        bad_shm_hdr = LocalConnection._HEADER_STRUCT.pack(
            LocalConnection._MODE_SHM, LocalConnection._FLAG_PLAIN, 16, 128, 0
        )
        assert c2._sock is not None
        c2._sock.sendall(bad_shm_hdr)
        with pytest.raises(TimeoutError):
            p2.recv(timeout=0.05)
        assert p2.closed
        # Peer must observe EOF, never a fake completion ACK.
        assert c2._sock.recv(16) == b""
    finally:
        p2.close()
        c2.close()

    # 3. Physical UUID mapping resolves local device ordinal and rejects invisible IPC UUID.
    p3, c3 = LocalConnection.pair()
    try:
        p3._uuid_to_local_dev = {"gpu-uuid-phys-1": torch.device("cuda:0")}
        assert p3._resolve_recv_device(
            "cuda:1", "gpu-uuid-phys-1", require_exact_ipc=True
        ) == torch.device("cuda:0")
        with pytest.raises(RuntimeError, match="not visible to this process"):
            p3._resolve_recv_device(
                "cuda:1", "gpu-uuid-missing", require_exact_ipc=True
            )
    finally:
        p3.close()
        c3.close()

    # 4. Compressed ndarray decode without torch imported returns a writable NumPy array.
    script = "\n".join(
        [
            "import sys, numpy as np",
            "class _BlockTorch:",
            "    def find_spec(self, fullname, path, target=None):",
            "        if fullname == 'torch' or fullname.startswith('torch.'):",
            "            raise ImportError('torch intentionally blocked')",
            "        return None",
            "sys.meta_path.insert(0, _BlockTorch())",
            "from rlinf.scheduler.transport.codec import BinaryFrameCodec",
            "arr = np.arange(1024, dtype=np.float32).reshape(32, 32)",
            "raw = None",
            "for name in ('zstd', 'lz4'):",
            "    try:",
            "        codec = BinaryFrameCodec(compression=name)",
            "        raw = codec.encode({'act': arr})",
            "        break",
            "    except RuntimeError:",
            "        continue",
            "if raw is None:",
            "    # Exercise the exact no-torch compressed decode branch even if neither",
            "    # system/python lz4 nor zstd is installed in a minimal test image.",
            "    import zlib",
            "    codec = BinaryFrameCodec(compression='none')",
            "    codec._compress = lambda chunk, owner: (zlib.compress(bytes(chunk)), None)",
            "    codec._decompress_to_bytes = lambda mv, name, raw_nbytes: zlib.decompress(bytes(mv))",
            "    codec.compression = 'lz4'",
            "    raw = codec.encode({'act': arr})",
            "out = codec.decode(raw)['act']",
            "assert 'torch' not in sys.modules",
            "assert out.flags.writeable, 'decoded ndarray must be writable'",
            "out[0, 0] = -99.0",
            "assert float(out[0, 0]) == -99.0",
            "print('WRITABLE_DECODE_OK')",
        ]
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "WRITABLE_DECODE_OK" in res.stdout


def test_local_connection_protocol_error_poisoning_and_phase1_accel_encode_safety():
    """Verify protocol/header errors poison LocalConnection while Phase-1 accel encode errors do not."""
    import threading

    from rlinf.scheduler.connection import LocalConnection

    # 1. Invalid header mode/flags/oversized nbytes and unexpected ACK poison receiver.
    bad_frames = [
        (LocalConnection._HEADER_STRUCT.pack(99, 0, 0, 0, 0), RuntimeError),
        (LocalConnection._HEADER_STRUCT.pack(1, 0xFF, 0, 0, 0), RuntimeError),
        (
            LocalConnection._HEADER_STRUCT.pack(
                1, 0, 0, LocalConnection._MAX_FRAME_BYTES + 1, 0
            ),
            ValueError,
        ),
        (LocalConnection._ACK_SHM_FRAME, RuntimeError),
    ]
    for raw_header, expected_exc in bad_frames:
        a, b = LocalConnection.pair()
        try:
            assert a._sock is not None
            a._sock.sendall(raw_header)
            with pytest.raises(expected_exc):
                b.recv(timeout=2.0)
            assert b.closed, (
                f"Expected receiver to be poisoned/closed after {expected_exc.__name__}"
            )
        finally:
            a.close()
            b.close()

    # 2. Phase-1 encode error in _send_with_accel leaves the stream open and aligned.
    a, b = LocalConnection.pair()
    try:
        unpicklable = threading.Lock()
        if torch.cuda.is_available():
            gpu_tensor = torch.arange(8, dtype=torch.float32, device="cuda")
            with pytest.raises((TypeError, ValueError)):
                a.send({"t": gpu_tensor, "bad": unpicklable}, timeout=2.0)
        else:
            with pytest.raises((TypeError, ValueError)):
                a.send({"bad": unpicklable}, timeout=2.0)
        assert not a.closed, "Phase-1 encode failure must not poison a clean stream"
        a.send({"after": 42}, timeout=2.0)
        assert b.recv(timeout=2.0) == {"after": 42}

        # Also verify Phase-1 size rejection inside _send_encoded_payload after IPC packing.
        if torch.cuda.is_available():
            orig_limit = a._MAX_FRAME_BYTES
            try:
                a._MAX_FRAME_BYTES = 8
                gpu_tensor = torch.arange(8, dtype=torch.float32, device="cuda")
                with pytest.raises(ValueError, match="exceeds limit"):
                    a.send({"t": gpu_tensor, "pad": "x" * 64}, timeout=2.0)
            finally:
                a._MAX_FRAME_BYTES = orig_limit
            assert not a.closed, (
                "Phase-1 size limit rejection must not poison a clean stream"
            )
            a.send({"after_limit": 99}, timeout=2.0)
            assert b.recv(timeout=2.0) == {"after_limit": 99}
    finally:
        a.close()
        b.close()

    # 3. close(peer_dead=True) still unlinks the dead peer's POSIX SHM segment even
    #    after an earlier error-path close(peer_dead=False) marked the connection closed.
    from pathlib import Path

    parent, child = LocalConnection.pair()
    try:
        big = np.arange(100_000, dtype=np.uint8)
        send_err: list[BaseException] = []

        def _child_send() -> None:
            try:
                child.send({"img": big}, timeout=5.0)
            except BaseException as exc:
                send_err.append(exc)

        sender = threading.Thread(target=_child_send)
        sender.start()
        got = parent.recv(timeout=5.0)
        sender.join(timeout=5.0)
        assert not send_err, f"Child SHM send failed: {send_err}"
        assert np.array_equal(got["img"], big)
        peer_pool_name = parent._peer_pool_name
        assert peer_pool_name is not None
        shm_path = Path("/dev/shm") / peer_pool_name.lstrip("/")
        # Simulate error-path self.close() before supervisor kills/reaps dead child.
        parent.close(peer_dead=False)
        assert parent.closed
        if shm_path.parent.is_dir():
            assert shm_path.exists()
        # Supervisor close(peer_dead=True) must still unlink peer_pool_name idempotently.
        parent.close(peer_dead=True)
        if shm_path.parent.is_dir():
            assert not shm_path.exists()
        parent.close(peer_dead=True)
    finally:
        parent.close(peer_dead=True)
        child.close()


def test_connection_try_send_inline_uses_poll_for_high_fd(monkeypatch):
    """Connection.try_send_inline uses select.poll() for FDs >= FD_SETSIZE and clears cache on close."""
    import select as _select
    import threading as _threading
    from types import SimpleNamespace

    from rlinf.scheduler.connection.connection import Connection
    from rlinf.scheduler.connection.spec import ConnectionSpec, PeerSpec
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.scheduler.transport import SocketStreamIO

    # 1. Real 2-rank Connection inline send/recv round-trip via select.poll() + cache cleanup.
    port, (st0, st1) = _make_tcp_stores(2, timeout_s=10)
    host_id = SocketStreamIO.get_host_id()
    spec = ConnectionSpec(
        name=f"test_inline_poll_{port}",
        master_addr="127.0.0.1",
        master_port=port,
        peers=(
            PeerSpec(
                rank=0,
                name="r0",
                ip="127.0.0.1",
                host_id=host_id,
                accelerator_type=AcceleratorType.NO_ACCEL,
            ),
            PeerSpec(
                rank=1,
                name="r1",
                ip="127.0.0.1",
                host_id=host_id,
                accelerator_type=AcceleratorType.NO_ACCEL,
            ),
        ),
    )
    conns: list[Connection | None] = [None, None]
    t0 = _threading.Thread(
        target=lambda: conns.__setitem__(
            0, Connection(spec, rank=0, store=st0, start_work_queues=False)
        )
    )
    t1 = _threading.Thread(
        target=lambda: conns.__setitem__(
            1, Connection(spec, rank=1, store=st1, start_work_queues=False)
        )
    )
    t0.start()
    t1.start()
    t0.join(timeout=15)
    t1.join(timeout=15)
    c0, c1 = conns
    assert c0 is not None and c1 is not None
    try:
        assert c0.try_send_inline({"ping": 42}) is True
        assert c1.recv(async_op=False) == {"ping": 42}
        if hasattr(_select, "poll"):
            assert len(c0._inline_pollers) == 1
    finally:
        c0.close()
        c1.close()
    assert c0._inline_pollers == {}

    # 2. High-FD (>= 1024) avoids select.select() FD_SETSIZE failure and evicts error masks.
    conn = Connection(spec=None, rank=0, start_work_queues=False)
    sent: list[bytes] = []
    poll_events = [(2048, _select.POLLOUT)]

    class _FakePoller:
        def __init__(self) -> None:
            self.registered: list[tuple[int, int]] = []

        def register(self, fd: int, mask: int) -> None:
            self.registered.append((fd, mask))

        def poll(self, timeout: int) -> list[tuple[int, int]]:
            assert timeout == 0
            return list(poll_events)

    created_pollers: list[_FakePoller] = []

    def _make_poller() -> _FakePoller:
        p = _FakePoller()
        created_pollers.append(p)
        return p

    conn._transport = SimpleNamespace(  # type: ignore[assignment]
        get_ready_send_socket=lambda _ch: SimpleNamespace(fileno=lambda: 2048),
        send_bytes_chunks=lambda chunks, **_kw: sent.append(b"".join(chunks)),
    )
    monkeypatch.setattr(_select, "poll", _make_poller, raising=False)
    monkeypatch.setattr(
        _select,
        "select",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            ValueError("filedescriptor out of range in select()")
        ),
    )
    assert conn.try_send_inline({"ok": True}) is True
    assert len(sent) == 1
    assert len(created_pollers) == 1
    assert created_pollers[0].registered == [(2048, _select.POLLOUT)]

    # Cached poller is reused on next call, then evicted on POLLNVAL.
    assert conn.try_send_inline({"ok": 2}) is True
    assert len(created_pollers) == 1
    poll_events[:] = [(2048, _select.POLLNVAL)]
    assert conn.try_send_inline({"ok": 3}) is False
    assert 2048 not in conn._inline_pollers

    # Fallback returns False gracefully when select.poll is unavailable and select raises ValueError.
    monkeypatch.delattr(_select, "poll", raising=False)
    assert conn.try_send_inline({"ok": 4}) is False
    conn.close()


def test_http_default_unbounded_timeout_across_transports():
    """HTTPServer/HTTPClient default to timeout_s=None while honoring explicit opt-in timeouts."""
    from rlinf.scheduler.connection import HTTPClient, HTTPServer, SyncHTTPClient

    async def _run() -> None:
        srv = HTTPServer(host="127.0.0.1", port=0)
        assert srv._connection_timeout_s is None

        async def _slow(payload: Any) -> dict[str, Any]:
            delay_s = float(payload.get("delay_s", 0.0))
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            return {"echo": payload}

        srv.post("/slow", _slow)

        async with srv:
            for mode in ("connection", "ws-stream", "http-frame", "http-json"):
                cli = HTTPClient(srv.url, transport=mode)
                assert cli._timeout_s is None
                assert cli._call_timeout(None).total is None
                try:
                    reply = await cli.post("/slow", {"m": mode, "delay_s": 0.05})
                    assert reply == {"echo": {"m": mode, "delay_s": 0.05}}
                    with pytest.raises((TimeoutError, asyncio.TimeoutError)):
                        await cli.post(
                            "/slow", {"m": mode, "delay_s": 0.4}, timeout_s=0.03
                        )
                    if mode == "connection" and cli.connection is not None:
                        # Exercise the DELETE /__rlinf_connection__/{id} fallback path on close
                        # when timeout_s is None.
                        cli.connection.abort_local("test close cleanup")
                finally:
                    await cli.close()

                client_timeout_s = 0.8 if mode == "connection" else 0.08
                async with HTTPClient(
                    srv.url, transport=mode, timeout_s=client_timeout_s
                ) as bounded:
                    with pytest.raises((TimeoutError, asyncio.TimeoutError)):
                        await bounded.post(
                            "/slow", {"m": mode, "delay_s": client_timeout_s + 0.4}
                        )

    asyncio.run(_run())
    sync_cli = SyncHTTPClient("http://127.0.0.1:1")
    assert sync_cli._client._timeout_s is None
    sync_cli.close()


def test_standalone_sync_connection_does_not_leak_pinned_transports():
    """Direct sync ops on start_work_queues=False Connections must not leak TLS pins."""
    import gc
    import threading
    import weakref

    from rlinf.scheduler import Connection, ConnectionSpec, PeerSpec
    from rlinf.scheduler.connection.connection import _ACTIVE_WORK_CTX

    assert _ACTIVE_WORK_CTX.pinned_transports is None

    port, (st0, st1) = _make_tcp_stores(2, timeout_s=20)
    spec = ConnectionSpec(
        name=f"pin_leak_{port}",
        peers=(
            PeerSpec(rank=0, name="r0", ip="127.0.0.1"),
            PeerSpec(rank=1, name="r1", ip="127.0.0.1"),
        ),
        master_addr="127.0.0.1",
        master_port=port,
    )
    conns: list[Any] = [None, None]
    t0 = threading.Thread(
        target=lambda: conns.__setitem__(
            0, Connection(spec, rank=0, store=st0, start_work_queues=False)
        )
    )
    t1 = threading.Thread(
        target=lambda: conns.__setitem__(
            1, Connection(spec, rank=1, store=st1, start_work_queues=False)
        )
    )
    t0.start()
    t1.start()
    t0.join(timeout=15)
    t1.join(timeout=15)
    c0, c1 = conns
    assert c0 is not None and c1 is not None
    conns.clear()

    received: list[Any] = []
    recv_thread = threading.Thread(
        target=lambda peer=c1: received.append(peer.recv(async_op=False))
    )
    recv_thread.start()
    try:
        c0.send({"hello": 1}, async_op=False)
        recv_thread.join(timeout=10)
        assert received == [{"hello": 1}]
        assert _ACTIVE_WORK_CTX.pinned_transports is None

        # Scoped _bind_active_work still pins during the block and clears on exit.
        with c0._bind_active_work(None):
            c0._ensure_initialized()
            assert _ACTIVE_WORK_CTX.pinned_transports is not None
            assert _ACTIVE_WORK_CTX.pinned_transports.get(id(c0)) is c0._transport
        assert _ACTIVE_WORK_CTX.pinned_transports is None

        t_ref = weakref.ref(c0._transport)
    finally:
        c0.close()
        c1.close()

    del c0, c1, recv_thread
    gc.collect()
    assert t_ref() is None
    assert _ACTIVE_WORK_CTX.pinned_transports is None


def test_local_connection_and_process_env_support_large_payloads_above_256mib():
    """Verify >256 MiB CPU arrays and offload bytes succeed without pinning huge recv caches."""
    import threading

    from rlinf.scheduler.connection import LocalConnection

    # 1. LocalConnection transfers a ~281 MiB RGB-batch-sized array (32*10*480*640*3? 294,912,000 B)
    #    cleanly over inline UDS streaming without retaining a >128 MiB recv cache entry.
    payload_bytes = 294_912_000
    arr = np.empty(payload_bytes, dtype=np.uint8)
    arr[0] = 7
    arr[payload_bytes // 2] = 42
    arr[-1] = 99

    parent, child = LocalConnection.pair()
    received: list[Any] = []
    send_err: list[BaseException] = []

    def _sender() -> None:
        try:
            child.send({"rgb": arr}, timeout=30.0)
        except BaseException as exc:
            send_err.append(exc)

    t = threading.Thread(target=_sender, daemon=True)
    t.start()
    try:
        msg = parent.recv(timeout=30.0)
        received.append(msg)
        t.join(timeout=30.0)
        assert not send_err, f"Unexpected send error: {send_err[0]!r}"
        got = received[0]["rgb"]
        assert isinstance(got, np.ndarray)
        assert got.nbytes == payload_bytes
        assert int(got[0]) == 7
        assert int(got[payload_bytes // 2]) == 42
        assert int(got[-1]) == 99
        # Oversized (>128 MiB) recv buffers must not be cached in _recv_buf_cache.
        assert all(
            cap <= LocalConnection._MAX_SHM_POOL_BYTES for cap in parent._recv_buf_cache
        )
    finally:
        parent.close()
        child.close()


def test_http_server_and_client_support_compressed_payloads_above_256mib():
    """Verify HTTPServer and HTTPClient decode >256 MiB compressed frames on http-frame and ws-stream."""
    import asyncio

    payload_bytes = 270_000_000
    arr = np.zeros(payload_bytes, dtype=np.uint8)
    arr[0] = 17
    arr[-1] = 63

    async def _run() -> None:
        for codec_name in ("lz4", "zstd"):
            srv = HTTPServer(host="127.0.0.1", port=0, compression=codec_name)

            async def _echo(payload: Any) -> Any:
                return payload

            srv.post("/echo", _echo)
            async with srv:
                for transport_mode in ("http-frame", "ws-stream"):
                    async with HTTPClient(
                        srv.url,
                        transport=transport_mode,
                        compression=codec_name,
                        timeout_s=30.0,
                    ) as cli:
                        reply = await cli.post("/echo", {"buf": arr})
                        got = reply["buf"]
                        assert isinstance(got, np.ndarray)
                        assert got.nbytes == payload_bytes
                        assert int(got[0]) == 17 and int(got[-1]) == 63

    asyncio.run(_run())


def test_transport_error_and_rpc_error_pickle_roundtrip():
    """TransportError and RPCError preserve HTTP status and body across pickle."""
    import pickle

    from rlinf.scheduler.connection.http import RPCError
    from rlinf.scheduler.transport.errors import TransportError

    err = TransportError("request failed", status=503, body="overloaded")
    restored = pickle.loads(pickle.dumps(err))
    assert type(restored) is TransportError
    assert str(restored) == "request failed"
    assert restored.status == 503
    assert restored.body == "overloaded"

    plain = TransportError("plain error")
    restored_plain = pickle.loads(pickle.dumps(plain))
    assert restored_plain.status is None
    assert restored_plain.body == ""

    rpc = RPCError(422, "bad field")
    restored_rpc = pickle.loads(pickle.dumps(rpc))
    assert type(restored_rpc) is RPCError
    assert restored_rpc.status == 422
    assert restored_rpc.message == "bad field"


def test_http_client_raw_request_and_per_request_headers(monkeypatch):
    """HTTPClient.request skips transport probing, bypasses proxies, and forwards headers."""
    import pickle
    import threading
    from http.server import BaseHTTPRequestHandler
    from http.server import HTTPServer as StdHTTPServer

    from rlinf.scheduler import HTTPClient, HTTPServer, SyncHTTPClient, TransportError
    from rlinf.scheduler.transport.codec import BinaryFrameCodec

    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")

    seen_paths: list[str] = []
    codec = BinaryFrameCodec()

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen_paths.append(f"GET {self.path}")
            if self.path == "/health" or self.path.startswith("/health?"):
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-Echo-Header", self.headers.get("X-Custom", ""))
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("Content-Length", "9")
            self.end_headers()
            self.wfile.write(b"not found")

        def do_POST(self):
            seen_paths.append(f"POST {self.path}")
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            if self.path == "/frame":
                payload = codec.decode(raw)
                reply = bytes(
                    codec.encode(
                        {"payload": payload, "hdr": self.headers.get("X-Trace")}
                    )
                )
                self.send_response(200)
                self.send_header("Content-Type", BinaryFrameCodec.CONTENT_TYPE)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)
                return
            if self.path == "/err_msgpack":
                body = msgpack.packb({"error": "busy"}, use_bin_type=True)
                self.send_response(503)
                self.send_header("Content-Type", "application/msgpack")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/err":
                self.send_response(418)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", "6")
                self.end_headers()
                self.wfile.write(b"teapot")
                return
            if self.path == "/inspect_accept":
                body = json.dumps(
                    {
                        "accept": self.headers.get("Accept", ""),
                        "content_type": self.headers.get("Content-Type", ""),
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps(
                {"raw": raw.decode("utf-8"), "hdr": self.headers.get("X-Key")}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    server = StdHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        with SyncHTTPClient(
            base_url,
            transport="http-frame",
            timeout_s=None,
            connect_timeout_s=5.0,
            keepalive_timeout_s=4.0,
            max_connections=16,
        ) as sync_client:
            resp = sync_client.request("GET", "/health", headers={"X-Custom": "yes"})
            assert resp.status == 200
            assert resp.json() == {"status": "ok"}
            assert resp.headers.get("x-echo-header") == "yes"
            assert resp.headers.get("X-Echo-Header") == "yes"

            err_resp = sync_client.request("POST", "/err", data=b"x")
            assert err_resp.status == 418
            with pytest.raises(TransportError) as exc_info:
                err_resp.raise_for_status(f"{base_url}/err")
            restored = pickle.loads(pickle.dumps(exc_info.value))
            assert restored.status == 418
            assert restored.body == "teapot"

            frame_reply = sync_client.post(
                "/frame", {"n": 3}, headers={"X-Trace": "t-1"}
            )
            assert frame_reply == {"payload": {"n": 3}, "hdr": "t-1"}

        with SyncHTTPClient(base_url, transport="auto") as auto_sync:
            resp = auto_sync.request("GET", "/health")
            assert resp.status == 200
            assert resp.json() == {"status": "ok"}

        async def _run_async() -> None:
            async with HTTPClient(
                base_url,
                transport="http-frame",
                timeout_s=None,
                connect_timeout_s=5.0,
                keepalive_timeout_s=4.0,
                max_connections=16,
            ) as async_client:
                resp = await async_client.request(
                    "POST", "/echo", data=b"hello", headers={"X-Key": "k-9"}
                )
                assert resp.status == 200
                assert resp.json() == {"raw": "hello", "hdr": "k-9"}

            # Lowercase per-request and client-level headers must not be overwritten.
            for mode in ("http-msgpack", "http-frame"):
                async with HTTPClient(base_url, transport=mode) as client:
                    res = await client.post(
                        "/inspect_accept",
                        {"x": 1},
                        headers={"accept": "application/json"},
                    )
                    assert res["accept"] == "application/json"

            async with HTTPClient(
                base_url,
                transport="http-msgpack",
                headers={
                    "Accept": "application/x-msgpack",
                    "Content-Type": "application/x-msgpack",
                },
            ) as mp_client:
                res = await mp_client.post("/inspect_accept", {"x": 1})
                assert res == {
                    "accept": "application/x-msgpack",
                    "content_type": "application/x-msgpack",
                }
                assert mp_client._send_ring is None
                with pytest.raises(TransportError) as mp_err:
                    await mp_client.post("/err_msgpack", {"x": 1})
                assert mp_err.value.status == 503
                assert "busy" in mp_err.value.body

            async with HTTPClient(
                base_url,
                transport="http-frame",
                headers={"accept": "application/json"},
            ) as frame_client:
                res = await frame_client.post("/inspect_accept", {"x": 1})
                assert res["accept"] == "application/json"
                assert frame_client._send_ring is not None

            auto_async = HTTPClient(base_url, transport="auto")
            try:
                resp = await auto_async.request("GET", "/health")
                assert resp.status == 200
                assert auto_async._send_ring is None
                # Repeated query parameters must be preserved in raw request().
                resp_q = await auto_async.request("GET", "/health?tag=one&tag=two")
                assert resp_q.status == 200
                resp_q2 = await auto_async.request(
                    "GET", "/health?tag=one&tag=two", params={"extra": "3"}
                )
                assert resp_q2.status == 200
            finally:
                await auto_async.close()

        asyncio.run(_run_async())
        assert not any(HTTPServer.TRANSPORT_INFO_PATH in p for p in seen_paths)
        assert set(seen_paths) == {
            "GET /health",
            "GET /health?tag=one&tag=two",
            "GET /health?tag=one&tag=two&extra=3",
            "POST /err",
            "POST /err_msgpack",
            "POST /frame",
            "POST /echo",
            "POST /inspect_accept",
        }
    finally:
        server.shutdown()
        server.server_close()


def test_http_client_and_server_standard_msgpack():
    """HTTPServer and HTTPClient support standard application/msgpack requests and responses."""
    from aiohttp import web

    from rlinf.scheduler import (
        HTTPClient,
        HTTPServer,
        RPCError,
        SyncHTTPClient,
    )

    async def _run() -> None:
        server = HTTPServer(host="127.0.0.1", port=0)

        @server.post("/echo")
        def echo(data):
            return {"echo": data, "raw": b"\x01\x02", 7: "int-key"}

        @server.post("/fail")
        def fail(data):
            del data
            raise RPCError(422, "bad msgpack input")

        @server.post("/json_to_msgpack")
        def json_to_msgpack(data):
            return web.Response(
                body=msgpack.packb(
                    [{"prompt": data["prompt"], 0: b"blob"}], use_bin_type=True
                ),
                content_type="application/msgpack",
            )

        @server.post("/msgpack_error")
        def msgpack_error(data):
            del data
            return web.Response(
                status=422,
                body=msgpack.packb({"error": "busy"}, use_bin_type=True),
                content_type="application/msgpack",
            )

        async with server:
            assert "http-msgpack" in server.transport_capabilities()["protocols"]

            # Explicit http-msgpack async round-trip (no transport probe)
            async with HTTPClient(server.url, transport="http-msgpack") as client:
                reply = await client.post("/echo", {"k": [1, 2], "b": b"xyz", 3: True})
                assert reply == {
                    "echo": {"k": [1, 2], "b": b"xyz", 3: True},
                    "raw": b"\x01\x02",
                    7: "int-key",
                }
                with pytest.raises(RPCError) as err:
                    await client.post("/fail", {"bad": 1})
                assert err.value.status == 422
                assert "bad msgpack input" in err.value.message

            # JSON request -> automatic application/msgpack response decoding
            # must be consistent across HTTP and upgraded transports (auto/ws-stream).
            for mode in ("http-json", "ws-stream", "auto"):
                async with HTTPClient(server.url, transport=mode) as client:
                    out = await client.post(
                        "/json_to_msgpack", {"prompt": f"pick-{mode}"}
                    )
                    assert out == [{"prompt": f"pick-{mode}", 0: b"blob"}]
                    if mode in ("ws-stream", "auto"):
                        with pytest.raises(ValueError, match="Per-request headers"):
                            await client.post(
                                "/json_to_msgpack",
                                {"prompt": "hdr"},
                                headers={"X-Auth": "secret"},
                            )

            # Binary MessagePack error bodies must preserve HTTP status without UnicodeDecodeError.
            for mode in (
                "http-msgpack",
                "http-json",
                "http-frame",
                "ws-stream",
                "auto",
            ):
                async with HTTPClient(server.url, transport=mode) as client:
                    with pytest.raises(RPCError) as err:
                        await client.post("/msgpack_error", {"x": 1})
                    assert err.value.status == 422
                    assert "busy" in err.value.message

            # SyncHTTPClient with http-msgpack, raw HTTPResponse.msgpack(), and close_sync()
            def _sync_calls() -> None:
                with SyncHTTPClient(server.url, transport="http-msgpack") as sc:
                    sync_reply = sc.post("/echo", {"sync": b"ok"})
                    assert sync_reply["echo"] == {"sync": b"ok"}
                    assert sync_reply["raw"] == b"\x01\x02"
                    raw_resp = sc.request(
                        "POST",
                        "/echo",
                        data=msgpack.packb({"via": "raw"}, use_bin_type=True),
                        headers={
                            "Content-Type": "application/msgpack",
                            "Accept": "application/msgpack",
                        },
                    )
                    assert raw_resp.status == 200
                    assert raw_resp.msgpack()["echo"] == {"via": "raw"}

                direct_client = HTTPClient(server.url, transport="http-msgpack")
                direct_client.sync().post("/echo", {"direct": True})
                direct_client.close_sync()
                assert direct_client.closed

            await asyncio.to_thread(_sync_calls)

    asyncio.run(_run())


def test_unclosed_sync_http_client_gc_closes_session_and_loop(caplog):
    """Unclosed SyncHTTPClient instances GC cleanly across HTTP and upgraded modes."""
    import gc
    import logging
    import warnings
    import weakref

    from rlinf.scheduler import HTTPServer, SyncHTTPClient

    async def _run() -> None:
        server = HTTPServer(host="127.0.0.1", port=0)

        @server.post("/ping")
        def ping(data):
            return {"pong": data["v"]}

        async with server:

            def _exercise_gc(mode: str) -> None:
                client = SyncHTTPClient(server.url, transport=mode)
                assert client.post("/ping", {"v": mode}) == {"pong": mode}
                inner = client._client
                handles = inner._handles
                client_ref = weakref.ref(inner)
                loop = inner._sync_loop
                thread = inner._sync_thread
                session = handles.session
                assert loop is not None and thread is not None and session is not None
                del inner
                del client
                gc.collect()
                assert client_ref() is None, (
                    f"SyncHTTPClient(transport={mode!r}) leaked strong reference on GC"
                )
                assert not thread.is_alive(), (
                    f"Background loop thread stayed alive after GC in mode={mode!r}"
                )
                assert loop.is_closed()
                assert session.closed
                assert handles.close_trace_emitted

            with (
                caplog.at_level(logging.ERROR, logger="asyncio"),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always", ResourceWarning)
                for mode in ("http-json", "ws-stream", "auto"):
                    await asyncio.to_thread(_exercise_gc, mode)
                gc.collect()

            unclosed_warnings = [
                str(w.message)
                for w in caught
                if "Unclosed client session" in str(w.message)
                or "Unclosed connector" in str(w.message)
            ]
            assert not unclosed_warnings, (
                f"Leaked session warnings: {unclosed_warnings}"
            )
            assert not any(
                "Unclosed client session" in rec.getMessage() for rec in caplog.records
            )

    asyncio.run(_run())


def test_http_client_normalizes_timeout_errors(monkeypatch):
    """HTTPClient normalizes non-TimeoutError asyncio timeouts (Python 3.10) to TimeoutError/TransportError."""
    import socket
    import time

    from rlinf.scheduler import HTTPClient, SyncHTTPClient, TransportError

    # 1. Live stalled TCP listener: request() raises TimeoutError and negotiation honors
    # per-call timeout_s even when the client was constructed with timeout_s=None.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(8)
    port = sock.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    try:
        with SyncHTTPClient(base_url, transport="http-json", timeout_s=None) as sc:
            t0 = time.monotonic()
            with pytest.raises(TimeoutError):
                sc.request("GET", "/health", timeout_s=0.15)
            assert time.monotonic() - t0 < 1.0

        # Client-level timeout_s and connect_timeout_s must remain active when
        # per-request timeout_s is omitted (aiohttp treats explicit timeout=None as unbounded).
        with SyncHTTPClient(base_url, transport="http-json", timeout_s=0.15) as sc:
            t0 = time.monotonic()
            with pytest.raises(TimeoutError):
                sc.request("GET", "/health")
            assert time.monotonic() - t0 < 1.0

        with SyncHTTPClient(base_url, transport="http-msgpack", timeout_s=0.15) as sc:
            t0 = time.monotonic()
            with pytest.raises(TimeoutError):
                sc.post("/health", {"ping": 1})
            assert time.monotonic() - t0 < 1.0

        unbounded = HTTPClient(base_url, timeout_s=None, connect_timeout_s=3.5)
        try:
            default_timeout = unbounded._call_timeout(None)
            assert default_timeout.total is None
            assert default_timeout.sock_connect == 3.5
            assert unbounded._send_ring is None
        finally:
            unbounded.close_sync()

        for mode, expected_exc in (
            ("auto", TransportError),
            ("http-json", TransportError),
            ("ws-stream", TimeoutError),
            ("connection", TimeoutError),
        ):
            with SyncHTTPClient(base_url, transport=mode, timeout_s=None) as sc:
                t0 = time.monotonic()
                with pytest.raises(expected_exc):
                    sc.get("/health", timeout_s=0.15)
                assert time.monotonic() - t0 < 1.0, (
                    f"Negotiation in mode={mode!r} with timeout_s=None exceeded per-call budget"
                )
    finally:
        sock.close()

    # 2. Simulate Python 3.10 where asyncio.TimeoutError is not a subclass of TimeoutError.
    #    Scope the monkeypatch so section 3 runs with the real asyncio.TimeoutError on Python 3.10.
    class _Py310AsyncioTimeout(Exception):
        pass

    async def _run_py310_sim(mp: pytest.MonkeyPatch) -> None:
        async with HTTPClient(base_url, transport="http-json") as client:
            session = await client._ensure_session()

            def _raise_timeout(*args, **kwargs):
                del args, kwargs
                raise _Py310AsyncioTimeout("stalled")

            mp.setattr(session, "request", _raise_timeout)
            with pytest.raises(TimeoutError):
                await client.request("GET", "/health", timeout_s=0.1)
            client._json_tagged = False
            with pytest.raises(TimeoutError):
                await client.get("/health", timeout_s=0.1)

        async with HTTPClient(base_url, transport="auto") as auto_client:

            async def _probe_timeout(session, *, timeout_s=None):
                del session, timeout_s
                raise _Py310AsyncioTimeout("probe stalled")

            mp.setattr(auto_client, "_probe_rlinf_transport_info", _probe_timeout)
            with pytest.raises(TransportError):
                await auto_client.get("/health", timeout_s=0.1)

    with monkeypatch.context() as mp:
        mp.setattr(asyncio, "TimeoutError", _Py310AsyncioTimeout)
        asyncio.run(_run_py310_sim(mp))

    # 3. Upgraded RPC honors client-level timeout_s and rejects expired requests waiting on locks
    #    before sending them to the server.
    async def _run_deadline_checks() -> None:
        from rlinf.scheduler import HTTPServer

        update_hits = 0
        server = HTTPServer(host="127.0.0.1", port=0)

        @server.post("/slow")
        async def slow(data):
            await asyncio.sleep(0.6)
            return {"echo": data}

        @server.post("/update")
        def update(data):
            nonlocal update_hits
            update_hits += 1
            return {"ok": data}

        async with server:
            # Client-level timeout_s must bound upgraded RPCs even without per-call timeout_s.
            # Give the initial 2-rank handshake generous headroom, then omit timeout_s on /slow.
            async with HTTPClient(
                server.url, transport="auto", timeout_s=0.15
            ) as client:
                assert await client.post(
                    "/update", {"warmup": True}, timeout_s=5.0
                ) == {"ok": {"warmup": True}}
                update_hits = 0
                t0 = time.monotonic()
                with pytest.raises(TimeoutError):
                    await client.post("/slow", {"v": 1})
                assert time.monotonic() - t0 < 0.5

            # A short-deadline POST queued behind a slow handshake must time out without hitting /update.
            async with HTTPClient(server.url, transport="ws-stream") as ws_client:
                orig_open = ws_client._open_ws_stream

                async def _slow_open(*, timeout_s=None):
                    await asyncio.sleep(0.4)
                    return await orig_open(timeout_s=timeout_s)

                ws_client._open_ws_stream = _slow_open
                t1 = asyncio.create_task(ws_client.post("/slow", {"first": 1}))
                await asyncio.sleep(0.02)
                t0 = time.monotonic()
                with pytest.raises(TimeoutError):
                    await ws_client.post("/update", {"expired": 1}, timeout_s=0.05)
                assert time.monotonic() - t0 < 0.35
                await t1
                assert update_hits == 0

    asyncio.run(_run_deadline_checks())


def test_send_accel_list_keeps_slab_alive_until_async_ccl_sync():
    """Packed slabs stay referenced until sync completes, and intermediate sync routes through abort checks."""
    import gc
    import weakref

    from rlinf.scheduler import Worker
    from rlinf.scheduler.connection.connection import Connection
    from rlinf.scheduler.transport import TransportError

    if Worker.torch_platform is None or not Worker.torch_platform.is_available():
        pytest.skip(
            "Requires an accelerator device to exercise async CCL slab lifetime."
        )

    slab_refs: list[weakref.ref[torch.Tensor]] = []
    alive_at_sync: list[bool] = []
    intermediate_syncs: list[torch.device] = []
    fail_intermediate = False

    class _StubTransport:
        has_accel_ccl = True

        def send_accel_tensor(self, tensor: torch.Tensor, *_args, **_kwargs) -> None:
            slab_refs.append(weakref.ref(tensor))

        def sync_and_check_abort(self, device: torch.device) -> None:
            intermediate_syncs.append(device)
            if fail_intermediate:
                raise TransportError("aborted during intermediate slab sync")

    class _ProbeConnection(Connection):
        def __init__(self) -> None:
            self._require_delivery_ack = False
            self._stub_transport = _StubTransport()

        def _get_ready_transport(self):
            return self._stub_transport

        def _sync_accel_devices(self, _tensors: list[torch.Tensor]) -> None:
            gc.collect()
            alive_at_sync.extend(ref() is not None for ref in slab_refs)

    conn = _ProbeConnection()
    dev = torch.device(f"{Worker.torch_device_type}:0")
    tensors = [
        torch.arange(64, dtype=torch.float32, device=dev),
        torch.arange(64, dtype=torch.float32, device=dev),
    ]
    pending = conn._send_accel_list(
        tensors,
        comm_id=0,
        collective=True,
        src_rank=0,
        slab_bytes=1024 * 1024,
        sync_after=True,
    )
    assert pending is False
    assert len(slab_refs) == 1
    assert alive_at_sync == [True]
    gc.collect()
    assert slab_refs[0]() is None

    # Multi-slab chunking routes intermediate slab sync through _sync_and_check_abort.
    fail_intermediate = True
    with pytest.raises(TransportError, match="intermediate slab sync"):
        conn._send_accel_list(
            tensors * 2,
            comm_id=0,
            collective=True,
            src_rank=0,
            slab_bytes=512,
            sync_after=True,
        )
    assert intermediate_syncs == [dev]


@pytest.mark.cpu_only
def test_slab_codec_plan_pack_unpack_roundtrip_property() -> None:
    """Hypothesis property test for SlabCodec.plan_chunks, pack_slab, and unpack_slab_batched."""
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    from rlinf.scheduler.transport.slab import SlabCodec

    dtypes = (
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.bool,
    )

    @settings(
        max_examples=80,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(
        num_tensors=st.integers(min_value=1, max_value=10),
        max_chunk_bytes=st.sampled_from([0, 1, 16, 48, 128, 1024]),
        seed=st.integers(min_value=0, max_value=10_000),
        data=st.data(),
    )
    def _check(
        num_tensors: int,
        max_chunk_bytes: int,
        seed: int,
        data: st.DataObject,
    ) -> None:
        gen = torch.Generator().manual_seed(seed)
        tensors: list[torch.Tensor] = []
        specs: list[tuple[tuple[int, ...], torch.dtype]] = []
        for _ in range(num_tensors):
            dtype = data.draw(st.sampled_from(dtypes))
            shape = tuple(
                data.draw(
                    st.lists(
                        st.integers(min_value=0, max_value=4), min_size=0, max_size=3
                    )
                )
            )
            numel = 1
            for d in shape:
                numel *= d
            if dtype is torch.bool:
                t = torch.randint(0, 2, shape, generator=gen, dtype=torch.uint8).bool()
            else:
                raw = torch.randint(
                    0, 256, (numel * dtype.itemsize,), generator=gen, dtype=torch.uint8
                )
                t = raw.view(dtype).reshape(shape)
            if len(shape) == 2 and data.draw(st.booleans()):
                t = t.t()
                shape = tuple(t.shape)
            tensors.append(t)
            specs.append((shape, dtype))

        chunks = SlabCodec.plan_chunks(specs, max_chunk_bytes)
        expected_nonzero = {
            idx for idx, t in enumerate(tensors) if t.numel() * t.element_size() > 0
        }
        seen_indices: list[int] = []
        fresh_out: list[torch.Tensor | None] = [None] * num_tensors
        reuse_out: list[torch.Tensor | None] = [
            torch.zeros(shape, dtype=dtype) for shape, dtype in specs
        ]

        for kind, payload, total in chunks:
            if kind == "direct":
                idx = payload
                assert total == tensors[idx].numel() * tensors[idx].element_size()
                seen_indices.append(idx)
                fresh_out[idx] = tensors[idx].clone()
                reuse_out[idx].copy_(tensors[idx])
            else:
                assert kind == "slab"
                assert len(payload) >= 2
                assert total <= max_chunk_bytes
                prev_end = 0
                for idx, off, nbytes in payload:
                    assert off % SlabCodec.ALIGN == 0
                    assert off >= prev_end
                    assert off + nbytes <= total
                    assert nbytes == tensors[idx].numel() * tensors[idx].element_size()
                    prev_end = off + nbytes
                    seen_indices.append(idx)
                slab = SlabCodec.pack_slab(payload, tensors, torch.device("cpu"))
                assert slab.numel() == total
                SlabCodec.unpack_slab_batched(
                    slab, payload, specs, torch.device("cpu"), fresh_out
                )
                SlabCodec.unpack_slab_batched(
                    slab, payload, specs, torch.device("cpu"), reuse_out
                )

        assert len(seen_indices) == len(set(seen_indices))
        assert set(seen_indices) == expected_nonzero
        for idx in expected_nonzero:
            expected_bytes = SlabCodec.as_contiguous_u8(tensors[idx])
            assert fresh_out[idx] is not None
            assert reuse_out[idx] is not None
            assert torch.equal(
                SlabCodec.as_contiguous_u8(fresh_out[idx]), expected_bytes
            )
            assert torch.equal(
                SlabCodec.as_contiguous_u8(reuse_out[idx]), expected_bytes
            )

    _check()


@pytest.mark.cpu_only
def test_tensor_buffer_pool_and_staging_ring_state_machine() -> None:
    """Hypothesis stateful model for TensorBufferPool memory budget and StagingRingBuffer non-overlap."""
    from hypothesis import HealthCheck, settings
    from hypothesis import strategies as st
    from hypothesis.stateful import (
        RuleBasedStateMachine,
        invariant,
        rule,
        run_state_machine_as_test,
    )

    from rlinf.scheduler.cluster.config import TensorBufferPoolConfig
    from rlinf.scheduler.transport.buffer_pool import BufferLease, TensorBufferPool
    from rlinf.scheduler.transport.ring import RingBufferLease, StagingRingBuffer

    pool_budget = 256
    ring_cap = 256

    class _PoolAndRingMachine(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.pool = TensorBufferPool(TensorBufferPoolConfig(max_bytes=pool_budget))
            self.pool_leases: list[tuple[BufferLease, int]] = []
            self.ring = StagingRingBuffer(capacity_bytes=ring_cap, pinned=False)
            self.ring_leases: list[tuple[RingBufferLease, bytes]] = []
            self.seq = 0

        @rule(size=st.integers(min_value=1, max_value=320))
        def pool_acquire(self, size: int) -> None:
            lease = self.pool.try_acquire(size)
            if size > pool_budget:
                assert lease is None
                return
            if lease is not None:
                assert lease.tensor.numel() >= size
                self.pool_leases.append((lease, lease.tensor.numel()))

        @rule(pick=st.integers(min_value=0, max_value=20), cache=st.booleans())
        def pool_release(self, pick: int, cache: bool) -> None:
            if not self.pool_leases:
                return
            lease, _ = self.pool_leases.pop(pick % len(self.pool_leases))
            lease.release(cache=cache)
            # Double release must be a safe no-op.
            lease.release(cache=not cache)

        @rule(size=st.integers(min_value=0, max_value=300))
        def ring_acquire(self, size: int) -> None:
            lease = self.ring.try_acquire(size)
            if size > ring_cap:
                assert lease is None
                return
            if lease is not None:
                assert lease.nbytes == size
                self.seq = (self.seq + 1) % 251 + 1
                pattern = bytes([self.seq]) * size
                if size > 0:
                    lease.view[:] = pattern
                self.ring_leases.append((lease, pattern))

        @rule(pick=st.integers(min_value=0, max_value=20))
        def ring_release(self, pick: int) -> None:
            if not self.ring_leases:
                return
            lease, pattern = self.ring_leases.pop(pick % len(self.ring_leases))
            assert bytes(lease.view) == pattern
            lease.release()
            lease.release()

        @invariant()
        def check_pool_and_ring_invariants(self) -> None:
            active_pool_bytes = sum(sz for _, sz in self.pool_leases)
            assert (
                0 <= self.pool.cached_bytes <= self.pool.allocated_bytes <= pool_budget
            )
            assert (
                self.pool.allocated_bytes - self.pool.cached_bytes == active_pool_bytes
            )
            assert self.pool._available_sizes == sorted(self.pool._buffers_by_size)

            # No active ring lease bytes may ever be corrupted by another lease.
            for lease, pattern in self.ring_leases:
                assert bytes(lease.view) == pattern

            if not self.ring_leases:
                full = self.ring.try_acquire(ring_cap)
                assert full is not None and full.nbytes == ring_cap
                full.release()

        def teardown(self) -> None:
            for lease, _ in self.pool_leases:
                lease.release(cache=False)
            for lease, _ in self.ring_leases:
                lease.release()

    run_state_machine_as_test(
        _PoolAndRingMachine,
        settings=settings(
            max_examples=80,
            stateful_step_count=30,
            deadline=None,
            suppress_health_check=[HealthCheck.too_slow],
        ),
    )


@pytest.mark.cpu_only
def test_binary_frame_codec_roundtrip_property() -> None:
    """Hypothesis roundtrip test for BinaryFrameCodec across nested payloads and compression modes."""
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    @settings(
        max_examples=60,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(
        compression=st.sampled_from(["none", "lz4"]),
        min_compress_bytes=st.sampled_from([0, 32, 4096]),
        step=st.integers(min_value=-1000, max_value=1000),
        flag=st.booleans(),
        text=st.text(max_size=40),
        raw=st.binary(max_size=128),
        rows=st.integers(min_value=0, max_value=5),
        cols=st.integers(min_value=0, max_value=5),
        transpose=st.booleans(),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def _check(
        compression: str,
        min_compress_bytes: int,
        step: int,
        flag: bool,
        text: str,
        raw: bytes,
        rows: int,
        cols: int,
        transpose: bool,
        seed: int,
    ) -> None:
        gen = torch.Generator().manual_seed(seed)
        t_f32 = torch.randn((rows, cols), generator=gen, dtype=torch.float32)
        if transpose:
            t_f32 = t_f32.t()
        t_bf16 = torch.randn((rows, cols), generator=gen, dtype=torch.float32).to(
            torch.bfloat16
        )
        arr = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
        payload = {
            "meta": (step, flag, None, text),
            "raw": raw,
            "tensors": [t_f32, t_bf16, torch.tensor(step, dtype=torch.int64)],
            "arr": arr,
        }
        codec = BinaryFrameCodec(
            compression=compression, min_compress_bytes=min_compress_bytes
        )
        decoded = codec.decode(codec.encode(payload))
        assert decoded["meta"] == payload["meta"]
        assert decoded["raw"] == payload["raw"]
        assert np.array_equal(decoded["arr"], payload["arr"])
        assert decoded["arr"].dtype == payload["arr"].dtype
        for actual, expected in zip(
            decoded["tensors"], payload["tensors"], strict=True
        ):
            assert actual.dtype == expected.dtype
            assert actual.shape == expected.shape
            assert torch.equal(actual, expected)

    _check()
