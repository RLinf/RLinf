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
import json
import os
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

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
    SHMBufferPool,
    StagingRingBuffer,
    TransportError,
    WebSocketBinaryStream,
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


def test_binary_frame_codec_rejects_pickle_and_corrupt_frames():
    codec = BinaryFrameCodec()
    with pytest.raises(TypeError, match="pickle fallback is disabled"):
        codec.encode({"bad": _CustomLeaf("x", 1)})

    with pytest.raises(ValueError, match="too short"):
        codec.decode(b"RLF")

    with pytest.raises(ValueError, match="Invalid binary frame magic"):
        codec.decode(b"NOPE\x00\x00\x00\x00")

    valid = codec.encode({"t": torch.ones(4, dtype=torch.float32)})
    with pytest.raises(ValueError, match="out of bounds"):
        codec.decode(valid[:-4])


def test_codec_dataclass_and_torch_metadata_zero_pickle():
    @dataclass(frozen=True)
    class _ObsSample:
        step: int
        shape: torch.Size
        dtype: torch.dtype
        obs: torch.Tensor

    @dataclass
    class _Unregistered:
        value: int

    codec = BinaryFrameCodec(compression="lz4", min_compress_bytes=64)
    codec.register_dataclass(_ObsSample)

    sample = _ObsSample(
        step=7,
        shape=torch.Size([4, 8]),
        dtype=torch.bfloat16,
        obs=torch.zeros((64, 64), dtype=torch.float32),
    )
    frame = codec.encode({"batch": [sample]})
    decoded = codec.decode(frame)
    out = decoded["batch"][0]
    assert isinstance(out, _ObsSample)
    assert out.step == 7
    assert out.shape == torch.Size([4, 8])
    assert out.dtype is torch.bfloat16
    assert torch.equal(out.obs, sample.obs)

    with pytest.raises(TypeError, match="unregistered dataclass"):
        codec.encode(_Unregistered(value=1))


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

    skel, cpu_list, accel_list = codec.split_payload(nested, allow_pickle_leaf=True)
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


def test_registered_init_false_dataclass_and_zero_ray_aiohttp_layering():
    """Registered init=False dataclasses round-trip and transport/connection stay Ray/aiohttp-free."""
    codec = BinaryFrameCodec()
    codec.register_dataclass(_RegisteredInitFalse)
    sample = _RegisteredInitFalse(a=7, tensor=torch.arange(4, dtype=torch.float32))
    sample.b = 99
    skel, cpu_t, accel_t = codec.split_payload(sample, allow_pickle_leaf=False)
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


def test_http_server_client_all_transports_proxy_bypass_and_external_json(monkeypatch):
    """Test HTTPServer + HTTPClient across connection, ws-stream, http-frame, http-json, and external JSON server."""
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")

    async def _run():
        codec = BinaryFrameCodec(compression="lz4", min_compress_bytes=64)
        server = HTTPServer(host="127.0.0.1", port=0, codec=codec)

        async def _health(request: web.Request):
            return {"status": "ok", "tag": request.query.get("tag", "")}

        async def _echo_json(request: web.Request):
            data = await request.json()
            if data.get("fail"):
                return web.Response(status=422, text="bad payload")
            return {"echo": data}

        async def _step_frame(payload):
            x = torch.as_tensor(payload["action"], dtype=torch.float32) * 2.0
            return {
                "obs": x.to(torch.bfloat16),
                "big": torch.full((64, 64, 3), 9, dtype=torch.uint8),
                "reward": float(x.sum().item()),
                "step": payload["step"] + 1,
            }

        async def _ws_echo(ws: WebSocketBinaryStream):
            for _ in range(2):
                msg = await ws.recv()
                await ws.send({"seq": msg["seq"], "img": msg["img"] + 1})

        server.add_json_route("GET", "/health", _health)
        server.add_json_route("POST", "/echo", _echo_json)
        server.add_frame_route("/step", _step_frame)
        server.add_ws_frame_route("/ws", _ws_echo)

        async with server:
            # 1. Auto-negotiated 2-rank Connection (CPU plane UDS+SHM / inline).
            async with HTTPClient(server.url, codec=codec, transport="auto") as client:
                health = await client.get_json("/health", params={"tag": "p1"})
                assert health == {"status": "ok", "tag": "p1"}

                echoed = await client.post_json("/echo", {"k": "v"})
                assert echoed == {"echo": {"k": "v"}}

                with pytest.raises(TransportError) as exc_info:
                    await client.post_json("/echo", {"fail": True})
                assert exc_info.value.status == 422
                assert "bad payload" in exc_info.value.body

                actions = [torch.full((8, 4), float(i + 1)) for i in range(6)]
                results = await asyncio.gather(
                    *[
                        client.post_frame("/step", {"step": i, "action": act})
                        for i, act in enumerate(actions)
                    ]
                )
                assert client.negotiated_transport == "connection"
                assert client.connection is not None
                assert client.connection.transport is not None
                assert not client.connection.transport.accel_plane.is_initialized
                for i, res in enumerate(results):
                    expected = (actions[i] * 2.0).to(torch.bfloat16)
                    assert res["step"] == i + 1
                    assert res["obs"].dtype == torch.bfloat16
                    assert torch.equal(res["obs"], expected)
                    assert res["big"].shape == (64, 64, 3)

                ws = await client.open_ws_stream("/ws")
                try:
                    for seq in range(2):
                        img = torch.full((4, 8, 8, 3), seq + 5, dtype=torch.uint8)
                        await ws.send({"seq": seq, "img": img})
                        reply = await ws.recv()
                        assert reply["seq"] == seq
                        assert torch.equal(reply["img"], img + 1)
                finally:
                    await ws.close()

                # External standard JSON client hitting the same frame route.
                json_reply = await client.post_json(
                    "/step", {"step": 10, "action": torch.ones((2, 2)).tolist()}
                )
                assert json_reply["step"] == 11
                assert json_reply["obs"] == [[2.0, 2.0], [2.0, 2.0]]
                assert json_reply["reward"] == pytest.approx(8.0)

            # 2. Explicit ws-stream, http-frame, and http-json modes.
            for mode in ("ws-stream", "http-frame", "http-json"):
                async with HTTPClient(server.url, codec=codec, transport=mode) as cli_m:
                    res = await cli_m.post_frame(
                        "/step",
                        {"step": 3, "action": torch.ones((2, 2), dtype=torch.float32)},
                    )
                    assert cli_m.negotiated_transport == mode
                    assert res["step"] == 4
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
            async with HTTPClient(f"http://127.0.0.1:{port}", codec=codec) as cli:
                res = await cli.post_frame(
                    "/op", {"x": torch.tensor([1.0, 2.0, 3.0]), "tag": "ext"}
                )
                assert cli.negotiated_transport == "http-json"
                assert ext_posts["count"] == 1
                assert res == {"echo": "ext", "sum": 6.0}
        finally:
            await runner.cleanup()

    asyncio.run(_run())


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
                "    async def _echo(payload):",
                "        return {'v': payload['v'] + 1, 'big': torch.ones((256, 256))}",
                "    srv.add_frame_route('/echo', _echo)",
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
                "    rep = await cli.post_frame('/echo', {'v': torch.ones(1024)})",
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
        res = subprocess.run(
            [sys.executable, str(crash_client), url],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert res.returncode == 0, res.stderr

        # Subsequent healthy client connects cleanly to the same resident server.
        with HTTPClient(url, transport="auto") as healthy:
            rep = healthy.post_frame_sync("/echo", {"v": torch.full((16,), 5.0)})
            assert healthy.negotiated_transport == "connection"
            assert float(rep["v"][0]) == 6.0
    finally:
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv_proc.kill()
            srv_proc.wait(timeout=5)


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
                "    srv = HTTPServer(host='127.0.0.1', port=0, local_device=dev)",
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
                "    srv.add_frame_route('/mixed', _mixed)",
                "    srv.add_frame_route('/gpu_obs', _gpu_obs)",
                "    srv.add_frame_route('/cpu_echo', _cpu_echo)",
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
                "    async with HTTPClient(url, transport='auto', local_device='cpu') as cpu_cli:",
                "        r_cpu = await cpu_cli.post_frame('/cpu_echo', {'v': torch.ones(1024)})",
                "        assert cpu_cli.negotiated_transport == 'connection'",
                "        assert not r_cpu['v'].is_cuda",
                "        assert not cpu_cli.connection.transport.accel_plane.is_initialized",
                "    # 2. Mixed nested CPU + GPU payload stays on native planes.",
                "    async with HTTPClient(url, transport='auto', local_device=dev) as cli:",
                "        rgb = torch.arange(131072, dtype=torch.float32, device=dev)",
                "        state = torch.arange(1024, dtype=torch.float32)",
                "        rep = await cli.post_frame('/mixed', {'tag': 7, 'obs': {'rgb': rgb, 'state': state}})",
                "        assert rep['tag'] == 7",
                "        assert rep['obs']['rgb'].is_cuda and torch.equal(rep['obs']['rgb'], rgb + 1.0)",
                "        assert not rep['obs']['state'].is_cuda and torch.equal(rep['obs']['state'], state * 2.0)",
                "        assert cli.connection.transport.accel_plane.is_initialized == expect_ccl",
                "    # 3. CPU request -> GPU response delivers directly on call #1 (no lazy retry).",
                "    async with HTTPClient(url, transport='auto', local_device=dev) as obs_cli:",
                "        r1 = await obs_cli.post_frame('/gpu_obs', {'step': 1})",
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
    async with HTTPClient({asym_url!r}, transport="auto", local_device="cpu", timeout_s=15.0) as cli:
        rep = await cli.post_frame("/gpu_obs", {{"step": 5}})
        assert cli.negotiated_transport == "connection"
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

    async def start_service(self, svc_name: str) -> str:
        srv = self.create_http_server(svc_name, register=True)

        async def _double(payload):
            return {
                "step": payload["step"] + 1,
                "tensor": payload["tensor"] * 2.0,
            }

        srv.add_frame_route("/double", _double)
        return await srv.start()

    async def stop_service(self) -> None:
        await self.close_all_http()


class _HTTPClientWorker(Worker):
    """Ray Worker calling a peer worker's HTTPServer via ConnectionManager discovery."""

    async def call_service(self, svc_name: str) -> tuple[str | None, int, float]:
        cli = self.connect_http_server(svc_name)
        try:
            rep = await cli.post_frame(
                "/double", {"step": 4, "tensor": torch.full((64, 64), 3.0)}
            )
            return (
                cli.negotiated_transport,
                int(rep["step"]),
                float(rep["tensor"][0, 0]),
            )
        finally:
            await self.close_all_http()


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
    skeleton, cpu_tensors, accel_tensors = codec.split_payload(
        payload, allow_pickle_leaf=False
    )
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

        srv.add_frame_route("/chunk_step", _chunk_step)
        url = await srv.start()
        try:
            async with HTTPClient(url, transport="http-json") as cli:
                result = await cli.post_frame(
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
                with urllib.request.urlopen(req, timeout=5) as resp:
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
                    resp = await cli.post_frame(
                        "/step", {"vec": torch.tensor([1.5, 2.5], dtype=torch.float32)}
                    )
                    assert cli.negotiated_transport == "http-json"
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
        before_count = pynvml.nvmlDeviceGetCount()
        assert before_count >= 1
        srv = HTTPServer(host="127.0.0.1", port=0)
        try:
            for _ in range(3):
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
            "store = dist.TCPStore('127.0.0.1', port, 2, is_master=(rank == 0), timeout=timedelta(seconds=20))",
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

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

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
            "    srv = HTTPServer(host='127.0.0.1', port=0, local_device=torch.device('cuda:0'))",
            "    async def _echo(payload):",
            "        return {'t': payload['t'] + 1.0, 'cumem': os.environ.get('NCCL_CUMEM_ENABLE')}",
            "    srv.add_frame_route('/echo', _echo)",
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
            "    async with HTTPClient(sys.argv[1], transport='connection', local_device=torch.device('cuda:1')) as cli:",
            "        x = torch.arange(32768, dtype=torch.float32, device='cuda:1')",
            "        reply = await cli.post_frame('/echo', {'t': x})",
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

        srv.add_frame_route("/state", _check_state)
        async with srv:
            async with HTTPClient(srv.url, transport="connection") as cli:
                reply = await cli.post_frame("/state", state_dict)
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
        srv = HTTPServer(
            host="127.0.0.1", port=0, connection_timeout_s=server_timeout_s
        )

        async def _ping(payload: Any) -> dict[str, Any]:
            return {"echo": payload["id"]}

        srv.add_frame_route("/ping", _ping)
        clients: list[HTTPClient] = []
        try:
            async with srv:
                try:
                    for i in range(num_clients):
                        cli = HTTPClient(
                            srv.url,
                            transport="connection",
                            timeout_s=5.0,
                        )
                        clients.append(cli)
                        res = await cli.post_frame("/ping", {"id": i})
                        assert res == {"echo": i}

                    # Exercise >= 9 RPCs on client 0 so all 8 channel sockets are already established.
                    for step in range(9):
                        res = await clients[0].post_frame("/ping", {"id": step})
                        assert res == {"echo": step}

                    # Sleep past 2x server connection_timeout_s with all 12 connections idle
                    # (covering BOTH unopened lazy channels and already-established sockets).
                    await asyncio.sleep(server_timeout_s * 2.2)

                    # Default ThreadPoolExecutor (4 threads) must remain unblocked while 12 connections sit idle.
                    probe = await asyncio.wait_for(
                        asyncio.to_thread(lambda: "executor-free"),
                        timeout=0.5,
                    )
                    assert probe == "executor-free"

                    # Idle connections must still serve RPCs after exceeding connection_timeout_s.
                    for idx in (0, num_clients // 2, num_clients - 1):
                        res = await clients[idx].post_frame("/ping", {"id": idx + 100})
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
            "    srv = HTTPServer(host='127.0.0.1', port=0, local_device=torch.device('cuda:1'))",
            "    async def _echo(payload):",
            "        return {'t': payload['t'] + 2.0}",
            "    srv.add_frame_route('/echo', _echo)",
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
            "    async with HTTPClient(sys.argv[1], transport='connection', local_device=torch.device('cuda:0')) as cli:",
            "        x = torch.arange(32768, dtype=torch.float32, device='cuda:0')",
            "        reply = await cli.post_frame('/echo', {'t': x})",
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

        srv.add_frame_route("/sd", _echo_sd)
        srv.add_frame_route("/add", _add_one)
        async with srv:
            # J-F1: Versioned state_dict round-trip over connection, ws-stream, and http-frame.
            for mode in ("connection", "ws-stream", "http-frame"):
                async with HTTPClient(srv.url, transport=mode) as cli:
                    restored = await cli.post_frame("/sd", orig_sd)
                    assert getattr(restored, "_metadata", None) == orig_sd._metadata
                    loaded = MinMaxObserver()
                    loaded.load_state_dict(restored, strict=True)
                    assert float(loaded.eps) == pytest.approx(0.125)

            # A-F3: Explicit transport="http-json" against an RLinf server preserves Tensor inputs.
            async with HTTPClient(srv.url, transport="http-json") as cli:
                reply = await cli.post_frame(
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
                res = await ext_cli.post_frame(
                    "/sum", {"x": torch.tensor([1.0, 2.0, 3.0])}
                )
                assert res == {"sum": 6.0}
        finally:
            await runner.cleanup()

    asyncio.run(_run())
