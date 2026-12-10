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

import asyncio
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest
import torch
from aiohttp import web

from rlinf.scheduler.transport import (
    BinaryFrameCodec,
    BinaryWebSocket,
    DirectTensorBackend,
    HTTPTransportClient,
    HTTPTransportServer,
    SHMBufferPool,
    StagingRingBuffer,
    TransportError,
)


class _UnserializableObject:
    pass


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

    # Highly compressible RGB-like batch tensor.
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
        codec.encode({"bad": _UnserializableObject()})

    with pytest.raises(ValueError, match="too short"):
        codec.decode(b"RLF")

    with pytest.raises(ValueError, match="Invalid binary frame magic"):
        codec.decode(b"NOPE\x00\x00\x00\x00")

    valid = codec.encode({"t": torch.ones(4, dtype=torch.float32)})
    with pytest.raises(ValueError, match="out of bounds"):
        codec.decode(valid[:-4])


def test_http_transport_json_frame_ws_and_proxy_bypass(monkeypatch):
    # Pollute proxy env vars to prove trust_env=False keeps intra-cluster traffic direct.
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")

    async def _run():
        codec = BinaryFrameCodec(compression="lz4", min_compress_bytes=64)
        server = HTTPTransportServer(host="127.0.0.1", port=0, codec=codec)

        async def _health(request: web.Request):
            return {"status": "ok", "tag": request.query.get("tag", "")}

        async def _echo_json(request: web.Request):
            data = await request.json()
            if data.get("fail"):
                return web.Response(status=422, text="bad payload")
            return {"echo": data}

        async def _step_frame(payload, request: web.Request):
            del request
            obs = torch.as_tensor(payload["action"], dtype=torch.float32) * 2.0
            return {
                "obs": obs.to(torch.bfloat16),
                "reward": float(obs.sum().item()),
                "step": payload["step"] + 1,
            }

        async def _ws_echo(ws: BinaryWebSocket, request: web.Request):
            del request
            for _ in range(2):
                msg = await ws.recv_frame()
                await ws.send_frame({"seq": msg["seq"], "img": msg["img"] + 1})

        server.add_json_route("GET", "/health", _health)
        server.add_json_route("POST", "/echo", _echo_json)
        server.add_frame_route("/step", _step_frame)
        server.add_ws_route("/ws", _ws_echo)

        async with server:
            async with HTTPTransportClient(server.url, codec=codec) as client:
                health = await client.get_json("/health", params={"tag": "p1"})
                assert health == {"status": "ok", "tag": "p1"}

                echoed = await client.post_json("/echo", {"k": "v"})
                assert echoed == {"echo": {"k": "v"}}

                with pytest.raises(TransportError) as exc_info:
                    await client.post_json("/echo", {"fail": True})
                assert exc_info.value.status == 422
                assert "bad payload" in exc_info.value.body

                # Concurrent zero-pickle binary frame requests over Keep-Alive pool.
                actions = [torch.full((8, 4), float(i + 1)) for i in range(6)]
                results = await asyncio.gather(
                    *[
                        client.post_frame("/step", {"step": i, "action": act})
                        for i, act in enumerate(actions)
                    ]
                )
                for i, res in enumerate(results):
                    expected = (actions[i] * 2.0).to(torch.bfloat16)
                    assert res["step"] == i + 1
                    assert res["obs"].dtype == torch.bfloat16
                    assert torch.equal(res["obs"], expected)

                # Same-port WebSocket binary frame streaming.
                async with client.ws_connect("/ws") as ws:
                    for seq in range(2):
                        img = torch.full((4, 8, 8, 3), seq + 5, dtype=torch.uint8)
                        await ws.send_frame({"seq": seq, "img": img})
                        reply = await ws.recv_frame()
                        assert reply["seq"] == seq
                        assert torch.equal(reply["img"], img + 1)

                # External standard HTTP JSON client calling the same frame route
                # without knowing about RLF1 binary frames.
                json_reply = await client.post_json(
                    "/step", {"step": 10, "action": torch.ones((2, 2)).tolist()}
                )
                assert json_reply["step"] == 11
                assert json_reply["obs"] == [[2.0, 2.0], [2.0, 2.0]]
                assert json_reply["reward"] == pytest.approx(8.0)

    asyncio.run(_run())


def test_shm_buffer_pool_alloc_coalesce_and_cross_process():
    with SHMBufferPool.create(size_bytes=4096) as pool:
        t1 = torch.randn(16, 8, dtype=torch.bfloat16)
        t2 = torch.randint(0, 255, (128,), dtype=torch.uint8)
        t_empty = torch.empty((0, 4), dtype=torch.float32)

        ref1 = pool.put_tensor(t1)
        ref2 = pool.put_tensor(t2)
        ref_empty = pool.put_tensor(t_empty)

        assert torch.equal(pool.get_tensor(ref1, copy=True), t1)
        assert torch.equal(pool.get_tensor(ref2, copy=True), t2)
        assert torch.equal(pool.get_tensor(ref_empty, copy=True), t_empty)

        # Cross-process zero-pickle read using only the serialized JSON ref.
        child_code = "\n".join(
            [
                "import json, sys, torch",
                "from rlinf.scheduler.transport import SHMBufferPool, SHMTensorRef",
                "ref = SHMTensorRef.from_dict(json.loads(sys.stdin.read()))",
                "pool = SHMBufferPool.attach(ref.pool_name)",
                "try:",
                "    t = pool.get_tensor(ref, copy=True)",
                "    print(json.dumps({",
                "        'shape': list(t.shape),",
                "        'dtype': str(t.dtype),",
                "        'sum': float(t.float().sum().item()),",
                "    }))",
                "finally:",
                "    pool.close()",
            ]
        )
        env = dict(os.environ)
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
        proc = subprocess.run(
            [sys.executable, "-c", child_code],
            input=json.dumps(ref1.to_dict()),
            text=True,
            capture_output=True,
            env=env,
            check=True,
        )
        child_out = json.loads(proc.stdout.strip())
        assert child_out["shape"] == [16, 8]
        assert child_out["dtype"] == "torch.bfloat16"
        assert child_out["sum"] == pytest.approx(float(t1.float().sum().item()))

        # Releasing fragmented slots must coalesce back to full pool capacity.
        pool.release(ref1)
        pool.release(ref2)
        with pytest.raises(KeyError):
            pool.release(ref1)

        big = torch.arange(1024, dtype=torch.float32)  # exact 4096 bytes
        ref_big = pool.put_tensor(big)
        assert torch.equal(pool.get_tensor(ref_big, copy=True), big)
        pool.release(ref_big)


def test_binary_frame_codec_guards_raw_nbytes_and_object_arrays():
    import struct

    import msgpack

    codec = BinaryFrameCodec(max_decompressed_bytes=1024)
    with pytest.raises(TypeError, match="object-dtype"):
        codec.encode({"bad": np.array([{"a": 1}], dtype=object)})

    # Forged uncompressed tensor with stored nbytes=0 but raw_nbytes=64 must fail.
    hdr = msgpack.packb(
        {
            "__rlf__": "tensor",
            "dtype": "u8",
            "shape": [64],
            "offset": 0,
            "nbytes": 0,
            "raw_nbytes": 64,
            "codec": "none",
        },
        use_bin_type=True,
    )
    forged = struct.pack("<4sI", b"RLF1", len(hdr)) + hdr
    with pytest.raises(ValueError, match="mismatch"):
        codec.decode(forged)

    # Forged raw_nbytes above max_decompressed_bytes must fail.
    hdr_big = msgpack.packb(
        {
            "__rlf__": "tensor",
            "dtype": "u8",
            "shape": [2048],
            "offset": 0,
            "nbytes": 0,
            "raw_nbytes": 2048,
            "codec": "lz4",
        },
        use_bin_type=True,
    )
    forged_big = struct.pack("<4sI", b"RLF1", len(hdr_big)) + hdr_big
    with pytest.raises(ValueError, match="out of bounds"):
        codec.decode(forged_big)

    # Forged zero-byte payloads with non-zero shapes must fail instead of
    # allocating huge uninitialized tensors/arrays.
    for kind, dtype_val in (("tensor", "f32"), ("ndarray", "<f4")):
        hdr_zero = msgpack.packb(
            {
                "__rlf__": kind,
                "dtype": dtype_val,
                "shape": [1000000, 1000000],
                "offset": 0,
                "nbytes": 0,
                "raw_nbytes": 0,
                "codec": "none",
            },
            use_bin_type=True,
        )
        forged_zero = struct.pack("<4sI", b"RLF1", len(hdr_zero)) + hdr_zero
        with pytest.raises(ValueError, match="Payload size mismatch"):
            codec.decode(forged_zero)

    hdr_neg = msgpack.packb(
        {
            "__rlf__": "tensor",
            "dtype": "u8",
            "shape": [-1, 4],
            "offset": 0,
            "nbytes": 0,
            "raw_nbytes": 0,
            "codec": "none",
        },
        use_bin_type=True,
    )
    with pytest.raises(ValueError, match="non-negative ints"):
        codec.decode(struct.pack("<4sI", b"RLF1", len(hdr_neg)) + hdr_neg)


def test_shm_buffer_pool_cross_pool_release_guard():
    with SHMBufferPool.create(size_bytes=512) as pool_a:
        with SHMBufferPool.create(size_bytes=512) as pool_b:
            ref_a = pool_a.put_tensor(torch.ones(8, dtype=torch.float32))
            with pytest.raises(ValueError, match="does not match"):
                pool_b.release(ref_a)
            pool_a.release(ref_a)


def test_staging_ring_buffer_wraparound_out_of_order_and_saturation():
    ring = StagingRingBuffer(capacity_bytes=256)
    assert ring.active_leases == 0

    # Zero-byte lease succeeds without reserving capacity.
    empty = ring.try_acquire(0)
    assert empty is not None and empty.nbytes == 0
    empty.release()

    # Oversized request returns None immediately (non-blocking fallback).
    assert ring.try_acquire(257) is None

    a = ring.try_acquire(100)
    b = ring.try_acquire(100)
    assert a is not None and b is not None
    assert ring.active_leases == 2
    a.view[:] = b"A" * 100
    b.view[:] = b"B" * 100

    # Only 56 bytes left at end and tail=0, so 80 bytes must return None.
    assert ring.try_acquire(80) is None

    # Release B out-of-order: tail stays pinned at A (0), so wrap still blocked.
    b.release()
    b.release()  # idempotent
    assert ring.active_leases == 1
    assert ring.try_acquire(80) is None

    # Releasing A frees both A and B and resets head to 0.
    a.release()
    assert ring.active_leases == 0

    # Now exercise circular wraparound with active middle lease.
    c = ring.try_acquire(140)
    d = ring.try_acquire(80)
    assert c is not None and d is not None
    c.view[:] = b"C" * 140
    d.view[:] = b"D" * 80
    c.release()  # tail advances to 140 while head is 220

    # 100 bytes does not fit at [220:256] but wraps cleanly to [0:100] <= tail(140).
    e = ring.try_acquire(100)
    assert e is not None
    e.view[:] = b"E" * 100
    # Must not overlap D at [140:220] and cannot allocate 50 bytes into [100:140].
    assert bytes(d.view) == b"D" * 80
    assert ring.try_acquire(50) is None

    d.release()
    e.release()
    assert ring.active_leases == 0


def test_encode_frame_coalesces_small_streams_large_and_batches_d2h():
    codec = BinaryFrameCodec()
    ring = StagingRingBuffer(capacity_bytes=8192)

    small_payload = {
        "a": torch.arange(32, dtype=torch.float32),
        "b": torch.ones((4, 4), dtype=torch.bfloat16),
    }
    with codec.encode_frame(small_payload, ring=ring, coalesce_threshold=4096) as f:
        assert f.is_contiguous is True
        assert ring.active_leases == 1
        decoded = codec.decode(bytearray(f.body))
        assert torch.equal(decoded["a"], small_payload["a"])
        assert torch.equal(decoded["b"], small_payload["b"])
    assert ring.active_leases == 0

    # Larger than coalesce_threshold stays zero-copy gather-write without using wire ring.
    large_payload = {"img": torch.full((64, 64, 3), 7, dtype=torch.uint8)}
    with codec.encode_frame(large_payload, ring=ring, coalesce_threshold=4096) as f:
        assert f.is_contiguous is False
        assert ring.active_leases == 0
        raw = bytearray()
        for chunk in f.chunks:
            raw.extend(chunk)
        decoded_large = codec.decode(raw)
        assert torch.equal(decoded_large["img"], large_payload["img"])

    # Exercise batched non-blocking pinned D2H when an accelerator is available.
    accel = getattr(torch, "accelerator", None)
    if accel is not None and accel.is_available():
        dev = accel.current_accelerator()
        non_contig = torch.arange(24, dtype=torch.float32, device=dev).reshape(4, 6).t()
        gpu_payload = {
            "f32": torch.randn(16, 8, dtype=torch.float32, device=dev),
            "bf16": torch.randn(8, 8, dtype=torch.bfloat16, device=dev),
            "bool": torch.tensor([True, False, True], device=dev),
            "non_contig": non_contig,
        }
        with codec.encode_frame(gpu_payload, ring=ring, coalesce_threshold=8192) as f:
            assert f.is_contiguous is True
            decoded_gpu = codec.decode(bytearray(f.body))
            for key, expected in gpu_payload.items():
                assert decoded_gpu[key].device.type == "cpu"
                assert torch.equal(decoded_gpu[key], expected.cpu())
        assert codec._d2h_ring is not None
        assert codec._d2h_ring.active_leases == 0
        assert ring.active_leases == 0


def test_transport_auto_negotiation_shm_tcp_ws_http_and_json_fallback():
    async def _run():
        codec = BinaryFrameCodec()

        async def _echo_frame(payload, request):
            del request
            x = torch.as_tensor(payload["x"], dtype=torch.float32)
            return {
                "y": (x * 3.0).to(torch.bfloat16),
                "big": torch.full((64, 64, 3), 9, dtype=torch.uint8),
                "tag": payload["tag"],
            }

        # 1. Full server: auto picks same-host UDS+SHM, explicit modes pick each tier.
        srv = HTTPTransportServer(
            host="127.0.0.1",
            port=0,
            codec=codec,
            shm_pool_bytes=4 * 1024 * 1024,
            shm_threshold_bytes=1024,
        )
        srv.add_frame_route("/op", _echo_frame)
        async with srv:
            # Auto -> same-host UDS + SHM zero-copy with piggybacked slot release
            async with HTTPTransportClient(srv.url, codec=codec) as cli_auto:
                for step in range(4):
                    x = torch.full((32, 8), float(step + 1), dtype=torch.float32)
                    res = await cli_auto.post_frame("/op", {"x": x, "tag": step})
                    assert cli_auto.active_transport == "shm"
                    assert res["tag"] == step
                    assert res["y"].dtype == torch.bfloat16
                    assert torch.equal(res["y"], (x * 3.0).to(torch.bfloat16))
                    assert res["big"].shape == (64, 64, 3)
            # After client closes, server must reclaim all SHM slots.
            await asyncio.sleep(0.05)
            assert srv._shm_pool is not None
            assert len(srv._shm_pool._allocated) == 0

            # Explicit persistent TCP_NODELAY stream tier
            async with HTTPTransportClient(
                srv.url, codec=codec, transport="tcp-stream"
            ) as cli_tcp:
                x = torch.ones((16, 4), dtype=torch.float32)
                res = await cli_tcp.post_frame("/op", {"x": x, "tag": "tcp"})
                assert cli_tcp.active_transport == "tcp-stream"
                assert res["tag"] == "tcp"
                assert torch.equal(
                    res["y"], torch.full((16, 4), 3.0, dtype=torch.bfloat16)
                )

            # Explicit same-port WebSocket binary stream tier
            async with HTTPTransportClient(
                srv.url, codec=codec, transport="ws-stream"
            ) as cli_ws:
                x = torch.ones((8, 4), dtype=torch.float32)
                res = await cli_ws.post_frame("/op", {"x": x, "tag": "ws"})
                assert cli_ws.active_transport == "ws-stream"
                assert res["tag"] == "ws"
                assert torch.equal(
                    res["y"], torch.full((8, 4), 3.0, dtype=torch.bfloat16)
                )

            # Explicit standard HTTP binary frame tier
            async with HTTPTransportClient(
                srv.url, codec=codec, transport="http-frame"
            ) as cli_http:
                x = torch.ones((8, 4), dtype=torch.float32)
                res = await cli_http.post_frame("/op", {"x": x, "tag": "http"})
                assert cli_http.active_transport == "http-frame"
                assert torch.equal(
                    res["y"], torch.full((8, 4), 3.0, dtype=torch.bfloat16)
                )

        # 2. Cross-host / no-UDS server: auto picks tcp-stream.
        srv_cross = HTTPTransportServer(
            host="127.0.0.1", port=0, codec=codec, enable_uds_shm=False
        )
        srv_cross.add_frame_route("/op", _echo_frame)
        async with srv_cross:
            async with HTTPTransportClient(srv_cross.url, codec=codec) as cli:
                res = await cli.post_frame(
                    "/op", {"x": torch.ones((4, 4)), "tag": "cross"}
                )
                assert cli.active_transport == "tcp-stream"
                assert res["tag"] == "cross"

        # 3. L7-proxy server (no UDS, no raw TCP port): auto picks ws-stream.
        srv_proxy = HTTPTransportServer(
            host="127.0.0.1",
            port=0,
            codec=codec,
            enable_uds_shm=False,
            enable_tcp_stream=False,
        )
        srv_proxy.add_frame_route("/op", _echo_frame)
        async with srv_proxy:
            async with HTTPTransportClient(srv_proxy.url, codec=codec) as cli:
                res = await cli.post_frame(
                    "/op", {"x": torch.ones((4, 4)), "tag": "proxy"}
                )
                assert cli.active_transport == "ws-stream"
                assert res["tag"] == "proxy"

        # 4. Non-RLinf JSON-only server returning 415 to RLF1: auto falls back to http-json.
        # 4. Non-RLinf JSON-only server (no /__rlinf_transport__, rejects non-JSON
        # with 422 like FastAPI/sglang-router): auto directly selects http-json
        # with zero failed probe POSTs.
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
            async with HTTPTransportClient(
                f"http://127.0.0.1:{port}", codec=codec
            ) as cli:
                res = await cli.post_frame(
                    "/op", {"x": torch.tensor([1.0, 2.0, 3.0]), "tag": "ext"}
                )
                assert cli.active_transport == "http-json"
                assert ext_posts["count"] == 1
                assert res == {"echo": "ext", "sum": 6.0}
        finally:
            await runner.cleanup()

    asyncio.run(_run())


def test_codec_dataclass_and_torch_metadata_zero_pickle():
    from dataclasses import dataclass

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
    assert out.shape == torch.Size([4, 8]) and isinstance(out.shape, torch.Size)
    assert out.dtype is torch.bfloat16
    assert torch.equal(out.obs, sample.obs)

    with pytest.raises(TypeError, match="unregistered dataclass"):
        codec.encode(_Unregistered(value=1))

    # Global wire registration also works across independent codec instances.
    @BinaryFrameCodec.register_wire_dataclass(name="test.global_meta_v1", force=True)
    @dataclass
    class _GlobalMeta:
        tag: str
        vec: torch.Tensor

    other_codec = BinaryFrameCodec()
    g_raw = other_codec.encode(_GlobalMeta(tag="ok", vec=torch.tensor([1, 2, 3])))
    g_out = BinaryFrameCodec().decode(g_raw)
    assert isinstance(g_out, _GlobalMeta)
    assert g_out.tag == "ok"
    assert torch.equal(g_out.vec, torch.tensor([1, 2, 3]))


def test_cpu_tensor_group_p2p_shm_and_binomial_broadcast(tmp_path):
    """Verify zero-Gloo CPUTensorGroup for 2-rank P2P (small+SHM+async) and 3-rank broadcast."""
    child_code = "\n".join(
        [
            "import json, os, torch",
            "from datetime import timedelta",
            "from rlinf.scheduler.transport import CPUTensorGroup",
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
            "        # 1) Small inline sync P2P (rank 0 -> rank 1)",
            "        small = torch.arange(32, dtype=torch.int64) if rank == 0 else torch.empty(32, dtype=torch.int64)",
            "        ch = grp.send_channels[0] if rank == 0 else grp.recv_channels[0]",
            "        ch.broadcast(small, src=0, async_op=False)",
            "        assert torch.equal(small, torch.arange(32, dtype=torch.int64))",
            "        # 2) Large SHM async P2P (rank 1 -> rank 0, 256 KiB)",
            "        big = torch.arange(65536, dtype=torch.float32) if rank == 1 else torch.empty(65536, dtype=torch.float32)",
            "        ch2 = grp.send_channels[0] if rank == 1 else grp.recv_channels[0]",
            "        w = ch2.broadcast(big, src=1, async_op=True)",
            "        w.wait()",
            "        assert torch.equal(big, torch.arange(65536, dtype=torch.float32))",
            "        # 3) Non-contiguous view + empty tensor",
            "        nc = torch.arange(24, dtype=torch.float32).reshape(4, 6).t() if rank == 0 else torch.empty(6, 4, dtype=torch.float32)",
            "        ch.broadcast(nc, src=0, async_op=False)",
            "        assert torch.equal(nc, torch.arange(24, dtype=torch.float32).reshape(4, 6).t())",
            "        emp = torch.empty(0, dtype=torch.float32)",
            "        ch.broadcast(emp, src=0, async_op=False)",
            "    else:",
            "        # 3-rank binomial-tree broadcast from src=2",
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
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env_base["PYTHONPATH"] = f"{repo_root}:{env_base.get('PYTHONPATH', '')}".rstrip(":")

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
        for rank, p in enumerate(procs):
            out, err = p.communicate(timeout=30)
            assert p.returncode == 0, f"rank {rank} failed:\n{err}"
            assert f"CPUGROUP_OK_{rank}" in out


def test_direct_tensor_channel_ipc_same_gpu_and_codec_offload():
    backends = DirectTensorBackend.probe_all()
    assert "ccl" in backends and "nccl" in backends and "ipc" in backends
    assert "gloo" not in backends
    if not backends["ipc"].available:
        pytest.skip("Same-host accelerator IPC requires a CUDA/ROCm device")

    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        store_port = int(s.getsockname()[1])

    # Run rank 1 (client) in a separate process on the SAME GPU (cuda:0 -> cuda:0),
    # exercising zero-pickle CUDA IPC + BinaryFrameCodec direct tensor offload.
    child_code = "\n".join(
        [
            "import json, os, torch",
            "from rlinf.scheduler.transport import (",
            "    BinaryFrameCodec, DirectTensorBackend,",
            ")",
            "cfg = json.loads(os.environ['RLINF_DIRECT_TEST_CFG'])",
            "dev = torch.device('cuda:0')",
            "ch = DirectTensorBackend.get('ipc').create_channel(",
            "    role='client', store_host='127.0.0.1', store_port=cfg['port'], device=dev",
            ")",
            "try:",
            "    specs = DirectTensorBackend.deserialize_tensor_specs(cfg['specs'])",
            "    tensors = ch.recv_tensors(specs)",
            "    codec = BinaryFrameCodec()",
            "    decoded = codec.decode(bytes.fromhex(cfg['frame_hex']), direct_tensors=tensors)",
            "    assert decoded['meta'] == 'ipc_ok'",
            "    assert decoded['big'].device == dev",
            "    assert torch.equal(decoded['big'], torch.arange(256, dtype=torch.float32, device=dev).reshape(16, 16))",
            "    assert torch.equal(decoded['small'], torch.tensor([1, 2, 3], dtype=torch.int64))",
            "    print('DIRECT_IPC_OK')",
            "finally:",
            "    ch.close()",
        ]
    )

    dev = torch.device("cuda:0")
    codec = BinaryFrameCodec()
    payload = {
        "meta": "ipc_ok",
        "big": torch.arange(256, dtype=torch.float32, device=dev).reshape(16, 16),
        "small": torch.tensor([1, 2, 3], dtype=torch.int64),
    }

    with codec.encode_frame(
        payload,
        direct_threshold_bytes=512,
        direct_device_type="cuda",
    ) as frame:
        assert len(frame.direct_tensors) == 1
        specs = DirectTensorBackend.serialize_tensor_specs(frame.direct_tensors)
        frame_hex = bytes(
            frame.body if frame.is_contiguous else b"".join(frame.chunks)
        ).hex()
        env = dict(os.environ)
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
        env["RLINF_DIRECT_TEST_CFG"] = json.dumps(
            {"port": store_port, "specs": specs, "frame_hex": frame_hex}
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", child_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )

        server_ch = DirectTensorBackend.get("ipc").create_channel(
            role="server", store_host="127.0.0.1", store_port=store_port, device=dev
        )
        try:
            server_ch.send_tensors(frame.direct_tensors)
        finally:
            server_ch.close()
        out, err = proc.communicate(timeout=20)
        assert proc.returncode == 0, f"Child failed:\n{err}"
        assert "DIRECT_IPC_OK" in out


def _cleanup_procs(procs: list[subprocess.Popen[str]]) -> None:
    for p in procs:
        if p.poll() is None:
            p.kill()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass


def test_direct_tensor_channel_ccl_gpu_to_gpu():
    from rlinf.scheduler.hardware import AcceleratorType, AcceleratorUtil

    backends = DirectTensorBackend.probe_all()
    accel = getattr(torch, "accelerator", None)
    if not backends["ccl"].available or accel is None or accel.device_count() < 2:
        pytest.skip("Requires multi-vendor CCL and >= 2 accelerators")

    accel_type = AcceleratorUtil.get_accelerator_type()
    dev_type = (
        AcceleratorUtil.get_device_type(accel_type)
        if accel_type != AcceleratorType.NO_ACCEL
        else accel.current_accelerator().type
    )

    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        store_port = int(s.getsockname()[1])

    rank_code = "\n".join(
        [
            "import json, os, torch",
            "from rlinf.scheduler.transport import (",
            "    BinaryFrameCodec, DirectTensorBackend,",
            ")",
            "cfg = json.loads(os.environ['RLINF_CCL_TEST_CFG'])",
            "role = cfg['role']",
            "dev = torch.device(cfg['device'])",
            "ch = DirectTensorBackend.get('ccl').create_channel(",
            "    role=role, store_host='127.0.0.1', store_port=cfg['port'], device=dev",
            ")",
            "try:",
            "    codec = BinaryFrameCodec()",
            "    if role == 'server':",
            "        img = torch.arange(64 * 64 * 3, dtype=torch.uint8, device=dev).reshape(1, 64, 64, 3)",
            "        bf16 = torch.full((32, 32), 2.5, dtype=torch.bfloat16, device=dev)",
            "        with codec.encode_frame({'img': img, 'bf16': bf16, 'step': 9}, direct_threshold_bytes=1024, direct_device_type=dev.type) as frame:",
            "            assert len(frame.direct_tensors) == 2",
            "            ch.send_tensors(frame.direct_tensors)",
            "        print('CCL_SERVER_OK')",
            "    else:",
            "        specs = [(torch.uint8, (1, 64, 64, 3)), (torch.bfloat16, (32, 32))]",
            "        tensors = ch.recv_tensors(specs)",
            "        assert tensors[0].device == dev and tensors[1].device == dev",
            "        expected_img = torch.arange(64 * 64 * 3, dtype=torch.uint8, device=dev).reshape(1, 64, 64, 3)",
            "        expected_bf16 = torch.full((32, 32), 2.5, dtype=torch.bfloat16, device=dev)",
            "        assert torch.equal(tensors[0], expected_img)",
            "        assert torch.equal(tensors[1], expected_bf16)",
            "        print('CCL_CLIENT_OK')",
            "finally:",
            "    ch.close()",
        ]
    )

    env_base = dict(os.environ)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env_base["PYTHONPATH"] = f"{repo_root}:{env_base.get('PYTHONPATH', '')}".rstrip(":")

    env_s = dict(env_base)
    env_s["RLINF_CCL_TEST_CFG"] = json.dumps(
        {"role": "server", "port": store_port, "device": f"{dev_type}:0"}
    )
    env_c = dict(env_base)
    env_c["RLINF_CCL_TEST_CFG"] = json.dumps(
        {"role": "client", "port": store_port, "device": f"{dev_type}:1"}
    )

    p_s = subprocess.Popen(
        [sys.executable, "-c", rank_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env_s,
    )
    p_c = subprocess.Popen(
        [sys.executable, "-c", rank_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env_c,
    )
    try:
        out_s, err_s = p_s.communicate(timeout=30)
        out_c, err_c = p_c.communicate(timeout=30)
    finally:
        _cleanup_procs([p_s, p_c])
    assert p_s.returncode == 0, f"CCL server failed:\n{err_s}"
    assert p_c.returncode == 0, f"CCL client failed:\n{err_c}"
    assert "CCL_SERVER_OK" in out_s
    assert "CCL_CLIENT_OK" in out_c


def test_multi_channel_pg_no_accel_uses_zero_gloo_cpu_group(tmp_path):
    """Verify MultiChannelProcessGroup uses CPUTensorGroup (no ProcessGroupGloo) when no_accel_ccl."""
    child_code = "\n".join(
        [
            "import json, logging, os, torch",
            "from types import SimpleNamespace",
            "from rlinf.scheduler.collective.collective_group import CollectiveGroup",
            "from rlinf.scheduler.collective.multi_channel_pg import MultiChannelProcessGroup",
            "from rlinf.scheduler.hardware import AcceleratorType",
            "from rlinf.scheduler.transport import CPUTensorChannel",
            "cfg = json.loads(os.environ['RLINF_MCPG_TEST_CFG'])",
            "rank = cfg['rank']",
            "workers = [",
            "    SimpleNamespace(accelerator_type=AcceleratorType.NO_ACCEL, accelerator_model='CPU', node_ip='127.0.0.1'),",
            "    SimpleNamespace(accelerator_type=AcceleratorType.NO_ACCEL, accelerator_model='CPU', node_ip='127.0.0.1'),",
            "]",
            "pg = MultiChannelProcessGroup(rank, 1, SimpleNamespace(workers=workers), logger=logging.getLogger('test-mcpg'))",
            "pg.init(init_method=cfg['init_method'], world_size=2, rank=rank, group_name='no_gloo_test')",
            "try:",
            "    assert isinstance(pg._send_gloo_process_groups[0], CPUTensorChannel)",
            "    assert isinstance(pg._recv_gloo_process_groups[0], CPUTensorChannel)",
            "    assert isinstance(pg._collective_gloo_process_groups[0], CPUTensorChannel)",
            "    t = torch.arange(32768, dtype=torch.float32) if rank == 0 else torch.empty(32768, dtype=torch.float32)",
            "    if rank == 0:",
            "        w = pg.send(t, CollectiveGroup.CPU, channel_id=0, async_op=True)",
            "    else:",
            "        w = pg.recv(t, CollectiveGroup.CPU, channel_id=0, async_op=True)",
            "    w.wait()",
            "    assert torch.equal(t, torch.arange(32768, dtype=torch.float32))",
            "    b = torch.full((1024,), 9.0) if rank == 1 else torch.empty(1024)",
            "    pg.broadcast(b, CollectiveGroup.CPU, channel_id=0, src=1, async_op=False)",
            "    assert torch.equal(b, torch.full((1024,), 9.0))",
            "    print(f'MCPG_ZERO_GLOO_OK_{rank}')",
            "finally:",
            "    if pg._cpu_group is not None:",
            "        pg._cpu_group.close()",
        ]
    )

    env_base = dict(os.environ)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env_base["PYTHONPATH"] = f"{repo_root}:{env_base.get('PYTHONPATH', '')}".rstrip(":")
    store_file = str(tmp_path / "mcpg_store")
    procs = []
    for rank in (0, 1):
        env = dict(env_base)
        env["RLINF_MCPG_TEST_CFG"] = json.dumps(
            {"rank": rank, "init_method": f"file://{store_file}"}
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
            out, err = p.communicate(timeout=20)
            assert p.returncode == 0, f"rank {rank} failed:\n{err}"
            assert f"MCPG_ZERO_GLOO_OK_{rank}" in out
    finally:
        _cleanup_procs(procs)


def test_binary_stream_concurrent_multiplex_and_pool_reclamation(tmp_path):
    """Verify out-of-order concurrent RPC multiplexing and bounded TensorBufferPool reuse."""
    from rlinf.scheduler.transport import (
        BinaryStreamClient,
        BinaryStreamServer,
        SHMBufferPool,
    )

    async def _run():
        async def _echo(payload: dict) -> dict:
            delay_s = float(payload.get("delay_s", 0.0))
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            tag = int(payload["tag"])
            n_floats = int(payload["n_floats"])
            return {
                "tag": tag,
                "data": torch.full((n_floats,), float(tag), dtype=torch.float32),
            }

        # 1. TCP concurrent out-of-order multiplexing + bounded recv pool reuse
        srv_tcp = BinaryStreamServer({"/echo": _echo}, tcp_host="127.0.0.1", tcp_port=0)
        await srv_tcp.start()
        cli_tcp = BinaryStreamClient(
            tcp_host="127.0.0.1",
            tcp_port=srv_tcp.port,
            recv_pool_bytes=32 * 1024 * 1024,
        )
        try:
            # 16 concurrent calls: even tags are large+slow (1 MiB, 30 ms),
            # odd tags are tiny+fast (64 B, 0 ms) and overtake slow ones.
            coros = [
                cli_tcp.call(
                    "/echo",
                    {
                        "tag": i,
                        "n_floats": 262144 if i % 2 == 0 else 16,
                        "delay_s": 0.03 if i % 2 == 0 else 0.0,
                    },
                )
                for i in range(16)
            ]
            replies = await asyncio.gather(*coros)
            for i, rep in enumerate(replies):
                assert rep["tag"] == i
                expected_n = 262144 if i % 2 == 0 else 16
                assert rep["data"].shape == (expected_n,)
                assert float(rep["data"][0]) == float(i)
                assert float(rep["data"][-1]) == float(i)
            del replies

            # Sustained 15 sequential 4 MiB frames: recv pool must reuse buffers
            # deterministically without growing linearly to 60 MiB.
            for step in range(15):
                rep = await cli_tcp.call(
                    "/echo",
                    {"tag": step + 100, "n_floats": 1024 * 1024, "delay_s": 0.0},
                )
                assert rep["tag"] == step + 100
                assert float(rep["data"][-1]) == float(step + 100)
                del rep
            assert cli_tcp._recv_pool.allocated_bytes <= 16 * 1024 * 1024
            assert cli_tcp._recv_pool.cached_bytes > 0
        finally:
            await cli_tcp.aclose()
            await srv_tcp.stop()

        # 2. UDS + SHM concurrent multiplexing
        shm_pool = SHMBufferPool.create(size_bytes=32 * 1024 * 1024)
        uds_path = tmp_path / "mux.sock"
        srv_uds = BinaryStreamServer(
            {"/echo": _echo},
            uds_path=uds_path,
            shm_pool=shm_pool,
            shm_threshold_bytes=4096,
        )
        await srv_uds.start()
        cli_uds = BinaryStreamClient(uds_path=uds_path)
        try:
            replies = await asyncio.gather(
                *[
                    cli_uds.call(
                        "/echo",
                        {
                            "tag": i,
                            "n_floats": 65536 if i % 2 == 0 else 32,
                            "delay_s": 0.02 if i % 2 == 0 else 0.0,
                        },
                    )
                    for i in range(12)
                ]
            )
            for i, rep in enumerate(replies):
                assert rep["tag"] == i
                assert float(rep["data"][0]) == float(i)
                assert float(rep["data"][-1]) == float(i)
        finally:
            await cli_uds.aclose()
            await srv_uds.stop()
            assert len(shm_pool._allocated) == 0
            shm_pool.close()

    asyncio.run(_run())


def test_binary_stream_abrupt_disconnect_reclaims_shm_and_recovers():
    """Abrupt client disconnect without ack flush must reclaim all server SHM slots."""

    async def _run():
        async def _big_obs(payload, request):
            del request
            step = int(payload["step"])
            return {
                "step": step,
                "img": torch.full((128, 128, 3), step % 251, dtype=torch.uint8),
            }

        srv = HTTPTransportServer(
            host="127.0.0.1",
            port=0,
            shm_pool_bytes=8 * 1024 * 1024,
            shm_threshold_bytes=1024,
        )
        srv.add_frame_route("/obs", _big_obs)
        async with srv:
            # Client 1 receives 3 SHM frames and crashes its raw socket without aclose().
            cli1 = HTTPTransportClient(srv.url)
            r = await cli1.post_frame("/obs", {"step": 1})
            assert cli1.active_transport == "shm"
            assert int(r["img"][0, 0, 0]) == 1
            r2 = await cli1.post_frame("/obs", {"step": 2})
            assert int(r2["img"][0, 0, 0]) == 2
            assert cli1._stream_client is not None
            raw_sock = cli1._stream_client._sock
            assert raw_sock is not None
            import socket

            # Abruptly sever the underlying transport socket without sending
            # any application-level SHM ack flush packet.
            raw_sock.shutdown(socket.SHUT_RDWR)
            raw_sock.close()

            # Wait briefly for server reader thread to observe EOF and release SHM slots.
            deadline = time.monotonic() + 5.0
            assert srv._shm_pool is not None
            while len(srv._shm_pool._allocated) > 0 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert len(srv._shm_pool._allocated) == 0
            await cli1.aclose()

            # Client 2 connects cleanly to the same server after Client 1 crashed.
            async with HTTPTransportClient(srv.url) as cli2:
                r3 = await cli2.post_frame("/obs", {"step": 9})
                assert cli2.active_transport == "shm"
                assert int(r3["img"][0, 0, 0]) == 9
            deadline2 = time.monotonic() + 5.0
            while len(srv._shm_pool._allocated) > 0 and time.monotonic() < deadline2:
                await asyncio.sleep(0.02)
            assert len(srv._shm_pool._allocated) == 0

    asyncio.run(_run())


def test_cpu_tensor_group_bidirectional_stress_all_dtypes_and_4rank_broadcast(tmp_path):
    """Stress real multi-process CPUTensorGroup across concurrent P2P, 4-rank broadcast, and forced TCP."""
    child_code = "\n".join(
        [
            "import json, os, threading, torch",
            "from datetime import timedelta",
            "from rlinf.scheduler.transport import CPUTensorGroup",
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
            "    # Simulate cross-host endpoints by giving each rank a distinct host_id.",
            "    for r, ep in grp._peer_endpoints.items():",
            "        ep['host_id'] = f'fake-host-{r}'",
            "        ep['uds'] = None",
            "try:",
            "    if mode in ('bidir_p2p', 'force_tcp'):",
            "        # Concurrent bidirectional send+recv across diverse dtypes, shapes, and SHM/inline.",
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
            "                    # Mix async_op=True followed by sync op to verify FIFO drain.",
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
            "        # Rotate src across all 4 ranks for both inline (1 KiB) and SHM (512 KiB).",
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
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env_base["PYTHONPATH"] = f"{repo_root}:{env_base.get('PYTHONPATH', '')}".rstrip(":")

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
    """Abrupt peer exit must fail pending async recv work promptly and fire done callbacks."""
    child_code = "\n".join(
        [
            "import json, os, time, torch",
            "from datetime import timedelta",
            "from rlinf.scheduler.transport import CPUTensorGroup",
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
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env_base["PYTHONPATH"] = f"{repo_root}:{env_base.get('PYTHONPATH', '')}".rstrip(":")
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


def test_collective_object_wire_uses_zero_pickle_and_falls_back_cleanly():
    """Verify CollectiveGroup metadata encodes as zero-pickle RLF1 and falls back for custom classes."""
    import uuid

    from rlinf.scheduler.cluster.utils import TensorPlaceholder
    from rlinf.scheduler.collective.collective_group import CollectiveGroup
    from rlinf.scheduler.collective.tensor_compression import (
        TensorCompressionWireMetadata,
    )

    cg = object.__new__(CollectiveGroup)
    meta = {
        "meta": [(torch.Size([4, 8]), torch.bfloat16), (torch.Size([2]), torch.int64)],
        "pb": {"msg_id": uuid.uuid4().int, "neg_big": -(1 << 130)},
        "cpu_tensor_mask": [True, False],
        "compression": TensorCompressionWireMetadata(
            codec="lz4", compressed_numel=(512, None)
        ),
        "placeholder": TensorPlaceholder(index=3),
    }
    raw_t, raw_sz = cg._object_to_tensor(meta, "cpu")
    assert bytes(raw_t[:4].tolist()) == b"RLF1"
    restored = cg._tensor_to_object(raw_t, raw_sz)
    assert restored == meta
    assert isinstance(restored["meta"][0][0], torch.Size)
    assert restored["meta"][0][1] is torch.bfloat16

    # Arbitrary custom class must transparently fall back to PKL1 and round-trip.
    custom = {1, 2, 3}  # Python set is intentionally unsupported in RLF1
    pkl_t, pkl_sz = cg._object_to_tensor(custom, "cpu")
    assert bytes(pkl_t[:4].tolist()) == b"PKL1"
    assert cg._tensor_to_object(pkl_t, pkl_sz) == custom


def test_direct_ipc_same_gpu_and_cross_gpu_multi_round_stress():
    """Stress zero-pickle IPCDirectBackend across 10 rounds on same GPU and cross GPU."""
    backends = DirectTensorBackend.probe_all()
    accel = getattr(torch, "accelerator", None)
    if not backends["ipc"].available or accel is None:
        pytest.skip("Requires CUDA/ROCm accelerator for IPC stress test")

    import socket

    dev_type = accel.current_accelerator().type
    pairs = [(f"{dev_type}:0", f"{dev_type}:0")]
    if accel.device_count() >= 2:
        pairs.append((f"{dev_type}:0", f"{dev_type}:1"))

    rank_code = "\n".join(
        [
            "import json, os, torch",
            "from rlinf.scheduler.transport import DirectTensorBackend",
            "cfg = json.loads(os.environ['RLINF_IPC_STRESS_CFG'])",
            "role = cfg['role']",
            "dev = torch.device(cfg['device'])",
            "ch = DirectTensorBackend.get('ipc').create_channel(",
            "    role=role, store_host='127.0.0.1', store_port=cfg['port'], device=dev",
            ")",
            "try:",
            "    for step in range(10):",
            "        expected = [",
            "            torch.full((64, 64), float(step + 1), dtype=torch.float32, device=dev),",
            "            torch.full((32, 32), float(step + 0.5), dtype=torch.bfloat16, device=dev),",
            "            torch.full((16, 16, 3), step % 251, dtype=torch.uint8, device=dev),",
            "            torch.empty(0, dtype=torch.float32, device=dev),",
            "            torch.arange(24, dtype=torch.float32, device=dev).reshape(4, 6).t() + step,",
            "        ]",
            "        if role == 'server':",
            "            ch.send_tensors(expected)",
            "        else:",
            "            specs = [(t.dtype, tuple(t.shape)) for t in expected]",
            "            recved = ch.recv_tensors(specs)",
            "            for got, exp in zip(recved, expected):",
            "                assert got.device == dev",
            "                assert torch.equal(got, exp)",
            "    print(f'IPC_STRESS_OK_{role}')",
            "finally:",
            "    ch.close()",
        ]
    )

    env_base = dict(os.environ)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env_base["PYTHONPATH"] = f"{repo_root}:{env_base.get('PYTHONPATH', '')}".rstrip(":")

    for srv_dev, cli_dev in pairs:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        p_s = subprocess.Popen(
            [sys.executable, "-c", rank_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=dict(
                env_base,
                RLINF_IPC_STRESS_CFG=json.dumps(
                    {"role": "server", "port": port, "device": srv_dev}
                ),
            ),
        )
        p_c = subprocess.Popen(
            [sys.executable, "-c", rank_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=dict(
                env_base,
                RLINF_IPC_STRESS_CFG=json.dumps(
                    {"role": "client", "port": port, "device": cli_dev}
                ),
            ),
        )
        try:
            out_s, err_s = p_s.communicate(timeout=30)
            out_c, err_c = p_c.communicate(timeout=30)
        finally:
            _cleanup_procs([p_s, p_c])
        assert p_s.returncode == 0, f"IPC server ({srv_dev}) failed:\n{err_s}"
        assert p_c.returncode == 0, f"IPC client ({cli_dev}) failed:\n{err_c}"
        assert "IPC_STRESS_OK_server" in out_s
        assert "IPC_STRESS_OK_client" in out_c


def test_binary_stream_large_ndarray_no_use_after_free():
    """Large (>16 KiB) NumPy replies must keep pooled receive buffers alive until freed."""
    import gc

    from rlinf.scheduler.transport import BinaryStreamClient, BinaryStreamServer

    async def _run():
        async def _arr(payload: dict) -> dict:
            val = float(payload["val"])
            return {"arr": np.full((16384,), val, dtype=np.float32)}  # 64 KiB > 16 KiB

        srv = BinaryStreamServer({"/arr": _arr}, tcp_host="127.0.0.1", tcp_port=0)
        await srv.start()
        cli = BinaryStreamClient(
            tcp_host="127.0.0.1",
            tcp_port=srv.port,
            recv_pool_bytes=4 * 1024 * 1024,
        )
        try:
            r1 = await cli.call("/arr", {"val": 1.0})
            r2 = await cli.call("/arr", {"val": 2.0})
            r3 = await cli.call("/arr", {"val": 3.0})
            # All 3 held NumPy arrays must retain their distinct contents without UAF.
            assert np.all(r1["arr"] == 1.0)
            assert np.all(r2["arr"] == 2.0)
            assert np.all(r3["arr"] == 3.0)
            # Once released and GC'd, pooled buffers return to the cache.
            del r1, r2, r3
            gc.collect()
            assert cli._recv_pool.cached_bytes > 0
        finally:
            await cli.aclose()
            await srv.stop()

    asyncio.run(_run())


def test_cpu_tensor_group_tcp_4rank_multi_iter_init_sync_ack_and_grad():
    """Verify multi-iter 4-rank tcp:// init stability, sync_ack rendezvous, and requires_grad recv."""
    import socket

    child_code = "\n".join(
        [
            "import json, os, time, torch",
            "from datetime import timedelta",
            "from rlinf.scheduler.transport import CPUTensorGroup",
            "cfg = json.loads(os.environ['RLINF_TCP4_CFG'])",
            "rank = cfg['rank']",
            "grp = CPUTensorGroup.from_init_method(",
            "    init_method=cfg['init_method'],",
            "    rank=rank,",
            "    world_size=4,",
            "    num_channels=1,",
            "    group_name=cfg['name'],",
            "    timeout=timedelta(seconds=20),",
            ")",
            "try:",
            "    # 1. Non-contiguous requires_grad=True broadcast recv.",
            "    src_t = torch.arange(24, dtype=torch.float32).reshape(4, 6).t()",
            "    buf = src_t.clone() if rank == 0 else torch.empty(4, 6, dtype=torch.float32).t().requires_grad_(True)",
            "    grp.collective_channels[0].broadcast(buf, src=0, async_op=False, sync_ack=True)",
            "    assert torch.equal(buf.detach(), src_t)",
            "    assert (rank == 0) or buf.requires_grad",
            "    # 2. Verify sync_ack blocks sender until peer actually receives.",
            "    if rank == 0:",
            "        t0 = time.monotonic()",
            "        grp.collective_channels[0].broadcast(torch.tensor(7, dtype=torch.int64), src=0, sync_ack=True)",
            "        dt = time.monotonic() - t0",
            "        assert dt >= 0.08, f'sync_ack returned too early ({dt:.4f}s)'",
            "    else:",
            "        if rank == 1:",
            "            time.sleep(0.1)",
            "        z = torch.empty((), dtype=torch.int64)",
            "        grp.collective_channels[0].broadcast(z, src=0)",
            "        assert int(z.item()) == 7",
            "    print(f'TCP4_OK_{rank}')",
            "finally:",
            "    grp.close()",
        ]
    )

    env_base = dict(os.environ)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env_base["PYTHONPATH"] = f"{repo_root}:{env_base.get('PYTHONPATH', '')}".rstrip(":")

    for it in range(3):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        procs = []
        for rank in range(4):
            env = dict(env_base)
            env["RLINF_TCP4_CFG"] = json.dumps(
                {
                    "rank": rank,
                    "name": f"tcp4_iter_{it}",
                    "init_method": f"tcp://127.0.0.1:{port}",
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
                assert p.returncode == 0, f"iter {it} rank {rank} failed:\n{err}"
                assert f"TCP4_OK_{rank}" in out
        finally:
            _cleanup_procs(procs)


def test_collective_object_wire_preserves_subclasses_tuple_keys_and_tensor_metadata():
    """CollectiveGroup._object_to_tensor must preserve tuple keys, subclasses, and requires_grad."""
    from collections import OrderedDict, defaultdict
    from enum import IntEnum
    from typing import NamedTuple

    from rlinf.scheduler.collective.collective_group import CollectiveGroup
    from rlinf.scheduler.hardware import AcceleratorType

    class _Point(NamedTuple):
        x: int
        y: int

    class _Status(IntEnum):
        READY = 1

    cg = object.__new__(CollectiveGroup)

    # 1. Tuple-keyed dict must fall back cleanly to PKL1 instead of crashing on decode.
    tuple_key_dict = {(0, 1): "hello", (2, 3): "world"}
    raw_t, raw_sz = cg._object_to_tensor(tuple_key_dict, "cpu")
    assert bytes(raw_t[:4].tolist()) == b"PKL1"
    assert cg._tensor_to_object(raw_t, raw_sz) == tuple_key_dict

    # 2. Subclasses must preserve exact Python types (NamedTuple, defaultdict, OrderedDict, Enum).
    dd = defaultdict(int, {"a": 1})
    od = OrderedDict([("b", 2), ("a", 1)])
    for obj in (_Point(3, 4), dd, od, _Status.READY, AcceleratorType.NV_GPU):
        t, sz = cg._object_to_tensor(obj, "cpu")
        assert bytes(t[:4].tolist()) == b"PKL1"
        restored = cg._tensor_to_object(t, sz)
        assert type(restored) is type(obj)
        assert restored == obj

    # 3. Tensor with requires_grad=True must preserve requires_grad via PKL1.
    grad_t = torch.ones(4, dtype=torch.float32, requires_grad=True)
    t, sz = cg._object_to_tensor({"w": grad_t}, "cpu")
    assert bytes(t[:4].tolist()) == b"PKL1"
    restored_grad = cg._tensor_to_object(t, sz)["w"]
    assert restored_grad.requires_grad is True
    assert torch.equal(restored_grad.detach(), grad_t.detach())

    # 4. BinaryFrameCodec directly rejects unhashable/tuple dict keys cleanly.
    with pytest.raises(TypeError, match="scalar dict keys"):
        BinaryFrameCodec().encode({(0, 1): "bad"})


def test_binary_frame_rejects_shm_marker_on_untrusted_tcp_and_http():
    """Untrusted TCP and HTTP endpoints must reject crafted SHM markers (allow_shm=False)."""
    from rlinf.scheduler.transport import BinaryStreamServer

    codec = BinaryFrameCodec()
    with SHMBufferPool.create(size_bytes=64 * 1024) as pool:
        secret = torch.full((2048,), 42.0, dtype=torch.float32)
        with codec.encode_frame(
            {"secret": secret}, shm_pool=pool, shm_threshold_bytes=1024
        ) as frame:
            crafted = bytes(
                frame.body if frame.is_contiguous else b"".join(frame.chunks)
            )
            assert len(frame.shm_refs) == 1

            # 1. Direct decode with default allow_shm=False must reject.
            with pytest.raises(ValueError, match="Refusing SHM"):
                codec.decode(crafted)

            # 2. Direct decode with allow_shm=True succeeds on trusted local path.
            ok = codec.decode(crafted, allow_shm=True)
            assert torch.equal(ok["secret"], secret)

            # 3. Remote HTTP and TCP BinaryStreamServer must both reject crafted SHM frames.
            async def _run():
                async def _echo(payload, request=None):
                    del request
                    return payload

                srv_http = HTTPTransportServer(host="127.0.0.1", port=0)
                srv_http.add_frame_route("/echo", _echo)
                async with srv_http:
                    import aiohttp

                    async with aiohttp.ClientSession() as sess:
                        async with sess.post(
                            f"{srv_http.url}/echo",
                            data=crafted,
                            headers={"Content-Type": BinaryFrameCodec.CONTENT_TYPE},
                        ) as resp:
                            assert resp.status >= 400

                srv_tcp = BinaryStreamServer(
                    {"/echo": _echo}, tcp_host="127.0.0.1", tcp_port=0
                )
                await srv_tcp.start()
                try:
                    import socket
                    import struct

                    def _send_raw_tcp() -> tuple[int, int, str]:
                        path_b = b"/echo"
                        hdr = struct.pack(
                            "<IIBH", len(path_b) + len(crafted), 1, 0, len(path_b)
                        )
                        with socket.create_connection(
                            ("127.0.0.1", srv_tcp.port), timeout=5.0
                        ) as s:
                            s.sendall(hdr + path_b + crafted)
                            reply_hdr = s.recv(11)
                            body_len, req_id, flags, _ = struct.unpack(
                                "<IIBH", reply_hdr
                            )
                            err_msg = s.recv(body_len).decode("utf-8", errors="replace")
                            return req_id, flags, err_msg

                    req_id, flags, err_msg = await asyncio.to_thread(_send_raw_tcp)
                    assert req_id == 1
                    assert flags & 0x01  # _FLAG_ERROR
                    assert "Refusing SHM" in err_msg
                finally:
                    await srv_tcp.stop()

            asyncio.run(_run())
            for ref in frame.shm_refs:
                pool.release(ref)


def test_binary_stream_shm_reclamation_on_timeout_and_mid_handler_disconnect(tmp_path):
    """Server SHM slots must never leak on client RPC timeout or disconnect mid-handler."""
    import socket

    from rlinf.scheduler.transport import BinaryStreamClient, BinaryStreamServer

    async def _run():
        handler_entered = asyncio.Event()
        release_handler = asyncio.Event()

        async def _slow_obs(payload: dict) -> dict:
            if payload.get("wait_event"):
                handler_entered.set()
                await release_handler.wait()
            else:
                await asyncio.sleep(float(payload.get("delay_s", 0.0)))
            return {"img": torch.full((64, 64, 3), 7, dtype=torch.uint8)}

        shm_pool = SHMBufferPool.create(size_bytes=8 * 1024 * 1024)
        uds_path = tmp_path / "reclaim.sock"
        srv = BinaryStreamServer(
            {"/obs": _slow_obs},
            uds_path=uds_path,
            shm_pool=shm_pool,
            shm_threshold_bytes=1024,
        )
        await srv.start()
        try:
            # Case A: Client RPC times out before reply arrives; discarded reply's SHM
            # ref must still be queued and acked on the next call.
            cli_a = BinaryStreamClient(uds_path=uds_path)
            try:
                with pytest.raises(asyncio.TimeoutError):
                    await cli_a.call("/obs", {"delay_s": 0.12}, timeout_s=0.03)
                # Wait for the late reply to reach client's reader thread and queue ack.
                await asyncio.sleep(0.2)
                # Next RPC piggybacks the ack and frees the timed-out reply's slot.
                r = await cli_a.call("/obs", {"delay_s": 0.0}, timeout_s=5.0)
                assert int(r["img"][0, 0, 0]) == 7
            finally:
                await cli_a.aclose()

            deadline = time.monotonic() + 5.0
            while len(shm_pool._allocated) > 0 and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert len(shm_pool._allocated) == 0

            # Case B: Client disconnects while server handler is mid-flight BEFORE
            # encoding the SHM reply; server must release immediately on send abort.
            cli_b = BinaryStreamClient(uds_path=uds_path)
            call_task = asyncio.create_task(
                cli_b.call("/obs", {"wait_event": True}, timeout_s=5.0)
            )
            await asyncio.wait_for(handler_entered.wait(), timeout=5.0)
            raw_sock = cli_b._sock
            assert raw_sock is not None
            raw_sock.shutdown(socket.SHUT_RDWR)
            raw_sock.close()
            with pytest.raises((ConnectionError, OSError, asyncio.CancelledError)):
                await call_task
            await cli_b.aclose()
            # Let server reader observe EOF, then unblock handler to encode SHM reply.
            await asyncio.sleep(0.05)
            release_handler.set()
            deadline2 = time.monotonic() + 5.0
            while len(shm_pool._allocated) > 0 and time.monotonic() < deadline2:
                await asyncio.sleep(0.02)
            assert len(shm_pool._allocated) == 0
        finally:
            await srv.stop()
            assert len(shm_pool._allocated) == 0
            shm_pool.close()

    asyncio.run(_run())


def test_binary_stream_client_dead_socket_recovery_and_host_id():
    """Dead BinaryStreamClient sockets must fail promptly, reconnect cleanly, and scope host IDs."""
    from rlinf.scheduler.transport import (
        BinaryStreamClient,
        BinaryStreamServer,
        SocketStreamIO,
    )

    host_id = SocketStreamIO.get_host_id()
    assert len(host_id) > 0
    if os.path.exists("/proc/self/ns/ipc"):
        assert "ipc=" in host_id
    if os.path.exists("/proc/self/ns/net"):
        assert "net=" in host_id

    async def _run():
        async def _ping(payload: dict) -> dict:
            return {"pong": payload["n"]}

        srv = BinaryStreamServer({"/ping": _ping}, tcp_host="127.0.0.1", tcp_port=0)
        await srv.start()
        cli = BinaryStreamClient(tcp_host="127.0.0.1", tcp_port=srv.port)
        try:
            assert (await cli.call("/ping", {"n": 1}))["pong"] == 1
            # Simulate abrupt server-side drop of active connection.
            with srv._conn_lock:
                for conn in list(srv._active_conns):
                    conn.shutdown(2)
            # Wait for reader thread to detect EOF and clear _sock.
            deadline = time.monotonic() + 5.0
            while cli._sock is not None and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert cli._sock is None
            # Next call must automatically reconnect instead of hanging on a dead socket.
            assert (await cli.call("/ping", {"n": 2}, timeout_s=5.0))["pong"] == 2
        finally:
            await cli.aclose()
            await srv.stop()

    asyncio.run(_run())


def test_http_transport_auto_gpu_upgrade_ipc_and_ccl(tmp_path):
    """HTTPTransportClient(transport='auto') upgrades GPU RPCs to IPC (same GPU) or CCL (cross GPU)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for live HTTPTransport direct GPU upgrade")

    server_script = tmp_path / "gpu_http_srv.py"
    server_script.write_text(
        "\n".join(
            [
                "import asyncio, json, os, signal, sys, torch",
                "from rlinf.scheduler.transport import HTTPTransportServer",
                "async def main():",
                "    dev = torch.device('cuda:0')",
                "    torch.cuda.set_device(dev)",
                "    srv = HTTPTransportServer(host='127.0.0.1', port=0, direct_device=dev)",
                "    async def _echo(payload, request):",
                "        del request",
                "        return {",
                "            'tag': payload['tag'],",
                "            'tensor': payload['tensor'] + 1.0,",
                "            'on_cuda': payload['tensor'].is_cuda,",
                "        }",
                "    async def _gpu_obs(payload, request):",
                "        del request",
                "        step = int(payload['step'])",
                "        return {'step': step, 'obs': torch.full((256, 256), float(step), device=dev)}",
                "    async def _cpu_echo(payload, request):",
                "        del request",
                "        return {'v': payload['v'] + 1}",
                "    srv.add_frame_route('/echo', _echo)",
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
                "from rlinf.scheduler.transport import HTTPTransportClient",
                "async def main():",
                "    url = sys.argv[1]",
                "    expected_backend = sys.argv[2]",
                "    dev = torch.device('cuda:0')",
                "    torch.cuda.set_device(dev)",
                "    # 1. CPU-only client never opens a GPU direct channel.",
                "    async with HTTPTransportClient(url, transport='auto') as cpu_cli:",
                "        r_cpu = await cpu_cli.post_frame('/cpu_echo', {'v': torch.ones(1024)})",
                "        assert not r_cpu['v'].is_cuda",
                "        assert cpu_cli.active_direct_backend is None",
                "    # 2. Request+response GPU tensors upgrade on call #1.",
                "    async with HTTPTransportClient(url, transport='auto', direct_device=dev) as cli:",
                "        src = torch.arange(131072, dtype=torch.float32, device=dev)",
                "        rep = await cli.post_frame('/echo', {'tag': 7, 'tensor': src})",
                "        assert cli.active_direct_backend == expected_backend, (",
                "            f'expected {expected_backend}, got {cli.active_direct_backend}'",
                "        )",
                "        assert rep['tag'] == 7 and rep['on_cuda'] is True",
                "        assert rep['tensor'].is_cuda",
                "        assert torch.equal(rep['tensor'], src + 1.0)",
                "    # 3. CPU request -> GPU response upgrades via FLAG_GPU_HINT on call #2.",
                "    async with HTTPTransportClient(url, transport='auto', direct_device=dev) as obs_cli:",
                "        r1 = await obs_cli.post_frame('/gpu_obs', {'step': 1})",
                "        assert r1['step'] == 1",
                "        assert float(r1['obs'][0, 0]) == 1.0",
                "        r2 = await obs_cli.post_frame('/gpu_obs', {'step': 2})",
                "        assert obs_cli.active_direct_backend == expected_backend",
                "        assert r2['obs'].is_cuda",
                "        assert float(r2['obs'][0, 0]) == 2.0",
                "    print(json.dumps({'ok': True, 'backend': expected_backend}), flush=True)",
                "asyncio.run(main())",
            ]
        ),
        encoding="utf-8",
    )

    def _run_pair(server_gpu: str, client_gpu: str, expected_backend: str) -> None:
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
            ready_line = srv_proc.stdout.readline()
            assert ready_line, (
                f"Server failed to start: {srv_proc.stderr.read() if srv_proc.stderr else ''}"
            )
            url = json.loads(ready_line)["url"]
            res = subprocess.run(
                [sys.executable, str(client_script), url, expected_backend],
                env=cli_env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            assert res.returncode == 0, (
                f"Client failed ({expected_backend}): stdout={res.stdout}\nstderr={res.stderr}"
            )
        finally:
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv_proc.kill()
                srv_proc.wait(timeout=5)

    # Same physical GPU across two processes -> auto selects CUDA IPC.
    _run_pair("0", "0", "ipc")
    # Different physical GPUs across two processes -> auto selects CCL (NCCL).
    if torch.cuda.device_count() >= 2:
        _run_pair("0", "1", "ccl")
