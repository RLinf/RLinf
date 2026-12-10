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

import numpy as np
import pytest
import torch
from aiohttp import web

from rlinf.scheduler.transport import (
    BinaryFrameCodec,
    BinaryWebSocket,
    HTTPTransportClient,
    HTTPTransportServer,
    SHMBufferPool,
    StagingRingBuffer,
    TransportError,
    probe_direct_backends,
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

    from rlinf.scheduler.transport import register_wire_dataclass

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
    @register_wire_dataclass(name="test.global_meta_v1", force=True)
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
    backends = probe_direct_backends()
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
            "    BinaryFrameCodec, deserialize_tensor_specs, get_direct_backend,",
            ")",
            "cfg = json.loads(os.environ['RLINF_DIRECT_TEST_CFG'])",
            "dev = torch.device('cuda:0')",
            "ch = get_direct_backend('ipc').create_channel(",
            "    role='client', store_host='127.0.0.1', store_port=cfg['port'], device=dev",
            ")",
            "try:",
            "    specs = deserialize_tensor_specs(cfg['specs'])",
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

    from rlinf.scheduler.transport import get_direct_backend, serialize_tensor_specs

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
        specs = serialize_tensor_specs(frame.direct_tensors)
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

        server_ch = get_direct_backend("ipc").create_channel(
            role="server", store_host="127.0.0.1", store_port=store_port, device=dev
        )
        try:
            server_ch.send_tensors(frame.direct_tensors)
        finally:
            server_ch.close()
        out, err = proc.communicate(timeout=20)
        assert proc.returncode == 0, f"Child failed:\n{err}"
        assert "DIRECT_IPC_OK" in out


def test_direct_tensor_channel_ccl_gpu_to_gpu():
    backends = probe_direct_backends()
    accel = getattr(torch, "accelerator", None)
    if not backends["ccl"].available or accel is None or accel.device_count() < 2:
        pytest.skip("Requires multi-vendor CCL and >= 2 accelerators")

    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        store_port = int(s.getsockname()[1])

    rank_code = "\n".join(
        [
            "import json, os, torch",
            "from rlinf.scheduler.transport import (",
            "    BinaryFrameCodec, get_direct_backend,",
            ")",
            "cfg = json.loads(os.environ['RLINF_CCL_TEST_CFG'])",
            "role = cfg['role']",
            "dev = torch.device(cfg['device'])",
            "ch = get_direct_backend('ccl').create_channel(",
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
        {"role": "server", "port": store_port, "device": "cuda:0"}
    )
    env_c = dict(env_base)
    env_c["RLINF_CCL_TEST_CFG"] = json.dumps(
        {"role": "client", "port": store_port, "device": "cuda:1"}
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
    out_s, err_s = p_s.communicate(timeout=30)
    out_c, err_c = p_c.communicate(timeout=30)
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
    for rank, p in enumerate(procs):
        out, err = p.communicate(timeout=20)
        assert p.returncode == 0, f"rank {rank} failed:\n{err}"
        assert f"MCPG_ZERO_GLOO_OK_{rank}" in out
