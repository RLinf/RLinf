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
            obs = payload["action"] * 2.0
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
