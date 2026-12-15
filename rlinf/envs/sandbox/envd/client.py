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

"""Async Unix Domain Socket client for the minimal Rust ``rlinf-envd`` daemon."""

from __future__ import annotations

import asyncio
import struct
from pathlib import Path
from typing import ClassVar

from ..base import ExecResult


class EnvdClient:
    """Binary UDS client speaking the ``rlinf-envd`` protocol."""

    OP_HEALTH: ClassVar[int] = 0x01
    OP_EXEC: ClassVar[int] = 0x02
    OP_FS_PUT: ClassVar[int] = 0x03
    OP_FS_GET: ClassVar[int] = 0x04
    OP_RESET: ClassVar[int] = 0x05
    OP_SHUTDOWN: ClassVar[int] = 0x06
    OP_TUNNEL: ClassVar[int] = 0x07
    STATUS_OK: ClassVar[int] = 0x00

    def __init__(
        self, uds_path: str | Path, *, default_timeout_s: float = 60.0
    ) -> None:
        self.uds_path = Path(uds_path)
        self._default_timeout_s = default_timeout_s

    async def _roundtrip(
        self,
        opcode: int,
        payload: bytes = b"",
        *,
        timeout_s: float | None = None,
    ) -> bytes:
        effective_timeout = self._default_timeout_s if timeout_s is None else timeout_s

        async def _io() -> bytes:
            reader, writer = await asyncio.open_unix_connection(str(self.uds_path))
            try:
                body = bytes([opcode]) + payload
                writer.write(struct.pack("<I", len(body)) + body)
                await writer.drain()
                raw_len = await reader.readexactly(4)
                resp_len = struct.unpack("<I", raw_len)[0]
                return await reader.readexactly(resp_len)
            finally:
                writer.close()
                await writer.wait_closed()

        return await asyncio.wait_for(_io(), timeout=effective_timeout)

    @classmethod
    def _check_status(cls, resp: bytes) -> memoryview:
        if not resp:
            raise RuntimeError("Empty response from rlinf-envd.")
        if resp[0] == cls.STATUS_OK:
            return memoryview(resp)[1:]
        if len(resp) < 5:
            raise RuntimeError("Malformed error response from rlinf-envd.")
        err_len = struct.unpack_from("<I", resp, 1)[0]
        err_msg = bytes(resp[5 : 5 + err_len]).decode("utf-8", errors="replace")
        raise RuntimeError(f"rlinf-envd error: {err_msg}")

    async def wait_ready(self, *, timeout_s: float = 10.0) -> bool:
        """Poll ``health`` until ``rlinf-envd`` accepts UDS connections."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        while loop.time() < deadline:
            if self.uds_path.exists() and await self.health():
                return True
            await asyncio.sleep(0.02)
        return False

    async def health(self) -> bool:
        """Return ``True`` if ``rlinf-envd`` responds with OK."""
        try:
            resp = await self._roundtrip(self.OP_HEALTH, timeout_s=2.0)
            self._check_status(resp)
            return True
        except (OSError, EOFError, asyncio.TimeoutError):
            return False

    async def exec(
        self,
        command: str,
        *,
        timeout_s: float = 30.0,
        cwd: str = "",
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Execute ``command`` via ``/bin/sh -c`` inside the sandbox."""
        loop = asyncio.get_running_loop()
        start = loop.time()
        cwd_b = cwd.encode("utf-8")
        cmd_b = command.encode("utf-8")
        timeout_ms = max(1, int(timeout_s * 1000))
        parts = [
            struct.pack("<III", timeout_ms, len(cwd_b), len(cmd_b)),
            cwd_b,
            cmd_b,
        ]
        if env:
            parts.append(struct.pack("<I", len(env)))
            for k, v in env.items():
                kb = str(k).encode("utf-8")
                vb = str(v).encode("utf-8")
                parts.append(struct.pack("<II", len(kb), len(vb)))
                parts.append(kb)
                parts.append(vb)
        payload = b"".join(parts)
        resp = await self._roundtrip(self.OP_EXEC, payload, timeout_s=timeout_s + 5.0)
        body = self._check_status(resp)
        if len(body) < 13:
            raise RuntimeError(
                f"Truncated exec response from rlinf-envd: got {len(body)} bytes."
            )
        exit_code, timed_out, out_len, err_len = struct.unpack_from("<iBII", body, 0)
        offset = 13
        if offset + out_len + err_len > len(body):
            raise RuntimeError("Corrupt exec response lengths from rlinf-envd.")
        stdout = bytes(body[offset : offset + out_len]).decode(
            "utf-8", errors="replace"
        )
        offset += out_len
        stderr = bytes(body[offset : offset + err_len]).decode(
            "utf-8", errors="replace"
        )
        return ExecResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=bool(timed_out),
            duration_s=loop.time() - start,
        )

    async def put_file(self, path: str, content: bytes) -> None:
        """Write raw bytes to ``path`` inside the sandbox workspace."""
        path_b = path.encode("utf-8")
        payload = struct.pack("<II", len(path_b), len(content)) + path_b + content
        resp = await self._roundtrip(self.OP_FS_PUT, payload)
        self._check_status(resp)

    async def get_file(self, path: str) -> bytes:
        """Read raw bytes from ``path`` inside the sandbox workspace."""
        path_b = path.encode("utf-8")
        payload = struct.pack("<I", len(path_b)) + path_b
        resp = await self._roundtrip(self.OP_FS_GET, payload)
        body = self._check_status(resp)
        if len(body) < 4:
            raise RuntimeError("Truncated fs_get response from rlinf-envd.")
        data_len = struct.unpack_from("<I", body, 0)[0]
        return bytes(body[4 : 4 + data_len])

    async def tunnel(
        self,
        port: int,
        request_bytes: bytes,
        *,
        timeout_s: float = 10.0,
    ) -> bytes:
        """Forward a raw TCP/HTTP payload to ``127.0.0.1:<port>`` inside the guest."""
        if not (1 <= port <= 65535):
            raise ValueError(f"Expected port in 1..65535, got {port}.")
        timeout_ms = max(100, int(timeout_s * 1000))
        payload = (
            struct.pack("<HII", port, timeout_ms, len(request_bytes)) + request_bytes
        )
        resp = await self._roundtrip(self.OP_TUNNEL, payload, timeout_s=timeout_s + 2.0)
        body = self._check_status(resp)
        if len(body) < 4:
            raise RuntimeError("Truncated tunnel response from rlinf-envd.")
        resp_len = struct.unpack_from("<I", body, 0)[0]
        return bytes(body[4 : 4 + resp_len])

    async def reset(self) -> None:
        """Clear transient workspace files and reap stray children inside the guest."""
        resp = await self._roundtrip(self.OP_RESET)
        self._check_status(resp)

    async def shutdown(self) -> None:
        """Ask ``rlinf-envd`` to exit cleanly."""
        resp = await self._roundtrip(self.OP_SHUTDOWN, timeout_s=5.0)
        self._check_status(resp)
