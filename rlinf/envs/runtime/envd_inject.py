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

"""Zero-image-modification ``rlinf-envd`` injection artifacts for L3 VMs.

Builds self-contained Linux ``initramfs`` overlays (SVR4 ``newc`` cpio.gz) for
direct-kernel microVMs and cloud-init NoCloud ``cidata`` ISO9660 seed images
for firmware-booted cloud/desktop qcow2 images with zero external host tools.
"""

from __future__ import annotations

import gzip
import json
import shlex
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from ..tuning import LaunchPlan


class InitramfsBuilder:
    """Pure-Python Linux SVR4 ``newc`` cpio.gz initramfs builder."""

    MAGIC: ClassVar[bytes] = b"070701"
    MODE_DIR: ClassVar[int] = 0o040755
    MODE_EXEC: ClassVar[int] = 0o100755
    MODE_FILE: ClassVar[int] = 0o100644

    @classmethod
    def _encode_entry(
        cls,
        name: str,
        data: bytes,
        *,
        mode: int,
        ino: int,
    ) -> bytes:
        name_bytes = name.encode("utf-8") + b"\x00"
        namesize = len(name_bytes)
        filesize = len(data)
        header = (
            f"070701"
            f"{ino:08x}"
            f"{mode:08x}"
            f"{0:08x}"
            f"{0:08x}"
            f"{1:08x}"
            f"{0:08x}"
            f"{filesize:08x}"
            f"{0:08x}"
            f"{0:08x}"
            f"{0:08x}"
            f"{0:08x}"
            f"{namesize:08x}"
            f"{0:08x}"
        ).encode("ascii")
        head_pad = (-((len(header) + namesize) % 4)) % 4
        data_pad = (-(filesize % 4)) % 4
        return header + name_bytes + (b"\x00" * head_pad) + data + (b"\x00" * data_pad)

    @classmethod
    def render_init_script(
        cls,
        *,
        vsock_port: int = 52026,
        workspace: str = "/workspace",
        root_device: str = "/dev/vda",
    ) -> bytes:
        """Build the init wrapper installing ``rlinf-envd`` before pivoting to rootfs."""
        q_ws = shlex.quote(workspace)
        q_dev = shlex.quote(root_device)
        ws_rel = workspace.lstrip("/")
        q_root_ws = shlex.quote(f"/mnt/root/{ws_rel}" if ws_rel else "/mnt/root")
        script = (
            "#!/bin/sh\n"
            "set -e\n"
            "mkdir -p /proc /sys /dev /mnt/root\n"
            "mount -t proc proc /proc 2>/dev/null || true\n"
            "mount -t sysfs sysfs /sys 2>/dev/null || true\n"
            "mount -t devtmpfs devtmpfs /dev 2>/dev/null || true\n"
            f"mkdir -p {q_ws}\n"
            f"if [ -b {q_dev} ] && mount {q_dev} /mnt/root 2>/dev/null; then\n"
            "  mkdir -p /mnt/root/usr/local/bin /mnt/root/etc /mnt/root/proc /mnt/root/sys /mnt/root/dev\n"
            "  cp /rlinf-envd /mnt/root/usr/local/bin/rlinf-envd\n"
            "  chmod 0755 /mnt/root/usr/local/bin/rlinf-envd\n"
            f"  mkdir -p {q_root_ws}\n"
            "  cat >/mnt/root/etc/rlinf-boot.sh <<'EOF'\n"
            "#!/bin/sh\n"
            f"/usr/local/bin/rlinf-envd --vsock {vsock_port} --workspace {q_ws} &\n"
            "if [ -x /sbin/init ]; then exec /sbin/init; fi\n"
            "wait\n"
            "EOF\n"
            "  chmod 0755 /mnt/root/etc/rlinf-boot.sh\n"
            "  mount --move /proc /mnt/root/proc 2>/dev/null || true\n"
            "  mount --move /sys /mnt/root/sys 2>/dev/null || true\n"
            "  mount --move /dev /mnt/root/dev 2>/dev/null || true\n"
            "  if command -v switch_root >/dev/null 2>&1; then\n"
            "    exec switch_root /mnt/root /etc/rlinf-boot.sh\n"
            "  fi\n"
            "  exec chroot /mnt/root /etc/rlinf-boot.sh\n"
            "fi\n"
            f"exec /rlinf-envd --vsock {vsock_port} --workspace {q_ws}\n"
        )
        return script.encode("utf-8")

    @classmethod
    def render_init_bottom_hook(
        cls,
        *,
        vsock_port: int = 52026,
        workspace: str = "/workspace",
    ) -> bytes:
        """Build a non-destructive ``init-bottom`` hook for distro base initrds."""
        q_ws = shlex.quote(workspace)
        ws_rel = workspace.lstrip("/")
        script = (
            "#!/bin/sh\n"
            'PREREQ=""\n'
            'case "${1:-}" in prereqs) echo "$PREREQ"; exit 0 ;; esac\n'
            'ROOT="${rootmnt:-/root}"\n'
            'if [ -d "$ROOT" ] && [ -x /rlinf-envd ]; then\n'
            '  mkdir -p "$ROOT/usr/local/bin" "$ROOT/etc/systemd/system/multi-user.target.wants"\n'
            '  cp /rlinf-envd "$ROOT/usr/local/bin/rlinf-envd"\n'
            '  chmod 0755 "$ROOT/usr/local/bin/rlinf-envd"\n'
            f'  mkdir -p "$ROOT/{shlex.quote(ws_rel)}"\n'
            '  cat >"$ROOT/etc/systemd/system/rlinf-envd.service" <<EOF\n'
            "[Unit]\n"
            "Description=RLinf Guest Environment Daemon\n"
            "After=local-fs.target\n\n"
            "[Service]\n"
            f"ExecStart=/usr/local/bin/rlinf-envd --vsock {vsock_port} --workspace {q_ws}\n"
            "Restart=always\n"
            "RestartSec=1\n\n"
            "[Install]\n"
            "WantedBy=multi-user.target\n"
            "EOF\n"
            '  ln -sf ../rlinf-envd.service "$ROOT/etc/systemd/system/multi-user.target.wants/rlinf-envd.service"\n'
            "fi\n"
        )
        return script.encode("utf-8")

    @classmethod
    def build_cpio_gz(cls, entries: list[tuple[str, bytes, int]]) -> bytes:
        """Encode ``(name, content, mode)`` entries into a gzipped SVR4 ``newc`` cpio archive."""
        parts = [
            cls._encode_entry(name, data, mode=mode, ino=idx + 1)
            for idx, (name, data, mode) in enumerate(entries)
        ]
        parts.append(cls._encode_entry("TRAILER!!!", b"", mode=0, ino=0))
        return gzip.compress(b"".join(parts), compresslevel=6)

    @classmethod
    def build_envd_initrd(
        cls,
        *,
        envd_binary: Path,
        output_path: Path,
        vsock_port: int = 52026,
        workspace: str = "/workspace",
        base_initrd: Path | None = None,
    ) -> Path:
        """Generate a gzipped cpio initramfs injecting ``/rlinf-envd``.

        When ``base_initrd`` is supplied, preserves its ``/init`` and appends a
        non-destructive ``scripts/init-bottom/rlinf-envd`` hook via Linux's
        multi-cpio initramfs format. Without ``base_initrd``, writes ``/init``
        directly for self-contained busybox/minimal direct-kernel microVMs.
        """
        envd_bytes = Path(envd_binary).read_bytes()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if base_initrd is not None and Path(base_initrd).is_file():
            hook = cls.render_init_bottom_hook(
                vsock_port=vsock_port, workspace=workspace
            )
            overlay_gz = cls.build_cpio_gz(
                [
                    ("rlinf-envd", envd_bytes, cls.MODE_EXEC),
                    ("scripts", b"", cls.MODE_DIR),
                    ("scripts/init-bottom", b"", cls.MODE_DIR),
                    ("scripts/init-bottom/rlinf-envd", hook, cls.MODE_EXEC),
                ]
            )
            base_bytes = Path(base_initrd).read_bytes()
            output_path.write_bytes(base_bytes + overlay_gz)
        else:
            init_script = cls.render_init_script(
                vsock_port=vsock_port, workspace=workspace
            )
            overlay_gz = cls.build_cpio_gz(
                [
                    ("rlinf-envd", envd_bytes, cls.MODE_EXEC),
                    ("init", init_script, cls.MODE_EXEC),
                ]
            )
            output_path.write_bytes(overlay_gz)
        return output_path

    @classmethod
    def read_cpio_entries(cls, initrd_path: Path) -> dict[str, bytes]:
        """Decompress and parse single or concatenated ``newc`` cpio.gz initramfs streams."""
        raw = gzip.decompress(Path(initrd_path).read_bytes())
        pos = 0
        entries: dict[str, bytes] = {}
        while pos + 110 <= len(raw):
            while pos < len(raw) and raw[pos] == 0:
                pos += 1
            if pos + 110 > len(raw):
                break
            magic = raw[pos : pos + 6]
            if magic != cls.MAGIC:
                raise ValueError(f"Unexpected cpio magic {magic!r} at offset {pos}.")
            filesize = int(raw[pos + 54 : pos + 62].decode("ascii"), 16)
            namesize = int(raw[pos + 94 : pos + 102].decode("ascii"), 16)
            name_start = pos + 110
            name_end = name_start + namesize
            name = raw[name_start:name_end].rstrip(b"\x00").decode("utf-8")
            data_start = name_end + ((-name_end) % 4)
            data_end = data_start + filesize
            pos = data_end + ((-data_end) % 4)
            if name == "TRAILER!!!":
                continue
            entries[name] = raw[data_start:data_end]
        return entries


class NoCloudSeedBuilder:
    """Pure-Python ISO9660 ``cidata`` NoCloud seed image builder for cloud-init VMs."""

    SECTOR_SIZE: ClassVar[int] = 2048
    VOLUME_ID: ClassVar[str] = "CIDATA"

    @staticmethod
    def _both16(val: int) -> bytes:
        return struct.pack("<H", val) + struct.pack(">H", val)

    @staticmethod
    def _both32(val: int) -> bytes:
        return struct.pack("<I", val) + struct.pack(">I", val)

    @classmethod
    def _dir_record(
        cls,
        ident: bytes,
        *,
        lba: int,
        size: int,
        is_dir: bool,
    ) -> bytes:
        rec_len = 33 + len(ident)
        if rec_len % 2 == 1:
            rec_len += 1
        flags = 0x02 if is_dir else 0x00
        # 7-byte recording date: 2026-01-01 00:00:00 UTC
        date7 = bytes([126, 1, 1, 0, 0, 0, 0])
        body = bytearray(rec_len)
        body[0] = rec_len
        body[1] = 0
        body[2:10] = cls._both32(lba)
        body[10:18] = cls._both32(size)
        body[18:25] = date7
        body[25] = flags
        body[26] = 0
        body[27] = 0
        body[28:32] = cls._both16(1)
        body[32] = len(ident)
        body[33 : 33 + len(ident)] = ident
        return bytes(body)

    @classmethod
    def render_user_data(
        cls,
        *,
        vsock_port: int = 52026,
        workspace: str = "/workspace",
    ) -> bytes:
        """Render cloud-init ``#cloud-config`` installing ``rlinf-envd`` from the seed ISO."""
        q_ws = shlex.quote(workspace)
        unit = (
            "[Unit]\n"
            "Description=RLinf Guest Environment Daemon\n"
            "After=local-fs.target\n\n"
            "[Service]\n"
            f"ExecStart=/usr/local/bin/rlinf-envd --vsock {vsock_port} --workspace {q_ws}\n"
            "Restart=always\n"
            "RestartSec=1\n\n"
            "[Install]\n"
            "WantedBy=multi-user.target\n"
        )
        indented_unit = "\n".join(f"      {line}" for line in unit.splitlines())
        cmd_mkdir = json.dumps(f"mkdir -p /mnt/rlinf-seed /usr/local/bin {q_ws}")
        cmd_start = json.dumps(
            "if command -v systemctl >/dev/null 2>&1; then "
            "systemctl daemon-reload && systemctl enable --now rlinf-envd.service; "
            f"else nohup /usr/local/bin/rlinf-envd --vsock {vsock_port} --workspace {q_ws} >/var/log/rlinf-envd.log 2>&1 & fi"
        )
        doc = (
            "#cloud-config\n"
            "write_files:\n"
            "  - path: /etc/systemd/system/rlinf-envd.service\n"
            "    permissions: '0644'\n"
            "    content: |\n"
            f"{indented_unit}\n"
            "runcmd:\n"
            f"  - {cmd_mkdir}\n"
            '  - "mount -o ro LABEL=CIDATA /mnt/rlinf-seed || mount -o ro /dev/sr0 /mnt/rlinf-seed || true"\n'
            '  - "cp /mnt/rlinf-seed/rlinf-envd /usr/local/bin/rlinf-envd 2>/dev/null || cp /mnt/rlinf-seed/RLINF-ENVD /usr/local/bin/rlinf-envd"\n'
            '  - "chmod 0755 /usr/local/bin/rlinf-envd"\n'
            '  - "umount /mnt/rlinf-seed || true"\n'
            f"  - {cmd_start}\n"
        )
        return doc.encode("utf-8")

    @classmethod
    def render_meta_data(cls, instance_id: str) -> bytes:
        """Render cloud-init NoCloud ``meta-data``."""
        quoted = json.dumps(instance_id)
        return f"instance-id: {quoted}\nlocal-hostname: {quoted}\n".encode("utf-8")

    @classmethod
    def build_seed_iso(
        cls,
        *,
        instance_id: str,
        envd_binary: Path,
        output_path: Path,
        vsock_port: int = 52026,
        workspace: str = "/workspace",
    ) -> Path:
        """Create an ECMA-119 ISO9660 ``CIDATA`` seed image with ``rlinf-envd`` embedded."""
        files: list[tuple[str, bytes]] = sorted(
            [
                ("meta-data", cls.render_meta_data(instance_id)),
                ("rlinf-envd", Path(envd_binary).read_bytes()),
                (
                    "user-data",
                    cls.render_user_data(vsock_port=vsock_port, workspace=workspace),
                ),
            ],
            key=lambda item: item[0],
        )
        # Layout:
        #   0..15 : 32 KiB zero system area
        #   16    : Primary Volume Descriptor (CD001)
        #   17    : Volume Descriptor Set Terminator
        #   18    : L-Path Table
        #   19    : M-Path Table
        #   20    : Root Directory
        #   21+   : File extents
        next_lba = 21
        file_extents: list[tuple[str, int, bytes]] = []
        for name, data in files:
            sectors = max(1, (len(data) + cls.SECTOR_SIZE - 1) // cls.SECTOR_SIZE)
            file_extents.append((name, next_lba, data))
            next_lba += sectors
        total_sectors = next_lba

        root_records = bytearray()
        root_records.extend(
            cls._dir_record(b"\x00", lba=20, size=cls.SECTOR_SIZE, is_dir=True)
        )
        root_records.extend(
            cls._dir_record(b"\x01", lba=20, size=cls.SECTOR_SIZE, is_dir=True)
        )
        for name, lba, data in file_extents:
            ident = f"{name};1".encode("ascii")
            root_records.extend(
                cls._dir_record(ident, lba=lba, size=len(data), is_dir=False)
            )
        if len(root_records) > cls.SECTOR_SIZE:
            raise ValueError("Root directory exceeded single ISO9660 sector.")
        root_sector = bytes(root_records).ljust(cls.SECTOR_SIZE, b"\x00")

        # L-Path Table (little-endian) and M-Path Table (big-endian) for root only.
        l_pt = struct.pack("<BBIH", 1, 0, 20, 1) + b"\x00\x00"
        m_pt = struct.pack(">BBIH", 1, 0, 20, 1) + b"\x00\x00"
        pt_size = len(l_pt)

        # Primary Volume Descriptor (sector 16)
        pvd = bytearray(cls.SECTOR_SIZE)
        pvd[0] = 1
        pvd[1:6] = b"CD001"
        pvd[6] = 1
        pvd[8:40] = b"LINUX".ljust(32, b" ")
        pvd[40:72] = cls.VOLUME_ID.encode("ascii").ljust(32, b" ")
        pvd[80:88] = cls._both32(total_sectors)
        pvd[120:124] = cls._both16(1)  # volume set size
        pvd[124:128] = cls._both16(1)  # volume sequence number
        pvd[128:132] = cls._both16(cls.SECTOR_SIZE)
        pvd[132:140] = cls._both32(pt_size)
        pvd[140:144] = struct.pack("<I", 18)  # L-path table LBA
        pvd[148:152] = struct.pack(">I", 19)  # M-path table LBA
        root_self = cls._dir_record(b"\x00", lba=20, size=cls.SECTOR_SIZE, is_dir=True)
        pvd[156 : 156 + len(root_self)] = root_self
        pvd[190:318] = b" " * 128
        pvd[318:446] = b"RLINF".ljust(128, b" ")
        pvd[446:574] = b"RLINF".ljust(128, b" ")
        pvd[574:702] = b"RLINF-NOCLOUD".ljust(128, b" ")
        pvd[881] = 1  # file structure version

        vdst = bytearray(cls.SECTOR_SIZE)
        vdst[0] = 255
        vdst[1:6] = b"CD001"
        vdst[6] = 1

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as fp:
            fp.write(b"\x00" * (16 * cls.SECTOR_SIZE))
            fp.write(pvd)
            fp.write(vdst)
            fp.write(l_pt.ljust(cls.SECTOR_SIZE, b"\x00"))
            fp.write(m_pt.ljust(cls.SECTOR_SIZE, b"\x00"))
            fp.write(root_sector)
            for _, _, data in file_extents:
                rem = len(data) % cls.SECTOR_SIZE
                pad = (cls.SECTOR_SIZE - rem) if rem else 0
                if not data:
                    pad = cls.SECTOR_SIZE
                fp.write(data + (b"\x00" * pad))
        return output_path

    @classmethod
    def read_iso_files(cls, iso_path: Path) -> tuple[str, dict[str, bytes]]:
        """Read volume ID and root-directory files from an ISO9660 image."""
        raw = Path(iso_path).read_bytes()
        pvd = raw[16 * cls.SECTOR_SIZE : 17 * cls.SECTOR_SIZE]
        if pvd[0] != 1 or pvd[1:6] != b"CD001":
            raise ValueError(
                f"Invalid ISO9660 primary volume descriptor in {iso_path}."
            )
        vol_id = pvd[40:72].decode("ascii", errors="replace").strip()
        root_lba = struct.unpack_from("<I", pvd, 156 + 2)[0]
        root_size = struct.unpack_from("<I", pvd, 156 + 10)[0]
        root_buf = raw[
            root_lba * cls.SECTOR_SIZE : root_lba * cls.SECTOR_SIZE + root_size
        ]
        pos = 0
        out: dict[str, bytes] = {}
        while pos < len(root_buf):
            rec_len = root_buf[pos]
            if rec_len == 0:
                break
            lba = struct.unpack_from("<I", root_buf, pos + 2)[0]
            size = struct.unpack_from("<I", root_buf, pos + 10)[0]
            flags = root_buf[pos + 25]
            ident_len = root_buf[pos + 32]
            ident = root_buf[pos + 33 : pos + 33 + ident_len]
            if not (flags & 0x02) and ident not in (b"\x00", b"\x01"):
                name = ident.decode("ascii", errors="replace").split(";", 1)[0]
                start = lba * cls.SECTOR_SIZE
                out[name] = raw[start : start + size]
            pos += rec_len
        return vol_id, out


@dataclass(frozen=True)
class InjectedBootArtifacts:
    """Prepared zero-edit VM injection artifacts produced by :class:`EnvdRuntimeInjector`."""

    initrd_path: Path | None = None
    seed_iso_path: Path | None = None


class EnvdRuntimeInjector:
    """Produce zero-image-modification VM injection artifacts from a :class:`LaunchPlan`."""

    @classmethod
    def prepare(
        cls,
        *,
        plan: LaunchPlan | None,
        workdir: Path,
        instance_id: str,
        envd_binary: Path | None,
        vsock_port: int = 52026,
        workspace: str = "/workspace",
    ) -> InjectedBootArtifacts:
        """Build initramfs or ``cidata.iso`` according to ``plan.boot.envd_inject``."""
        if plan is None or envd_binary is None or not Path(envd_binary).is_file():
            return InjectedBootArtifacts(
                initrd_path=Path(plan.boot.initrd)
                if plan is not None and plan.boot.initrd
                else None
            )

        mode = plan.boot.envd_inject
        if mode == "initramfs":
            base_initrd = Path(plan.boot.initrd) if plan.boot.initrd else None
            out = InitramfsBuilder.build_envd_initrd(
                envd_binary=Path(envd_binary),
                output_path=workdir / "rlinf-initrd.cpio.gz",
                vsock_port=vsock_port,
                workspace=workspace,
                base_initrd=base_initrd,
            )
            return InjectedBootArtifacts(initrd_path=out)
        if mode == "seed_iso":
            out = NoCloudSeedBuilder.build_seed_iso(
                instance_id=instance_id,
                envd_binary=Path(envd_binary),
                output_path=workdir / "cidata.iso",
                vsock_port=vsock_port,
                workspace=workspace,
            )
            return InjectedBootArtifacts(
                initrd_path=Path(plan.boot.initrd) if plan.boot.initrd else None,
                seed_iso_path=out,
            )
        return InjectedBootArtifacts(
            initrd_path=Path(plan.boot.initrd) if plan.boot.initrd else None
        )


__all__ = [
    "EnvdRuntimeInjector",
    "InitramfsBuilder",
    "InjectedBootArtifacts",
    "NoCloudSeedBuilder",
]
