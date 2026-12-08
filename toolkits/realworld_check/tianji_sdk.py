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

"""Pack, install, and check the private CCS-680 Linux runtime without opening hardware.

The archive is produced from a provisioned SDK directory. It carries the verified
arm ABI, the site DAS bindings and their notices, with no application sources.
Run "install" on a new host and provide the installation root to RLinf.
"""

import argparse
import ctypes
import gzip
import hashlib
import importlib.util
import inspect
import io
import os
import platform
import sys
import tarfile
import tempfile
from pathlib import Path
from types import ModuleType

FILES = (
    "arm_sdk/CommonConfig/config/ccs_680.MvKDCfg",
    "arm_sdk/LICENSE",
    "arm_sdk/SDK_PYTHON/fx_kine.py",
    "arm_sdk/SDK_PYTHON/fx_robot.py",
    "arm_sdk/SDK_PYTHON/libKine.so",
    "arm_sdk/SDK_PYTHON/libMarvinSDK.so",
    "arm_sdk/kinematicsSDK/FXBatch.cpp",
    "arm_sdk/kinematicsSDK/FXBatch.h",
    "arm_sdk/kinematicsSDK/README_batch.md",
    "arm_sdk/robot.ini",
    "das_sdk/LICENSE",
    "das_sdk/requirements.txt",
    "das_sdk/scripts/__init__.py",
    "das_sdk/scripts/camera.py",
    "das_sdk/scripts/camera_cmd.py",
    "das_sdk/scripts/das_protocol.py",
    "das_sdk/scripts/databus.py",
    "das_sdk/scripts/pack.py",
    "das_sdk/scripts/system.py",
)
# SHA-256 of the sorted per-file SHA256SUMS, including the vendor bindings.
MANIFEST_SHA256 = "69f91144ae0b33e3d725ec1dda24447a7bca264ce76ac115b1983c9b34d8eff4"
BATCH_SYMBOLS = (
    "FX_Robot_Kine_Batch_ApiVersion",
    "FX_Robot_Kine_Batch_Layout",
    "FX_Robot_Kine_IK_NSP_List",
    "FX_Robot_Kine_FK_World_List",
    "FX_Robot_Kine_FK_World_Joints_List",
)


def manifest(blobs: dict[str, bytes]) -> bytes:
    """Identify the exact matched binary, binding, config and source set."""
    data = "".join(
        f"{hashlib.sha256(blobs[name]).hexdigest()}  {name}\n" for name in FILES
    ).encode()
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Runtime checksum mismatch for the pinned CCS-680 kit")
    return data


def payload(root: Path) -> dict[str, bytes]:
    return {name: (root / name).read_bytes() for name in FILES}


def load_module(name: str, source: Path) -> ModuleType:
    """Import the selected file, including relative imports of the DAS package."""
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check(root: Path) -> None:
    """Verify hashes, host architecture, vendor Python imports and native ABIs."""
    data = manifest(payload(root))
    listfile = root / "SHA256SUMS"
    if listfile.exists() and listfile.read_bytes() != data:
        raise ValueError("Installed SHA256SUMS differs from the expected manifest")
    if (sys.platform, platform.machine()) != ("linux", "x86_64"):
        raise RuntimeError("The supplied native runtime requires Linux x86_64")
    bindings = root / "arm_sdk/SDK_PYTHON"
    ctrl = load_module("_check_tianji_ctrl", bindings / "fx_robot.py")
    kine = load_module("_check_tianji_kine", bindings / "fx_kine.py")
    das = load_module("_check_tianji_das", root / "das_sdk/scripts/__init__.py")
    params = inspect.signature(das.FingerSystem).parameters
    for name in (
        "install_signal_handlers",
        "initial_distance_m",
        "capture_frames_callback",
    ):
        if name not in params:
            raise RuntimeError(f"DAS FingerSystem lacks {name}")
    if "initial_distance_m" not in inspect.signature(das.DataBus).parameters:
        raise RuntimeError("DAS DataBus lacks explicit startup distance")
    # Only local SDK version/type introspection. No connection, serial or camera.
    ctrl_dll = ctypes.CDLL(str(bindings / "libMarvinSDK.so"))
    for symbol in ("OnLinkTo", "OnRelease", "OnGetBuf", "OnSetSend"):
        getattr(ctrl_dll, symbol)
    ctrl_dll.CheckSDKTypeCompat.argtypes = [ctypes.POINTER(ctypes.c_int)]
    order = ctypes.c_int()
    if ctrl_dll.CheckSDKTypeCompat(ctypes.byref(order)) < 0 or order.value != 0:
        raise RuntimeError("Unsupported controller SDK type layout or endianness")
    if not hasattr(ctrl, "Marvin_Robot") or ctypes.sizeof(ctrl.DCSS) == 0:
        raise RuntimeError("Invalid Python arm control binding")
    kin = ctypes.CDLL(str(bindings / "libKine.so"))
    for symbol in BATCH_SYMBOLS:
        getattr(kin, symbol)
    kin.FX_Robot_Kine_Batch_ApiVersion.restype = ctypes.c_uint32
    kin.FX_Robot_Kine_Batch_ApiVersion.argtypes = []
    if kin.FX_Robot_Kine_Batch_ApiVersion() != 2:
        raise RuntimeError("Expected FXBatch ABI version 2")
    params_type = kine.FX_InvKineSolvePara
    fields = [getattr(params_type, field[0]).offset for field in params_type._fields_]
    offsets = (ctypes.c_size_t * len(fields))()
    layout = kin.FX_Robot_Kine_Batch_Layout
    layout.restype = ctypes.c_size_t
    layout.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t]
    if (
        layout(offsets, len(fields)) != ctypes.sizeof(params_type)
        or list(offsets) != fields
    ):
        raise RuntimeError("libKine layout differs from the Python binding")
    ctrl_dll.OnGetSDKVersion.restype = ctypes.c_long
    print(
        f"SDK {ctrl_dll.OnGetSDKVersion()}, FXBatch v2, DAS bindings and {len(FILES)} SHA-256 checks passed"
    )


def pack(root: Path, archive: Path) -> None:
    """Create a reproducible archive from the matched vendor runtime."""
    check(root)
    blobs = payload(root)
    blobs["SHA256SUMS"] = manifest(blobs)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=archive.parent) as output:
        with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as gz:
            with tarfile.open(mode="w|", fileobj=gz) as tar:
                for name, content in blobs.items():
                    entry = tarfile.TarInfo(name)
                    entry.size = len(content)
                    entry.mode = 0o600
                    tar.addfile(entry, io.BytesIO(content))
        output.flush()
        try:
            os.link(output.name, archive)
        except FileExistsError:
            if Path(output.name).read_bytes() != archive.read_bytes():
                raise FileExistsError(
                    f"A different archive exists at {archive}"
                ) from None
    print(f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive}")


def install(root: Path, archive: Path) -> None:
    """Verify into a sibling staging directory, then publish the SDK atomically."""
    root.parent.mkdir(parents=True, exist_ok=True)
    names = {*FILES, "SHA256SUMS"}
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        stage = Path(temp) / "sdk"
        stage.mkdir(mode=0o700)
        with tarfile.open(archive, "r|gz") as tar:
            for obj in tar:
                if obj.name not in names or not obj.isreg() or obj.size > 8 << 20:
                    raise ValueError(f"Unexpected archive member: {obj.name}")
                names.remove(obj.name)
                path = stage / obj.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(tar.extractfile(obj).read())
        if names:
            raise ValueError(f"Archive is missing: {', '.join(sorted(names))}")
        check(stage)
        if root.exists():
            check(root)
        else:
            stage.rename(root)
    print(f"TIANJI_SDK_ROOT={root}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "pack", "install"])
    parser.add_argument(
        "--sdk-root", type=Path, default=os.environ.get("TIANJI_SDK_ROOT")
    )
    parser.add_argument("--archive", type=Path, help="Private .tar.gz input/output")
    args = parser.parse_args()
    if args.sdk_root is None:
        parser.error("Pass --sdk-root or set TIANJI_SDK_ROOT")
    if args.command != "check" and args.archive is None:
        parser.error("pack and install require --archive")
    root = args.sdk_root.expanduser().resolve()
    if args.command == "check":
        check(root)
    elif args.command == "pack":
        pack(root, args.archive.expanduser().resolve())
    else:
        install(root, args.archive.expanduser().resolve())


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
