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

"""Measure GPU properties in fresh processes without loading Torch or Ray in the probe."""

import ctypes
import json
import select
import subprocess
import sys
from pathlib import Path
from typing import Any

CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76


def probe() -> None:
    """Report visible SM limits and hold contexts until the parent closes stdin."""
    cuda = ctypes.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(cuda, name)(*args)
        if status:
            raise RuntimeError(f"{name} failed with CUDA error {status}")

    def attribute(device, key):
        value = ctypes.c_int()
        call("cuDeviceGetAttribute", ctypes.byref(value), key, device)
        return value.value

    call("cuInit", 0)
    count = ctypes.c_int()
    call("cuDeviceGetCount", ctypes.byref(count))
    devices, contexts = [], []
    try:
        for ordinal in range(count.value):
            device = ctypes.c_int()
            call("cuDeviceGet", ctypes.byref(device), ordinal)
            context = ctypes.c_void_p()
            call("cuCtxCreate_v2", ctypes.byref(context), 0, device)
            contexts.append(context)
            name = ctypes.create_string_buffer(256)
            call("cuDeviceGetName", name, len(name), device)
            devices.append(
                {
                    "name": name.value.decode(),
                    "sms": attribute(device, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
                    "compute_capability": [
                        attribute(device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
                        attribute(device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
                    ],
                }
            )
        if not devices:
            raise RuntimeError("No CUDA devices visible to MPS calibration")
        sys.stdout.write(json.dumps({"devices": devices}) + "\n")
        sys.stdout.flush()
        sys.stdin.read(1)
    finally:
        for context in reversed(contexts):
            call("cuCtxDestroy_v2", context)


def _probe(environment: dict[str, str], *, mps: bool = False) -> list[dict[str, Any]]:
    """Hold the probe context open until the parent verifies MPS attachment."""
    command = [sys.executable, str(Path(__file__).resolve())]
    with subprocess.Popen(
        command,
        env=environment,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as process:
        try:
            if not select.select([process.stdout], [], [], 60)[0]:
                raise subprocess.TimeoutExpired(command, 60)
            result = process.stdout.readline()
            if result and mps:
                # Only the parent needs RLinf. The CUDA child stays dependency-free.
                from rlinf.scheduler.hardware.accelerators.nvidia_mps import (
                    wait_for_mps_clients,
                )

                wait_for_mps_clients(environment, {process.pid})
            _, stderr = process.communicate(timeout=60)
        except BaseException:
            process.kill()
            process.communicate()
            raise
        if process.returncode:
            raise RuntimeError(f"CUDA SM probe failed: {stderr.strip()}")
        return json.loads(result)["devices"]


def probe_inventory(devices: dict[str, str]) -> dict[str, Any]:
    """Read the native SM count for a homogeneous set of physical GPUs."""
    from rlinf.scheduler.hardware.accelerators.nvidia_mps import (
        disabled_mps_environment,
    )

    probe_env = disabled_mps_environment()
    probe_env["CUDA_VISIBLE_DEVICES"] = ",".join(devices.values())
    inventory = _probe(probe_env)
    drivers = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True,
        timeout=10,
    ).splitlines()
    driver = drivers[0].strip()
    signatures = {
        (d["name"], d["sms"], tuple(d["compute_capability"])) for d in inventory
    }
    if len(signatures) != 1:
        raise ValueError("MPS tuning currently requires homogeneous placed GPUs")
    return {
        "gpu": inventory[0]["name"],
        "devices": inventory,
        "driver": driver,
        "physical_sms": inventory[0]["sms"],
    }


def probe_limits(env: dict[str, str], minimum: int) -> dict[int, int]:
    """Measure each percentage in its own CUDA context on the trial service."""
    mapping = {}
    for percentage in range(minimum, 101):
        client = {**env, "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(percentage)}
        limits = {device["sms"] for device in _probe(client, mps=True)}
        if len(limits) != 1:
            raise RuntimeError("MPS probe returned inconsistent GPU limits")
        mapping[percentage] = limits.pop()
    return mapping


if __name__ == "__main__":
    probe()
