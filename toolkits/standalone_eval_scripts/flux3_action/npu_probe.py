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

"""Probe Flux Action operators on the target accelerator before a real run.

The upstream package falls back to generic PyTorch on devices without CUDA
kernels. Some of those fallbacks (float64 RoPE, ``linalg.solve``, antialias
resampling, reflect padding, bf16 Conv3d/SDPA, pinned host memory) are the ones
most likely to be missing or slow on a new backend. Each check runs the same
function on CPU and on the requested device, reports finiteness and the maximum
absolute difference, and exits non-zero when a required check fails.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        default="npu:0",
        help="Device under test, for example npu:0 or cuda:0. Use cpu to list checks only.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=2e-2,
        help="Relative tolerance against the CPU run.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=2e-2,
        help="Absolute tolerance against the CPU run.",
    )
    parser.add_argument("--output", help="Optional JSON report path.")
    return parser.parse_args()


def _rope(device: torch.device) -> torch.Tensor:
    # Mirrors flux_action.models.transformer.rope: int64 token ids against
    # float64 frequencies, so the probe exercises the promotion path.
    pos = torch.linspace(0, 255, 2 * 81 * 4, dtype=torch.float32)
    pos = pos.round().to(torch.int64).reshape(2, 81, 4).to(device)
    dim, theta = 128, 10000
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack(
        [torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1
    )
    return out.reshape(*pos.shape, dim // 2, 2, 2).float()


def _unipc_solve(device: torch.device) -> torch.Tensor:
    # Mirrors the UniPC corrector coefficients (order 3).
    h = torch.tensor(-0.05, dtype=torch.float32, device=device)
    h_phi_1 = torch.expm1(h)
    h_phi_k = h_phi_1 / h - 1.0
    rks = [
        torch.tensor(0.1, dtype=torch.float32, device=device),
        torch.tensor(0.2, dtype=torch.float32, device=device),
    ]
    rks_t = torch.stack([rk.to(device=device) for rk in rks] + [torch.ones_like(h)])
    rows, rhs = [], []
    factorial_i = 1
    for i in range(1, 4):
        rows.append(torch.pow(rks_t, i - 1))
        rhs.append((h_phi_k * factorial_i / torch.expm1(h)).to(device=device))
        factorial_i *= i + 1
        h_phi_k = h_phi_k / h - 1.0 / factorial_i
    return torch.linalg.solve(torch.stack(rows), torch.stack(rhs))


def _antialias_resize(device: torch.device) -> torch.Tensor:
    # Mirrors flux_action.policy and processing.packing antialias resampling.
    torch.manual_seed(0)
    image = torch.rand(2, 3, 60, 80, dtype=torch.float32).to(device)
    resized = F.interpolate(
        image, size=(34, 46), mode="bilinear", align_corners=False, antialias=True
    )
    half = F.interpolate(
        torch.rand(1, 3, 60, 80, dtype=torch.float32).to(device),
        size=(30, 40),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return torch.cat([resized.flatten(), half.flatten()])


def _reflect_pad(device: torch.device) -> torch.Tensor:
    # Mirrors processing.packing: reflect-pad the composite canvas.
    torch.manual_seed(0)
    canvas = torch.rand(1, 3, 32, 32, dtype=torch.float32).to(device)
    return F.pad(canvas, (0, 8, 0, 2), mode="reflect")


def _cartesian_prod(device: torch.device) -> torch.Tensor:
    coords = [
        torch.arange(length, dtype=torch.int64).to(device) for length in (4, 6, 6, 1)
    ]
    return torch.cartesian_prod(*coords)


class _ProbeEngine:
    """Holds the CPU/device invocation and tolerance logic for one check."""

    def __init__(self, rtol: float, atol: float) -> None:
        self.rtol = rtol
        self.atol = atol

    def compare(
        self, name: str, device: torch.device, fn: Callable[[torch.device], object]
    ) -> dict:
        record = {"name": name, "device": str(device), "status": "pass"}
        try:
            torch.manual_seed(0)
            reference = fn(torch.device("cpu"))
        except Exception as exc:  # noqa: BLE001 - report CPU failures too
            record.update(status="error", error=f"cpu: {type(exc).__name__}: {exc}")
            return record
        if device.type == "cpu":
            actual = reference
        else:
            try:
                torch.manual_seed(0)
                actual = fn(device)
            except Exception as exc:  # noqa: BLE001 - missing backend op is the point
                record.update(
                    status="error", error=f"{device}: {type(exc).__name__}: {exc}"
                )
                return record

        if isinstance(reference, torch.Tensor):
            record.update(self._compare_tensor(reference, actual))
        elif isinstance(reference, (tuple, list)):
            parts = [
                self._compare_tensor(ref, act)
                for ref, act in zip(reference, actual, strict=True)
            ]
            record["parts"] = parts
            record["finite"] = all(part["finite"] for part in parts)
            record["max_abs"] = max(part["max_abs"] for part in parts)
            record["status"] = (
                "pass" if all(part["passed"] for part in parts) else "fail"
            )
        else:
            record.update(passed=reference == actual, finite=True, max_abs=0.0)
            record["status"] = "pass" if record["passed"] else "fail"
        return record

    def _compare_tensor(self, reference: torch.Tensor, actual: torch.Tensor) -> dict:
        actual = actual.detach().float().cpu()
        reference = reference.detach().float().cpu()
        finite = bool(torch.isfinite(actual).all().item())
        if actual.shape != reference.shape:
            return {
                "finite": finite,
                "max_abs": 0.0,
                "passed": False,
                "dtype": str(actual.dtype),
                "shape": list(actual.shape),
                "error": f"shape {tuple(actual.shape)} != {tuple(reference.shape)}",
            }
        max_abs = (
            float((actual - reference).abs().max().item()) if actual.numel() else 0.0
        )
        passed = finite and torch.allclose(
            actual, reference, rtol=self.rtol, atol=self.atol
        )
        return {
            "finite": finite,
            "max_abs": max_abs,
            "passed": bool(passed),
            "dtype": str(actual.dtype),
            "shape": list(actual.shape),
        }


def _pin_memory(device: torch.device) -> dict:
    """Check pinned host memory and a pin_memory DataLoader, as the rollout feeds them."""
    from torch.utils.data import DataLoader, TensorDataset

    tensor = torch.randn(8, 4).pin_memory()
    dataset = TensorDataset(torch.randn(8, 4), torch.arange(8))
    loader = DataLoader(dataset, batch_size=4, pin_memory=True)
    batch = next(iter(loader))
    return {
        "is_pinned": bool(tensor.is_pinned()),
        "batch_pinned": bool(batch[0].is_pinned()),
        "device": str(device),
    }


def main() -> int:
    args = _parse_args()
    if args.device.startswith("npu"):
        try:
            import torch_npu  # noqa: F401 - registers the npu backend
        except ImportError:
            print(f"torch_npu is required to probe {args.device}.")
            return 2

    device = torch.device(args.device)
    if device.type != "cpu":
        if device.type == "cuda" and not torch.cuda.is_available():
            print("CUDA is not available on this host.")
            return 2
        if device.type == "npu" and not torch.npu.is_available():
            print("The NPU backend reports no available device.")
            return 2

    engine = _ProbeEngine(args.rtol, args.atol)
    checks = [
        ("rope_fp64_einsum", _rope),
        ("unipc_linalg_solve", _unipc_solve),
        ("antialias_interpolate", _antialias_resize),
        ("reflect_pad", _reflect_pad),
        ("cartesian_prod", _cartesian_prod),
    ]
    results = [engine.compare(name, device, fn) for name, fn in checks]
    results.append(_conv3d_bf16(engine, device))
    results.append(_sdpa_bf16(engine, device))
    results.append(_neighborhood_attention(engine, device))
    if device.type == "cpu":
        results.append(
            {
                "name": "pin_memory",
                "device": str(device),
                "status": "skip",
                "error": "pin_memory needs an accelerator backend",
            }
        )
    else:
        results.append(_pin_memory_check(device))

    for record in results:
        status = record["status"].upper()
        detail = record.get("error") or (
            f"max_abs={record.get('max_abs', 0.0):.3e} finite={record.get('finite')}"
        )
        print(f"{status:5} {record['name']}: {detail}")

    failures = [
        record for record in results if record["status"] not in ("pass", "skip")
    ]
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote {args.output}")
    return 1 if failures else 0


def _conv3d_bf16(engine: _ProbeEngine, device: torch.device) -> dict:
    def run(target: torch.device) -> torch.Tensor:
        torch.manual_seed(0)
        conv = torch.nn.Conv3d(4, 8, kernel_size=3, padding=1).to(torch.bfloat16)
        conv = conv.to(target)
        x = torch.randn(1, 4, 4, 8, 8, dtype=torch.bfloat16).to(target)
        return conv(x)

    return engine.compare("conv3d_bf16", device, run)


def _sdpa_bf16(engine: _ProbeEngine, device: torch.device) -> dict:
    def run(target: torch.device) -> torch.Tensor:
        torch.manual_seed(0)
        q = torch.randn(2, 4, 128, 64, dtype=torch.bfloat16).to(target)
        k = torch.randn(2, 4, 128, 64, dtype=torch.bfloat16).to(target)
        v = torch.randn(2, 4, 128, 64, dtype=torch.bfloat16).to(target)
        return F.scaled_dot_product_attention(q, k, v)

    return engine.compare("sdpa_bf16", device, run)


def _neighborhood_attention(engine: _ProbeEngine, device: torch.device) -> dict:
    def run(target: torch.device) -> torch.Tensor:
        # Mirrors video_vae._torch_neighborhood_attention on a small 3D grid:
        # gather k/v by neighborhood index, fp32 einsum logits, softmax, einsum out.
        spatial = (2, 6, 6)
        kernel = 3
        n = spatial[0] * spatial[1] * spatial[2]
        heads, dim = 8, 32
        torch.manual_seed(0)
        q = torch.randn(1, *spatial, heads, dim, dtype=torch.bfloat16).to(target)
        k = torch.randn(1, *spatial, heads, dim, dtype=torch.bfloat16).to(target)
        v = torch.randn(1, *spatial, heads, dim, dtype=torch.bfloat16).to(target)
        offsets = torch.arange(-(kernel // 2), kernel // 2 + 1, device=target)
        grid = torch.stack(
            torch.meshgrid(offsets, offsets, offsets, indexing="ij"), dim=-1
        ).reshape(-1, 3)
        base = torch.stack(
            torch.meshgrid(
                torch.arange(spatial[0], device=target),
                torch.arange(spatial[1], device=target),
                torch.arange(spatial[2], device=target),
                indexing="ij",
            ),
            dim=-1,
        ).reshape(n, 3)
        neighbor = base[:, None, :] + grid[None, :, :]
        inside = (
            (neighbor >= 0) & (neighbor < torch.tensor(spatial, device=target))
        ).all(dim=-1)
        flat = (
            neighbor[..., 0] * (spatial[1] * spatial[2])
            + neighbor[..., 1] * spatial[2]
            + neighbor[..., 2]
        ).clamp(0, n - 1)
        qf = q.reshape(1, n, heads, dim)
        kf = k.reshape(1, n, heads, dim)
        vf = v.reshape(1, n, heads, dim)
        logits = torch.einsum("brhd,brkhd->brhk", qf.float(), kf[:, flat].float())
        logits = logits.mul_(dim**-0.5).masked_fill_(
            ~inside[None, :, None], float("-inf")
        )
        weights = logits.softmax(dim=-1)
        out = torch.einsum("brhk,brkhd->brhd", weights, vf[:, flat].float())
        return out.reshape(1, *spatial, heads, dim).to(q.dtype)

    return engine.compare("neighborhood_attention_bf16", device, run)


def _pin_memory_check(device: torch.device) -> dict:
    record = {"name": "pin_memory", "device": str(device), "status": "pass"}
    try:
        result = _pin_memory(device)
    except Exception as exc:  # noqa: BLE001 - absence of pinning support is the point
        record.update(status="error", error=f"{type(exc).__name__}: {exc}")
        return record
    record.update(result)
    record["passed"] = result["is_pinned"] and result["batch_pinned"]
    record["status"] = "pass" if record["passed"] else "fail"
    return record


if __name__ == "__main__":
    raise SystemExit(main())
