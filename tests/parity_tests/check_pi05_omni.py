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

"""Check eager Pi0.5 model outputs against vLLM-Omni on two LIBERO frames."""

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG = "examples/embodiment/config/model/pi0_5.yaml"
CASES = ((0, 1960), (100, 1961))
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
HORIZON = 10
ACTION_DIM = 32
STEPS = 3
TOKEN_LIMIT = 200


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_digest(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name, array in sorted(arrays.items()):
        digest.update(json.dumps((name, array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _libero_episode(dataset: Path, episode: int) -> Path:
    return dataset / f"data/chunk-000/episode_{episode:06d}.parquet"


def _libero_inputs(dataset: Path, tokenizer_path: Path) -> dict[str, np.ndarray]:
    import pyarrow.parquet as pq
    import sentencepiece
    import torch
    from PIL import Image
    from torch.nn.functional import interpolate

    with (dataset / "meta/tasks.jsonl").open() as stream:
        tasks = {row["task_index"]: row["task"] for row in map(json.loads, stream)}
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_path))
    observations = []
    for episode, seed in CASES:
        path = _libero_episode(dataset, episode)
        columns = ["image", "wrist_image", "state", "task_index", "frame_index"]
        with pq.ParquetFile(path) as parquet:
            first = next(parquet.iter_batches(batch_size=1, columns=columns), None)
        if first is None or first["frame_index"][0].as_py() != 0:
            raise ValueError(f"Expected frame 0 at the start of {path}")
        row = first.to_pylist()[0]
        views = []
        for name in ("image", "wrist_image"):
            with Image.open(io.BytesIO(row[name]["bytes"])) as image:
                pixels = torch.from_numpy(np.array(image.convert("RGB")))
            pixels = pixels.permute(2, 0, 1).unsqueeze(0).float().mul(2 / 255).sub(1)
            views.append(
                interpolate(pixels, (224, 224), mode="bilinear", align_corners=False)
            )
        views.append(torch.zeros_like(views[0]))
        prompt = tasks[row["task_index"]].strip().replace("_", " ").replace("\n", " ")
        ids = tokenizer.encode(prompt, add_bos=True) + tokenizer.encode("\n")
        if len(ids) > TOKEN_LIMIT:
            raise ValueError(
                f"LIBERO episode {episode}: expected at most {TOKEN_LIMIT} tokens, got {len(ids)}"
            )
        state = np.zeros((1, ACTION_DIM), dtype=np.float32)
        state[0, :8] = row["state"]
        observations.append(
            {
                "images": torch.stack(views, dim=1).numpy(),
                "camera_masks": np.array([[True, True, False]]),
                "tokens": np.pad(
                    np.asarray([ids], dtype=np.int64),
                    ((0, 0), (0, TOKEN_LIMIT - len(ids))),
                ),
                "token_mask": (np.arange(TOKEN_LIMIT) < len(ids))[None, :],
                "state": state,
                "noise": np.random.default_rng(seed).standard_normal(
                    (1, HORIZON, ACTION_DIM), dtype=np.float32
                ),
            }
        )
    return {
        name: np.concatenate([values[name] for values in observations])
        for name in observations[0]
    }


def _sample(
    backend: str,
    source: Path,
    checkpoint: Path,
    inputs: Path,
    output: Path,
    *,
    rlinf_pytorch_numerics: bool = False,
) -> None:
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("The Pi0.5 parity check requires a CUDA or ROCm GPU")
    runtime = {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "gpu": torch.cuda.get_device_name(),
    }
    if backend == "rlinf":
        from omegaconf import OmegaConf

        import rlinf
        from rlinf.models.embodiment.openpi import get_model
        from rlinf.models.embodiment.openpi.checkpoint import (
            resolve_full_weights,
            resolve_model_safetensors,
        )
        from rlinf.models.embodiment.openpi.modules.model import Observation

        runtime["module"] = _module_path(rlinf.__file__, source)
        if (
            resolve_full_weights(checkpoint.parent)
            or resolve_model_safetensors(checkpoint.parent) != checkpoint
        ):
            raise ValueError(
                f"Expected {checkpoint} to be the checkpoint used by RLinf"
            )
        config = OmegaConf.load(REPO_ROOT / MODEL_CONFIG)
        config.model_path = str(checkpoint.parent)
        config.openpi.task = "sft"
        config.num_steps = STEPS
        config.openpi.action_horizon = HORIZON
        config.openpi.discrete_state_input = False
        config.openpi.torch_compile = False
        if rlinf_pytorch_numerics:
            config.openpi.pytorch_numerics = True
        model = get_model(config, torch_dtype=torch.float32).eval().to("cuda")
        runtime["pytorch_numerics"] = model._config.pytorch_numerics

        def predict(values: dict[str, torch.Tensor]) -> torch.Tensor:
            images = values["images"].unbind(1)
            observation = Observation(
                images={
                    name: image.permute(0, 2, 3, 1).contiguous()
                    for name, image in zip(CAMERAS, images, strict=True)
                },
                image_masks=dict(
                    zip(CAMERAS, values["camera_masks"].unbind(1), strict=True)
                ),
                state=values["state"],
                tokenized_prompt=values["tokens"],
                tokenized_prompt_mask=values["token_mask"],
            )
            return model.sample_actions(
                observation, noise=values["noise"], num_steps=STEPS
            )
    else:
        import vllm
        import vllm_omni
        from safetensors import safe_open
        from vllm_omni.diffusion.models.pi.pi05.config import Pi05Config
        from vllm_omni.diffusion.models.pi.pi05.modeling_pi05 import (
            Pi05ForActionPrediction,
        )

        runtime["module"] = _module_path(vllm_omni.__file__, source)
        runtime["vllm"] = vllm.__version__
        config = Pi05Config(
            chunk_size=HORIZON, n_action_steps=HORIZON, num_inference_steps=STEPS
        )
        model = Pi05ForActionPrediction(config)
        with safe_open(checkpoint, framework="pt", device="cpu") as weights:
            model.load_weights((key, weights.get_tensor(key)) for key in weights.keys())
        model.eval().to(device="cuda", dtype=torch.float32)

        def predict(values: dict[str, torch.Tensor]) -> torch.Tensor:
            return model.sample_actions(
                list(values["images"].unbind(1)),
                list(values["camera_masks"].unbind(1)),
                values["tokens"],
                values["token_mask"],
                noise=values["noise"],
                num_steps=STEPS,
            )

    # RLinf's Pi0 constructor changes the process-wide matmul setting.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    runtime["matmul_precision"] = torch.get_float32_matmul_precision()
    runtime["cudnn_allow_tf32"] = torch.backends.cudnn.allow_tf32
    parameter_dtypes = {parameter.dtype for parameter in model.parameters()}
    if parameter_dtypes != {torch.float32}:
        raise ValueError(f"{backend}: expected FP32 parameters, got {parameter_dtypes}")
    runtime["parameter_dtype"] = str(torch.float32)

    with np.load(inputs, allow_pickle=False) as data:
        values = {key: torch.from_numpy(data[key]).to("cuda") for key in data.files}
    with torch.inference_mode():
        singles = torch.cat(
            [
                predict({key: value[i : i + 1] for key, value in values.items()})
                for i in range(len(CASES))
            ]
        )
        batch = predict(values)
        swapped = predict({key: value.flip(0) for key, value in values.items()})
    if {singles.dtype, batch.dtype, swapped.dtype} != {torch.float32}:
        raise ValueError(f"{backend}: expected FP32 actions from all sampling calls")
    runtime["action_dtype"] = str(batch.dtype)
    np.savez(
        output,
        singles=singles.cpu().numpy(),
        batch=batch.cpu().numpy(),
        swapped=swapped.cpu().numpy(),
        runtime=json.dumps(runtime),
    )


def _module_path(module_file: str, source: Path) -> str:
    module = Path(module_file).resolve()
    if not module.is_relative_to(source):
        raise ValueError(f"Expected a module from {source}, imported {module}")
    return str(module.relative_to(source))


def _read_sample(path: Path, backend: str) -> tuple[dict[str, np.ndarray], dict]:
    with np.load(path, allow_pickle=False) as result:
        outputs = {key: result[key] for key in ("singles", "batch", "swapped")}
        runtime = json.loads(str(result["runtime"]))
    shape = (len(CASES), HORIZON, ACTION_DIM)
    for key, array in outputs.items():
        if array.shape != shape:
            raise ValueError(
                f"{backend}/{key}: expected actions with shape {shape}, got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{backend}/{key}: actions contain nonfinite values")
    return outputs, runtime


def _compare(
    results: dict[str, dict[str, np.ndarray]], args: argparse.Namespace
) -> dict:
    rlinf = results["rlinf"]
    comparisons = {}
    if "omni" in results:
        omni = results["omni"]
        comparisons.update(
            cross_backend_batch_1=(rlinf["singles"], omni["singles"], args.atol),
            cross_backend_batch_2=(rlinf["batch"], omni["batch"], args.atol),
        )

    for backend, outputs in results.items():
        batch = outputs["batch"]
        distance = np.max(np.abs(batch[0] - batch[1]))
        if distance <= args.reorder_atol:
            raise ValueError(
                f"{backend}: cannot distinguish samples at the reorder tolerance"
            )
        comparisons[f"{backend}_single_vs_batch"] = (
            outputs["singles"],
            batch,
            getattr(args, f"{backend}_batch_atol"),
        )
        comparisons[f"{backend}_reorder"] = (
            batch,
            outputs["swapped"][::-1],
            args.reorder_atol,
        )

    checks = {}
    for name, (expected, actual, atol) in comparisons.items():
        delta = np.abs(expected.astype(np.float64) - actual)
        maximum = float(delta.max())
        checks[name] = {
            "mean_abs": float(delta.mean()),
            "max_abs": maximum,
            "atol": atol,
            "passed": maximum <= atol,
        }
    return {
        "checks": checks,
        "passed": all(check["passed"] for check in checks.values()),
    }


def _positive_or_zero(value: str) -> float:
    atol = float(value)
    if not math.isfinite(atol) or atol < 0:
        raise argparse.ArgumentTypeError("expected a finite, nonnegative tolerance")
    return atol


def _write_report(path: Path, report: dict) -> None:
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / "report.json"
        pending.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        pending.replace(path)


def _checkout(source: Path, backend: str) -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", source, *args], text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != source:
        raise ValueError(f"Expected a Git checkout at {source}")
    model_paths = ("rlinf", MODEL_CONFIG) if backend == "rlinf" else ("vllm_omni",)
    return {
        "head": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "model_source_dirty": bool(git("status", "--porcelain", "--", *model_paths)),
    }


def _run_backends(args: argparse.Namespace, report: dict) -> None:
    checkpoint = args.checkpoint_dir.resolve() / "model.safetensors"
    sources = {"rlinf": (Path(sys.executable), REPO_ROOT)}
    if args.command == "run":
        sources["omni"] = (args.omni_python.absolute(), args.omni_src.resolve())

    report.update(
        checkpoint_sha256=_sha256(checkpoint),
        tokenizer_sha256=_sha256(args.tokenizer),
        sources={
            backend: _checkout(source, backend)
            for backend, (_, source) in sources.items()
        },
        cases=[
            {"episode": episode, "frame": 0, "noise_seed": seed}
            for episode, seed in CASES
        ],
        denoising_steps=STEPS,
    )
    with TemporaryDirectory(prefix="pi05-parity-") as tmp:
        root = Path(tmp)
        inputs = root / "inputs.npz"
        input_arrays = _libero_inputs(args.libero_root, args.tokenizer)
        np.savez(inputs, **input_arrays)
        report["inputs_sha256"] = _tensor_digest(input_arrays)
        outputs = {}
        report["runtime"] = {}
        for backend, (python, source) in sources.items():
            path = root / f"{backend}.npz"
            env = os.environ.copy()
            inherited = env.get("PYTHONPATH")
            env["PYTHONPATH"] = str(source)
            if backend == "rlinf" and inherited:
                env["PYTHONPATH"] += os.pathsep + inherited
            subprocess.run(
                [
                    python,
                    Path(__file__).resolve(),
                    "sample",
                    backend,
                    source,
                    checkpoint,
                    inputs,
                    path,
                    *(
                        ["--rlinf-pytorch-numerics"]
                        if backend == "rlinf" and args.rlinf_pytorch_numerics
                        else []
                    ),
                ],
                env=env,
                cwd=source,
                check=True,
            )
            outputs[backend], report["runtime"][backend] = _read_sample(path, backend)

        report.update(_compare(outputs, args))
        if report["passed"] and args.reference_output is not None:
            metadata = {
                key: report[key]
                for key in (
                    "script_sha256",
                    "checkpoint_sha256",
                    "tokenizer_sha256",
                    "inputs_sha256",
                    "cases",
                    "denoising_steps",
                )
            }
            metadata["camera_order"] = CAMERAS
            metadata["rlinf"] = {
                **report["sources"]["rlinf"],
                **report["runtime"]["rlinf"],
            }
            with TemporaryDirectory(dir=args.reference_output.parent) as ref_tmp:
                pending = Path(ref_tmp) / "reference.npz"
                np.savez(
                    pending,
                    **{f"input_{name}": value for name, value in input_arrays.items()},
                    **{
                        f"rlinf_{name}": value
                        for name, value in outputs["rlinf"].items()
                    },
                    metadata=json.dumps(metadata),
                )
                report["reference_sha256"] = _sha256(pending)
                pending.replace(args.reference_output)


def _run(args: argparse.Namespace) -> int:
    output = args.output.resolve()
    if args.reference_output is not None:
        args.reference_output = args.reference_output.resolve()
        if output == args.reference_output:
            raise ValueError(
                "The JSON report and NPZ reference must have distinct paths"
            )
    inputs = (
        Path(__file__),
        REPO_ROOT / MODEL_CONFIG,
        args.checkpoint_dir / "model.safetensors",
        args.tokenizer,
        args.libero_root / "meta/tasks.jsonl",
        *(_libero_episode(args.libero_root, episode) for episode, _ in CASES),
    )
    input_paths = {path.resolve() for path in inputs}
    if output in input_paths:
        raise ValueError(f"Output paths must not overwrite an input file: {output}")
    report = {"mode": args.command, "status": "running", "passed": False}
    _write_report(output, report)
    try:
        if args.reference_output in input_paths:
            raise ValueError(
                f"Output paths must not overwrite an input file: {args.reference_output}"
            )
        report["script_sha256"] = _sha256(Path(__file__).resolve())
        _run_backends(args, report)
        report["status"] = (
            ("passed" if args.command == "run" else "exported")
            if report["passed"]
            else "failed"
        )
        _write_report(output, report)
    except Exception as exc:
        report.update(status="error", passed=False, error=str(exc))
        _write_report(output, report)
        raise
    return 0 if report["passed"] else 1


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run both backends and compare their outputs")
    reference = commands.add_parser(
        "reference", help="export the RLinf inputs and outputs"
    )
    for command in (run, reference):
        command.add_argument("--libero-root", type=Path, required=True)
        command.add_argument("--checkpoint-dir", type=Path, required=True)
        command.add_argument("--tokenizer", type=Path, required=True)
        command.add_argument(
            "--output", type=Path, required=True, help="path to the JSON report"
        )
        command.add_argument(
            "--reference-output",
            type=Path,
            required=command is reference,
            help="path to the NPZ reference bundle",
        )
    run.add_argument("--omni-python", type=Path, required=True)
    run.add_argument("--omni-src", type=Path, required=True)
    for command in (run, reference):
        command.add_argument(
            "--rlinf-batch-atol", type=_positive_or_zero, required=True
        )
        command.add_argument("--reorder-atol", type=_positive_or_zero, required=True)
    for option in ("atol", "omni-batch-atol"):
        run.add_argument(f"--{option}", type=_positive_or_zero, required=True)

    sample = commands.add_parser("sample", help="worker command used by run")
    sample.add_argument("backend", choices=("rlinf", "omni"))
    sample.add_argument("source", type=Path)
    sample.add_argument("checkpoint", type=Path)
    sample.add_argument("inputs", type=Path)
    sample.add_argument("output", type=Path)

    for command in (run, reference, sample):
        command.add_argument(
            "--rlinf-pytorch-numerics",
            action="store_true",
            help="use native OpenPI PyTorch numerics for the RLinf sampler",
        )

    args = parser.parse_args()
    if args.command != "sample":
        return _run(args)
    _sample(
        args.backend,
        args.source,
        args.checkpoint,
        args.inputs,
        args.output,
        rlinf_pytorch_numerics=args.rlinf_pytorch_numerics,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
