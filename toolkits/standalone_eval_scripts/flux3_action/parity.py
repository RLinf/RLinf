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

"""Compare the RLinf Flux Action adapter with native upstream execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description=(
            "Run numerical parity checks with a native Flux Action package and an "
            "indexed dataset. These checks require the upstream runtime and suitable hardware."
        )
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--index-dir", required=True)
    parser.add_argument(
        "--model-config",
        default=str(repo_root / "examples/embodiment/config/model/flux3_action.yaml"),
    )
    parser.add_argument(
        "--mode", choices=("eval", "sft", "velocity", "all"), default="all"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--revision")
    parser.add_argument("--subfolder")
    parser.add_argument("--split", default="train")
    parser.add_argument("--decoder", default="ffmpeg")
    parser.add_argument("--frame-hw", type=int, nargs=2, default=(360, 640))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rtol", type=float, default=2e-2)
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument("--output", help="Optional JSON report path.")
    return parser.parse_args()


def _load_policies(args: argparse.Namespace):
    from omegaconf import OmegaConf

    from rlinf.models.embodiment.flux3_action.checkpoint import load_flux3_checkpoint
    from rlinf.models.embodiment.flux3_action.policy import Flux3ActionPolicy
    from rlinf.utils.precision import torch_dtype_from_precision

    model_cfg = OmegaConf.load(args.model_config)
    dtype = torch_dtype_from_precision(model_cfg.precision)
    native = load_flux3_checkpoint(
        args.model_path,
        device=args.device,
        revision=args.revision,
        subfolder=args.subfolder,
    )
    native.set_compute_dtype(dtype)
    if model_cfg.get("num_inference_steps") is not None:
        native.config.num_inference_steps = int(model_cfg.num_inference_steps)

    # Native tensor I/O isolates model numerics from the Libero-specific codec.
    model_cfg.action_dim = int(native.config.action_dim)
    model_cfg.num_action_chunks = int(native.config.chunk_size)
    model_cfg.rotation = "none"
    model_cfg.state_input = "native"
    model_cfg.camera_sources = [
        f"camera_{index}" for index in range(len(native.config.camera_keys))
    ]
    policy = Flux3ActionPolicy(
        native,
        model_cfg=model_cfg,
        nft_num_steps=int(model_cfg.nft_num_steps),
        noise_level=float(model_cfg.noise_level),
    )
    reference = load_flux3_checkpoint(
        args.model_path,
        device=args.device,
        revision=args.revision,
        subfolder=args.subfolder,
        video_vae=native.video_vae,
        text_encoder=native.text_encoder,
    )
    reference.set_compute_dtype(dtype)
    reference.config.num_inference_steps = native.config.num_inference_steps
    return policy, reference


def _load_window(args: argparse.Namespace, native_config: Any) -> dict[str, Any]:
    from flux_action.data.droid.index import ROWS_FILENAME
    from flux_action.training.data import (
        WindowDataset,
        build_dataloader,
        load_manifest,
    )

    index_dir = Path(args.index_dir)
    dataset = WindowDataset(
        load_manifest(index_dir / "manifest.json"),
        args.source_root,
        index_dir / ROWS_FILENAME,
        seed=args.seed,
        rank=0,
        world_size=1,
        num_workers=1,
        windows_per_rank=args.batch_size,
        grad_accumulation=1,
        decoder=args.decoder,
        frame_hw=tuple(args.frame_hw),
        split=args.split,
        n_obs_steps=(
            native_config.n_obs_steps
            if native_config.inference_profile == "history"
            else None
        ),
    )
    loader = build_dataloader(dataset, in_process=True)
    return next(iter(loader))


def _observation(
    batch: dict[str, Any], native_config: Any, device: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    history = native_config.inference_profile == "history"
    observation: dict[str, Any] = {
        "state": batch["state"],
        "task": batch["task"],
    }
    for key in native_config.camera_keys:
        observation[key] = (
            batch[key][:, : native_config.n_obs_steps] if history else batch[key][:, 0]
        )
    if history:
        observation["command_history"] = batch["command_history"]

    env_obs: dict[str, Any] = {
        "state": observation["state"],
        "task_descriptions": observation["task"],
    }
    for index, key in enumerate(native_config.camera_keys):
        images = observation[key]
        if images.ndim == 4:
            images = images[:, None]
        env_obs[f"camera_{index}"] = images.permute(0, 1, 3, 4, 2).contiguous()
    if history:
        env_obs["command_history"] = observation["command_history"]

    import torch

    native = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in observation.items()
    }
    return env_obs, native


def _training_batch(batch: dict[str, Any], device: str) -> dict[str, Any]:
    import torch

    host_keys = {"task", "window_seed", "episode_index", "start"}
    return {
        key: (
            value
            if key in host_keys
            or key.startswith("images.")
            or not isinstance(value, torch.Tensor)
            else value.to(device)
        )
        for key, value in batch.items()
    }


def _max_error(actual, expected, rtol: float, atol: float) -> float:
    import torch

    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    return float((actual.float() - expected.float()).abs().max().item())


def _sft_parity(policy, reference, batch: dict[str, Any], args: argparse.Namespace):
    import torch

    batch = _training_batch(batch, args.device)
    policy.flux.train()
    reference.train()
    torch.manual_seed(args.seed)
    prepared = reference.prepare(batch)
    reference_loss, reference_info = reference(batch, prepared=prepared)
    torch.manual_seed(args.seed)
    output = policy.sft_forward(batch)
    report = {
        "loss_max_abs": _max_error(
            output["loss"], reference_loss, args.rtol, args.atol
        ),
        "reference_loss": float(reference_loss.detach()),
    }
    for output_key, native_key in (
        ("loss_video", "video_mse"),
        ("loss_action", "action_mse"),
    ):
        expected = torch.as_tensor(
            reference_info[native_key], device=reference_loss.device
        )
        report[f"{output_key}_max_abs"] = _max_error(
            output[output_key], expected, args.rtol, args.atol
        )
    if output["n_valid_windows"] != reference_info["n_valid_windows"]:
        raise AssertionError(
            "SFT valid-window counts differ: "
            f"adapter={output['n_valid_windows']}, native={reference_info['n_valid_windows']}"
        )
    return report


def _reference_velocity(
    reference,
    video,
    action,
    timesteps,
    video_ids,
    action_ids,
    conditioning,
    contexts,
):
    import torch
    from flux_action.models.text_encoder import VEC_DIM
    from flux_action.processing import packing

    action_key = f"x_{reference.modality}"
    kwargs = {
        "x_video": video,
        "x_video_ids": video_ids,
        "x_video_timesteps": timesteps[:, None].expand(video.shape[:2]),
        action_key: action,
        f"{action_key}_ids": action_ids,
        f"{action_key}_timesteps": timesteps[:, None].expand(action.shape[:2]),
        **conditioning,
        "x_video_cond_timesteps": torch.zeros(
            *conditioning["x_video_cond"].shape[:2], device=action.device
        ),
        f"{action_key}_cond_timesteps": torch.zeros(
            *conditioning[f"{action_key}_cond"].shape[:2], device=action.device
        ),
    }
    packed, seqlens = packing.pack_windows(kwargs, contexts, VEC_DIM)
    prediction = reference.dit(**reference._cast_inputs(packed), seqlens=seqlens)
    return prediction[action_key].reshape(action.shape).float()


def _velocity_parity(
    policy, reference, observation: dict[str, Any], args: argparse.Namespace
):
    import math

    import torch

    policy.flux.eval()
    reference.eval()
    encoded = policy.codec.encode(observation)
    batch = policy._prepare_native(policy.codec.native_batch(encoded, args.device))
    batch_size = encoded["state"].shape[0]
    _, _, _, _, joint_noise = policy._initial_streams(batch_size, policy.device)
    expected_joint, video_width, action_width = policy._joint_shape(batch_size)
    generator = torch.Generator().manual_seed(args.seed + 1)
    joint_x0 = torch.randn(expected_joint, generator=generator)
    timesteps = torch.full((batch_size,), 0.25)
    action_x0 = joint_x0[:, video_width:].reshape(
        batch_size, policy.flux.config.chunk_size, policy.flux.config.action_dim
    )
    action_noise = joint_noise[:, video_width:].reshape(action_x0.shape)
    x_t = (1.0 - timesteps[:, None, None]) * action_x0 + timesteps[
        :, None, None
    ] * action_noise
    forward_inputs = policy.codec.replay_observations(batch, encoded["prompts"])
    forward_inputs.update(
        nft_x0=action_x0,
        nft_joint_x0=joint_x0,
        nft_joint_noise=joint_noise,
    )
    with torch.no_grad():
        output = policy.nft_forward(
            forward_inputs,
            {
                "x_t": x_t.to(policy.device),
                "timesteps": timesteps.to(policy.device),
            },
            compute_values=False,
        )["v_theta"]

        video_tokens = policy._video_frames() * math.prod(policy.flux.config.latent_hw)
        video_channels = video_width // video_tokens
        video = (
            (1.0 - timesteps[:, None]) * joint_x0[:, :video_width]
            + timesteps[:, None] * joint_noise[:, :video_width]
        ).reshape(batch_size, -1, video_channels)
        conditioning, contexts = policy._conditioning(batch)
        video_ids, action_ids = policy._stream_ids(batch_size, policy.device)
        expected = _reference_velocity(
            reference,
            video.to(policy.device),
            x_t.to(policy.device),
            timesteps.to(policy.device),
            video_ids,
            action_ids,
            conditioning,
            contexts,
        )
    return {
        "velocity_max_abs": _max_error(output, expected, args.rtol, args.atol),
        "joint_width": video_width + action_width,
        "timestep": 0.25,
    }


def _eval_parity(
    policy,
    reference,
    env_observation: dict[str, Any],
    native_observation: dict[str, Any],
    args: argparse.Namespace,
):
    import torch

    policy.flux.eval()
    reference.eval()
    with torch.no_grad():
        actions, _ = policy.predict_action_batch(env_observation, mode="eval")
        native_reference = reference.predict_action_chunk(native_observation)
        expected = policy.codec.actions_to_env(native_reference)
        public_error = _max_error(actions, expected, args.rtol, args.atol)
        if not reference.prepare_inference(compile=False):
            raise RuntimeError(
                "The native prepared BF16 backend is unavailable for this package/device; "
                f"device={args.device}"
            )
        prepared = reference.predict_action_chunk(native_observation)
        prepared_error = _max_error(prepared, native_reference, args.rtol, args.atol)
    return {
        "public_eval_max_abs": public_error,
        "prepared_bf16_max_abs": prepared_error,
    }


def main() -> None:
    args = _parse_args()
    if args.batch_size < 1:
        raise ValueError(f"batch-size must be positive, got {args.batch_size}")
    policy, reference = _load_policies(args)
    batch = _load_window(args, policy.flux.config)
    env_observation, native_observation = _observation(
        batch, policy.flux.config, args.device
    )
    report: dict[str, Any] = {"mode": args.mode, "device": args.device}
    if args.mode in ("sft", "all"):
        report["sft"] = _sft_parity(policy, reference, batch, args)
    if args.mode in ("velocity", "all"):
        report["velocity"] = _velocity_parity(policy, reference, env_observation, args)
    if args.mode in ("eval", "all"):
        report["eval"] = _eval_parity(
            policy, reference, env_observation, native_observation, args
        )

    encoded = json.dumps(report, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded + "\n")
    from rlinf.utils.logging import get_logger

    get_logger().info(f"Flux3 parity checks passed:\n{encoded}")


if __name__ == "__main__":
    main()
