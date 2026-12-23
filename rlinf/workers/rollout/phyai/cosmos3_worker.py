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
"""Cosmos3 PhyAI rollout worker with native LoRA weight synchronization."""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from rlinf.config import torch_dtype_from_precision
from rlinf.models.embodiment.cosmos3.action_codec import (
    Cosmos3ActionCodec,
    build_policy_action_batch,
    encode_prompts,
)
from rlinf.models.embodiment.cosmos3.weight_mapping import actor_to_sglang_key
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


class Cosmos3PhyAIRolloutWorker(MultiStepRolloutWorker):
    """Run Cosmos3-Super rollouts through the PhyAI engine."""

    def init_worker(self):
        self.hf_model = Cosmos3PhyAIPolicy(
            OmegaConf.merge(self.model_cfg, self.cfg.rollout.model),
            torch.device(f"{self.torch_device_type}:{self.device}"),
            self._rank,
        )
        self.setup_sample_params()

    async def sync_model_from_actor(self):
        self.hf_model.ensure_engine()
        engine = self.hf_model.engine
        engine.begin_weight_update()
        try:
            await super().sync_model_from_actor()
        except BaseException:
            engine.abort_weight_update()
            raise
        report = engine.finish_weight_update(version=self.version)
        self.log_info(
            f"Cosmos3 PhyAI weight sync version={engine.version} report={report}"
        )

    def offload_model(self):
        self.hf_model.offload()
        self.torch_platform.empty_cache()

    def reload_model(self):
        # PhyAI stages its frozen backbone lazily on the next request.
        self.hf_model.ensure_engine()


class Cosmos3PhyAIPolicy(torch.nn.Module):
    """Translate native Cosmos3 rollout inputs to the PhyAI engine."""

    def __init__(self, cfg, device, rank):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.codec = Cosmos3ActionCodec(cfg)
        self.raw_action_dim = int(cfg.get("raw_action_dim", 10))
        self.engine = None
        self.action_dim = None
        self.precision = None
        self.generator = torch.Generator().manual_seed(
            int(cfg.get("seed", 1140)) + rank
        )

    def ensure_engine(self):
        if self.engine is not None:
            return
        from cosmos_framework.model.generator.tokenizers.wan2pt2_vae_4x16x16 import (
            WanVAE,
        )
        from phyai.device import DeviceBackend, register_device_backend
        from phyai.engine import Engine, EngineArgs
        from phyai.engine_config import DeviceConfig, EngineConfig, RuntimeConfig
        from phyai.models.cosmos3.main_cosmos3_policy import (
            Cosmos3PolicyArgs,
            Cosmos3PolicyEntry,
        )
        from transformers import AutoTokenizer

        checkpoint = Path(self.cfg.model_path)
        dtype = torch_dtype_from_precision(self.cfg.precision)
        if self.device.type == "npu":
            register_device_backend(DeviceBackend("npu", distributed_backend="gloo"))
        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint / "text_tokenizer", local_files_only=True
        )
        self.vae = WanVAE(vae_pth=str(self.cfg.wan_vae_path), dtype=dtype, device="cpu")
        settings = EngineConfig(
            device=DeviceConfig(target=str(self.device), params_dtype=dtype),
            runtime=RuntimeConfig(use_cuda_graph=False, num_threads=4),
        )
        launcher_keys = (
            "WORLD_SIZE",
            "RANK",
            "LOCAL_RANK",
            "MASTER_ADDR",
            "MASTER_PORT",
        )
        saved = {name: os.environ.pop(name, None) for name in launcher_keys}
        try:
            self.engine = Engine(
                EngineArgs(
                    plugin=Cosmos3PolicyEntry.name,
                    plugin_args=Cosmos3PolicyArgs(
                        checkpoint_dir=checkpoint,
                        staged_backbone=True,
                        weight_strict=True,
                        flow_shift=float(self.cfg.shift),
                        lora_rank=int(self.cfg.lora_rank),
                        lora_alpha=float(self.cfg.lora_alpha),
                    ),
                    config=settings,
                )
            )
        finally:
            os.environ.update(
                {key: value for key, value in saved.items() if value is not None}
            )
        self.action_dim = self.engine.entry.transformer.action_dim
        self.precision = dtype

    def load_state_dict(self, state_dict, strict=True):
        """Translate the native actor adapter keys for one received bucket."""
        mapped = {}
        for name, value in state_dict.items():
            key = actor_to_sglang_key(name)
            if key is None or key in mapped:
                raise ValueError(f"Invalid or duplicate Cosmos3 adapter key {name!r}")
            mapped[key] = value
        self.engine.update_weights(mapped)

    def offload(self):
        if self.engine is None:
            return
        self.engine.entry.offload_rollout()

    def _make_request(self, images, captions, seed, latent_size, domain_id):
        from phyai.models.cosmos3.requests_cosmos3_policy import (
            Cosmos3ActionRequest,
        )

        self.vae.model.to(self.device)
        self.vae.scale = tuple(x.to(self.device) for x in self.vae.scale)
        self.vae.device = self.device
        try:
            pixels = images.to(self.device, torch.float32) / 127.5 - 1.0
            latents = self.vae.encode(pixels.to(self.precision)).detach()
        finally:
            self.vae.model.to("cpu")
        # Match OmniMoTModel._remove_padding_from_latent after encoding.
        height, width = latent_size
        latents = latents[..., :height, :width].contiguous()
        latents = torch.nn.functional.pad(
            latents, (0, 0, 0, 0, 0, (int(self.cfg.num_frames) - 1) // 4)
        )
        tokens = self.tokenizer(captions, return_tensors="pt", padding=True)
        return Cosmos3ActionRequest(
            text_ids=tokens["input_ids"],
            text_mask=tokens["attention_mask"],
            neg_text_ids=tokens["input_ids"],
            neg_text_mask=tokens["attention_mask"],
            video_shape=tuple(latents.shape[2:]),
            mode="policy",
            domain_id=int(domain_id),
            action_chunk=int(self.cfg.num_action_chunks),
            raw_action_dim=self.raw_action_dim,
            action_dim=self.action_dim,
            cond_video_latents=latents,
            fps=float(self.cfg.fps),
            num_inference_steps=int(self.cfg.num_inference_steps),
            guidance_scale=1.0,
            seed=seed,
        )

    @torch.no_grad()
    def predict_action_batch(self, env_obs, mode="eval", **kwargs):
        from cosmos_framework.inference.args import ModelMode

        tasks = self.codec.extract_tasks(env_obs)
        images = self.codec.concatenate_images(env_obs, len(tasks))
        if images is None:
            raise ValueError("Cosmos3 PhyAI rollout requires camera images")
        images = torch.from_numpy(images.copy())
        prompts = encode_prompts(tasks, self.codec.prompt_bytes)
        batches = [
            build_policy_action_batch(
                video=image.permute(2, 0, 1).unsqueeze(1).contiguous(),
                action=torch.zeros(int(self.cfg.num_action_chunks), self.action_dim),
                raw_action_dim=self.raw_action_dim,
                prompt=prompt,
                view_point=str(self.cfg.action_view_point),
                domain_name=str(self.cfg.domain_name),
                model_mode=ModelMode.POLICY,
                action_chunk_size=int(self.cfg.num_action_chunks),
                fps=int(self.cfg.fps),
                resolution=str(self.cfg.resolution),
                input_video_key="video",
                device="cpu",
                additional_view_description=self.cfg.get("action_view_description"),
            )
            for image, prompt in zip(images, tasks, strict=True)
        ]
        groups = defaultdict(list)
        for index, batch in enumerate(batches):
            original_size = batch["image_size"][0, 2:].tolist()
            latent_size = tuple(max(int(size) // 16, 1) for size in original_size)
            groups[(batch["ai_caption"][0], latent_size)].append(index)
        sampled = [None] * len(images)
        endpoints = [None] * len(images)
        for (caption, latent_size), indices in groups.items():
            pixels = torch.stack([batches[i]["video"][0][0][:, :1] for i in indices])
            domain_id = int(batches[indices[0]]["domain_id"][0].item())
            seed = int(torch.randint(2**31 - 1, (1,), generator=self.generator).item())
            request = self._make_request(
                pixels, [caption] * len(indices), seed, latent_size, domain_id
            )
            if mode == "train":
                result = self.engine.rollout_step(
                    request, noise_level=float(self.cfg.noise_level)
                )
                actions = result["action"].float().cpu()
                videos = result["video"].float().cpu()
                padded = torch.nn.functional.pad(
                    actions, (0, self.action_dim - self.raw_action_dim)
                )
                packed = torch.cat((videos.flatten(1), padded.flatten(1)), dim=1)
                for order, index in enumerate(indices):
                    endpoints[index] = packed[order]
            else:
                actions = (
                    self.engine.step(
                        replace(request, guidance_scale=float(self.cfg.guidance))
                    )
                    .float()
                    .cpu()
                )
            for order, index in enumerate(indices):
                sampled[index] = actions[order]

        actions = torch.from_numpy(
            np.stack([self.codec.action_to_env(x.numpy()) for x in sampled])
        ).float()
        result = {"prev_logprobs": torch.zeros_like(actions), "prev_values": None}
        if mode == "train":
            state = torch.stack(endpoints)
            result["forward_inputs"] = {
                "images": images,
                "prompts": prompts,
                "nft_x0": torch.stack(sampled),
                "nft_joint_x0": state,
                "nft_joint_noise": torch.randn(
                    state.shape, generator=self.generator, dtype=torch.float32
                ),
                "nft_noise_level": torch.zeros(len(images), dtype=torch.float32),
            }
        else:
            result["forward_inputs"] = {"action": actions.flatten(1)}
        return actions, result
