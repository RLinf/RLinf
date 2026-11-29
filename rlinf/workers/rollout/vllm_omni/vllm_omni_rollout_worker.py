# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""vLLM-Omni HTTP-backed embodied rollout worker with native WTE weight sync."""

from __future__ import annotations

import base64
import gc
import pickle
import random
import uuid
from dataclasses import dataclass
from typing import Any, Literal

import msgpack
import numpy as np
import requests
import torch
from omegaconf import DictConfig, OmegaConf
from torch.multiprocessing.reductions import reduce_tensor
from tqdm import tqdm

from rlinf.algorithms.prefix_off_policy.config import is_prefix_off_policy_loss
from rlinf.data.schema.embodied_types import (
    EnvPart,
    PolicyInput,
    PolicyOutput,
    PolicyPart,
    split_batch_value,
)
from rlinf.hybrid_engines.weight_syncer import WeightSyncer
from rlinf.hybrid_engines.weight_syncer.bucket_syncer import BucketWeightSyncer
from rlinf.models.embodiment.openpi import _resolve_action_horizon_and_chunk
from rlinf.models.embodiment.openpi.modules.model import (
    IMAGE_KEYS,
    Observation,
    preprocess_observation,
)
from rlinf.models.embodiment.openpi.transforms.apply import (
    apply_input_transform,
    apply_output_transform,
)
from rlinf.models.embodiment.openpi.transforms.env import repack_env_obs
from rlinf.models.embodiment.openpi.transforms.pipeline import (
    build_openpi_transforms,
)
from rlinf.scheduler import Channel, Cluster, Worker
from rlinf.utils.ckpt_convertor.openpi.openpi_to_openpi_pytorch import (
    new_to_old_state_dict,
)
from rlinf.utils.obs_compression import decompress_obs, infer_obs_batch_size
from rlinf.utils.placement import HybridComponentPlacement


def _pack_tensor(arr: Any) -> dict[str, Any]:
    if isinstance(arr, torch.Tensor):
        np_arr = arr.detach().cpu().contiguous().numpy()
    else:
        np_arr = np.ascontiguousarray(arr)
    return {
        "__tensor__": True,
        "dtype": str(np_arr.dtype),
        "shape": list(np_arr.shape),
        "data": np_arr.tobytes(),
    }


def _unpack_tensors(obj: Any) -> Any:
    if isinstance(obj, dict):
        if obj.get("__tensor__"):
            return (
                np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"]))
                .reshape(obj["shape"])
                .copy()
            )
        return {k: _unpack_tensors(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unpack_tensors(v) for v in obj]
    return obj


def _cuda_device_uuid(device_index: int = 0) -> str:
    return str(torch.cuda.get_device_properties(device_index).uuid)


class VllmOmniHTTPClient:
    """HTTP + msgpack client for vLLM-Omni policy rollout and native WTE weight sync."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 120.0,
        wte_backend: str = "ipc",
        nccl_lib_path: str | None = None,
        device_index: int = 0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.wte_backend = wte_backend
        self.nccl_lib_path = nccl_lib_path
        self.device_index = device_index
        self._session = requests.Session()
        self._wte_initialized = False
        self._nccl_sender = None

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self._session.post(
            f"{self.base_url}{path}",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> dict[str, Any]:
        return self._post("/init_weight_transfer_engine", {"init_info": init_info})

    def get_capabilities(self) -> dict[str, Any]:
        resp = self._session.get(f"{self.base_url}/v1/rl/capabilities", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def get_weight_version(self) -> str:
        resp = self._session.get(f"{self.base_url}/get_weight_version", timeout=self.timeout)
        resp.raise_for_status()
        return str(resp.json()["weight_version"])

    def batch_step(self, payload: dict[str, Any]) -> dict[str, Any]:
        def _default(x: Any) -> Any:
            if isinstance(x, (torch.Tensor, np.ndarray)):
                return _pack_tensor(x)
            raise TypeError(f"Unsupported msgpack type: {type(x)}")

        body = msgpack.packb(payload, default=_default, use_bin_type=True)
        resp = self._session.post(
            f"{self.base_url}/v1/realtime/batch_step",
            data=body,
            headers={
                "Content-Type": "application/msgpack",
                "Accept": "application/msgpack",
            },
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"vLLM-Omni batch_step failed with HTTP {resp.status_code}: {resp.content[:512]!r}"
            )
        return _unpack_tensors(msgpack.unpackb(resp.content, raw=False))

    def ensure_wte_initialized(self, packed: bool = False) -> None:
        if self._wte_initialized:
            return
        if self.wte_backend == "nccl":
            from rlinf.workers.rollout.nccl_wte_sender import NcclWteSender
            self._nccl_sender = NcclWteSender(
                device_index=self.device_index,
                nccl_lib_path=self.nccl_lib_path,
            )
            self._nccl_sender.init_group([self], packed=packed)
            self._wte_initialized = True
            return
        resp = self._session.post(
            f"{self.base_url}/init_weight_transfer_engine",
            json={"init_info": {"packed": packed}},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        self._wte_initialized = True

    def start_weight_update(self, update_id: str) -> dict[str, Any]:
        self.ensure_wte_initialized()
        resp = self._session.post(
            f"{self.base_url}/start_weight_update",
            json={"update_id": update_id},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def update_weights_ipc(
        self,
        tensors: dict[str, torch.Tensor],
        device_index: int = 0,
    ) -> dict[str, Any]:
        if not tensors:
            return {"message": "empty"}
        dev_uuid = _cuda_device_uuid(device_index)
        cuda_device = torch.device(f"cuda:{device_index}")
        names: list[str] = []
        dtype_names: list[str] = []
        shapes: list[list[int]] = []
        ipc_handles: list[dict[str, tuple]] = []
        live_cuda_tensors: list[torch.Tensor] = []
        for name, tensor in tensors.items():
            t = tensor.detach().to(device=cuda_device).contiguous()
            live_cuda_tensors.append(t)
            names.append(name)
            dtype_names.append(str(t.dtype).replace("torch.", ""))
            shapes.append(list(t.shape))
            _func, args = reduce_tensor(t)
            ipc_handles.append({dev_uuid: args})
        torch.cuda.synchronize(cuda_device)
        handles_b64 = base64.b64encode(pickle.dumps(ipc_handles)).decode("ascii")
        resp = self._session.post(
            f"{self.base_url}/update_weights",
            json={
                "update_info": {
                    "names": names,
                    "dtype_names": dtype_names,
                    "shapes": shapes,
                    "ipc_handles_pickled": handles_b64,
                }
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        del live_cuda_tensors
        return resp.json()

    def finish_weight_update(
        self,
        update_id: str,
        weight_version: str,
    ) -> dict[str, Any]:
        resp = self._session.post(
            f"{self.base_url}/finish_weight_update",
            json={"update_id": update_id, "weight_version": weight_version},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def abort_weight_update(self, update_id: str) -> dict[str, Any]:
        resp = self._session.post(
            f"{self.base_url}/abort_weight_update",
            json={"update_id": update_id},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()


class _VllmOmniWTEWeightTarget(torch.nn.Module):
    """BucketWeightSyncer target that streams actor weights to vLLM-Omni via native WTE."""

    def __init__(self, client: VllmOmniHTTPClient, device_index: int = 0) -> None:
        super().__init__()
        self.client = client
        self.device_index = device_index
        self.loaded_count = 0

    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ) -> None:
        del strict, assign
        normalized = {
            (name[len("model.") :] if name.startswith("model.") else name): tensor
            for name, tensor in state_dict.items()
            if not name.startswith("value_head.") and not name.startswith("model.value_head.")
        }
        if not normalized:
            return
        converted = new_to_old_state_dict(normalized)
        if self.client.wte_backend == "nccl":
            self.client.ensure_wte_initialized()
            self.client._nccl_sender.broadcast_tensors(converted, [self.client])
        else:
            self.client.update_weights_ipc(converted, device_index=self.device_index)
        self.loaded_count += len(converted)


@dataclass(frozen=True)
class _OmniSamplingPlan:
    sigmas: np.ndarray
    denoise_inds: torch.Tensor
    action_chunk: int
    action_dim: int


class VllmOmniRolloutWorker(Worker):
    """Embodied rollout worker backed by an external vLLM-Omni HTTP server."""

    def __init__(self, cfg: DictConfig) -> None:
        Worker.__init__(self)
        self.cfg = cfg
        self._omni_cfg = cfg.rollout.get("vllm_omni", {})
        server_urls = self._omni_cfg.get("server_urls", None)
        if server_urls:
            urls = list(server_urls)
            self._server_url = str(urls[self._rank % len(urls)])
        else:
            self._server_url = str(self._omni_cfg.get("server_url", "http://127.0.0.1:8100"))
        self._timeout = float(self._omni_cfg.get("timeout", 120.0))
        ipc_devices = self._omni_cfg.get("ipc_device_indices", None)
        if ipc_devices:
            devs = list(ipc_devices)
            self._ipc_device_index = int(devs[self._rank % len(devs)])
        else:
            self._ipc_device_index = int(self._omni_cfg.get("ipc_device_index", 0))
        self._transport_image_dtype = str(self._omni_cfg.get("image_transport_dtype", "float16"))

        self.only_eval = bool(cfg.runner.get("only_eval", False))
        self.model_cfg = cfg.rollout.model if self.only_eval else cfg.actor.model
        self.actor_group_name = (
            cfg.actor.get("group_name", None)
            if cfg.get("actor", None) is not None
            else None
        )
        self.num_pipeline_stages = int(cfg.rollout.pipeline_stage_num)
        self.placement = HybridComponentPlacement(cfg, Cluster())
        rollout_world_size = self.placement.get_world_size("rollout")
        self.actor_weight_src_rank = 0
        self._weight_sync_rollout_ranks = list(range(rollout_world_size))
        self._weight_sync_is_sender = self._rank == 0

        train_env_cfg = cfg.env.get("train", None)
        eval_env_cfg = cfg.env.get("eval", None)
        self.enable_train = not self.only_eval and train_env_cfg is not None
        self.enable_eval = (
            cfg.runner.get("val_check_interval", -1) > 0 or self.only_eval
        )
        self.rollout_epoch = (
            int(train_env_cfg.rollout_epoch) if train_env_cfg is not None else 1
        )
        self.eval_rollout_epoch = (
            int(eval_env_cfg.rollout_epoch) if self.enable_eval else 1
        )
        self.total_num_train_envs = (
            int(train_env_cfg.total_num_envs) if self.enable_train else 0
        )
        self.total_num_eval_envs = (
            int(eval_env_cfg.total_num_envs) if self.enable_eval else 0
        )
        self.train_batch_size = self.total_num_train_envs // self.num_pipeline_stages
        self.eval_batch_size = self.total_num_eval_envs // self.num_pipeline_stages
        self.n_train_chunk_steps = (
            int(train_env_cfg.max_steps_per_rollout_epoch)
            // int(self.model_cfg.num_action_chunks)
            if self.enable_train
            else 0
        )
        self.n_eval_chunk_steps = (
            int(eval_env_cfg.max_steps_per_rollout_epoch)
            // int(self.model_cfg.num_action_chunks)
            if self.enable_eval
            else 0
        )
        self.collect_transitions = bool(cfg.rollout.get("collect_transitions", False))
        self.algorithm_cfg = cfg.get("algorithm", {})
        self.enable_prefix = is_prefix_off_policy_loss(
            self.algorithm_cfg.get("loss_type")
        )
        self.collect_prev_infos = bool(cfg.rollout.get("collect_prev_infos", True))
        self.version = 0
        self._step_counter = 0

        self.weight_syncer = None
        self._sync_weight_comm_options = None
        if not self.only_eval:
            weight_syncer_cfg = OmegaConf.select(cfg, "weight_syncer", default=None)
            if weight_syncer_cfg is None:
                raise ValueError("weight_syncer config must be provided for vllm_omni training")
            self.weight_syncer = WeightSyncer.create(weight_syncer_cfg)
            self._sync_weight_comm_options = self.weight_syncer.comm_options

        self._client: VllmOmniHTTPClient | None = None
        self._weight_target: _VllmOmniWTEWeightTarget | None = None
        self._input_transform_fn = None
        self._output_transform_fn = None
        self._openpi_config_name = ""
        self._state_indices: list[int] | None = None
        self._num_images = 3
        self._model_action_horizon = 10
        self._model_action_dim = 32
        self._num_steps = 3

    @property
    def collect_raw_transition_obs(self) -> bool:
        return self.collect_transitions and not self.enable_prefix

    def init_worker(self) -> None:
        self._launcher = None
        if bool(self._omni_cfg.get("auto_launch", False)):
            import os
            from urllib.parse import urlparse
            from rlinf.workers.rollout.wte_http_client import (
                ManagedHttpServerLauncher,
                ManagedServerConfig,
            )
            parsed = urlparse(self._server_url)
            port = parsed.port or (8100 + self._rank)
            host = parsed.hostname or "127.0.0.1"
            omni_bin = str(self._omni_cfg.get("server_bin", "vllm-omni"))
            model_path = str(self._omni_cfg.get("model_path", self.model_cfg.model_path))
            gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", str(self._ipc_device_index))
            extra_env = {
                "VLLM_OMNI_PI05_COMPILE": "1" if bool(self._omni_cfg.get("compile_policy", False)) else "0",
                "VLLM_SERVER_DEV_MODE": "0",
            }
            cmd = [
                omni_bin, "serve", model_path, "--omni",
                "--host", host, "--port", str(port),
                "--enforce-eager", "--disable-log-stats",
            ]
            deploy_cfg = self._omni_cfg.get("deploy_config", None)
            if deploy_cfg:
                cmd.extend(["--deploy-config", str(deploy_cfg)])
            else:
                cmd.extend(["--weight-transfer-config", '{"backend":"ipc"}'])
            log_dir = str(self._omni_cfg.get("server_log_dir", "/tmp/rlinf_omni_servers"))
            self._launcher = ManagedHttpServerLauncher(
                ManagedServerConfig(
                    command=cmd,
                    host=host,
                    port=port,
                    gpu_ids=gpu_id,
                    env=extra_env,
                    log_path=f"{log_dir}/omni_rank{self._rank}_gpu{gpu_id}.log",
                    startup_timeout_s=float(self._omni_cfg.get("startup_timeout_s", 300.0)),
                )
            )
            self._launcher.start(wait_ready=True)

        wte_backend = str(self._omni_cfg.get("weight_transfer_backend", "ipc"))
        nccl_lib_path = self._omni_cfg.get("nccl_lib_path", None)
        self._client = VllmOmniHTTPClient(
            self._server_url,
            timeout=self._timeout,
            wte_backend=wte_backend,
            nccl_lib_path=str(nccl_lib_path) if nccl_lib_path else None,
            device_index=self._ipc_device_index,
        )
        caps = self._client.get_capabilities()
        if not self.only_eval:
            if not caps.get("train_trace"):
                raise RuntimeError(f"vLLM-Omni server at {self._server_url} lacks train_trace capability: {caps}")
            if not caps.get("weight_reload"):
                raise RuntimeError(f"vLLM-Omni server at {self._server_url} lacks weight_reload capability: {caps}")
        ver_str = str(caps.get("weight_version", "0"))
        self.version = int(ver_str) if ver_str.isdigit() else 0

        openpi_cfg = self.model_cfg.get("openpi", {})
        self._num_images = int(openpi_cfg.get("num_images_in_input", 3))
        self._openpi_config_name = str(openpi_cfg.get("config_name", ""))
        self._model_action_horizon, _ = _resolve_action_horizon_and_chunk(self.model_cfg, openpi_cfg)
        self._model_action_dim = int(openpi_cfg.get("model_action_dim", 32))
        self._num_steps = int(self.model_cfg.num_steps)
        state_indices = openpi_cfg.get("state_indices")
        self._state_indices = list(state_indices) if state_indices else None

        data_kwargs = OmegaConf.select(self.model_cfg, "openpi_data", default=None)
        if data_kwargs is not None:
            data_kwargs = OmegaConf.to_container(data_kwargs, resolve=True)
        input_transforms, output_transforms = build_openpi_transforms(
            self.model_cfg.model_path,
            self._openpi_config_name,
            data_kwargs=data_kwargs,
        )
        from openpi.transforms import compose

        self._input_transform_fn = compose(input_transforms)
        self._output_transform_fn = compose(output_transforms)
        self._weight_target = _VllmOmniWTEWeightTarget(self._client, device_index=self._ipc_device_index)
        self.log_info(
            f"VllmOmniRolloutWorker[rank={self._rank}] connected to {self._server_url} "
            f"(version={self.version}, ipc_device={self._ipc_device_index})."
        )

    def _select_configured_state(self, states: Any) -> Any:
        indices = self._state_indices
        if not indices or states.shape[-1] == len(indices):
            return states
        if torch.is_tensor(states):
            return states.index_select(-1, torch.as_tensor(indices, device=states.device))
        return np.asarray(states)[..., indices]

    def _build_preprocessed(self, env_obs: dict[str, Any]) -> tuple[dict[str, Any], Observation]:
        assert self._input_transform_fn is not None
        repacked = repack_env_obs(
            self._openpi_config_name,
            env_obs,
            select_state=self._select_configured_state,
        )
        transformed = apply_input_transform(self._input_transform_fn, repacked)
        obs = preprocess_observation(Observation.from_dict(transformed), train=False)
        image_keys = IMAGE_KEYS[:3]
        np_dtype = np.float16 if self._transport_image_dtype == "float16" else np.float32
        images_nchw = [
            obs.images[k].detach().cpu().permute(0, 3, 1, 2).contiguous().numpy().astype(np_dtype, copy=False)
            for k in image_keys
        ]
        image_masks = [obs.image_masks[k].detach().cpu().bool().numpy() for k in image_keys]
        preprocessed = {
            "images": images_nchw,
            "image_masks": image_masks,
            "lang_tokens": obs.tokenized_prompt.detach().cpu().long().numpy(),
            "lang_masks": obs.tokenized_prompt_mask.detach().cpu().bool().numpy(),
        }
        return preprocessed, obs

    def _build_rollout_plan(self, batch_size: int) -> _OmniSamplingPlan:
        openpi_cfg = self.model_cfg.get("openpi", {})
        num_steps = self._num_steps
        action_chunk = int(self.model_cfg.num_action_chunks)
        action_dim = int(self.model_cfg.action_dim)
        ignore_last = bool(openpi_cfg.get("ignore_last", False))
        last = num_steps - 2 if ignore_last else num_steps - 1
        selected = random.randint(0, max(last, 0))
        denoise_inds = torch.full((batch_size, num_steps), selected, dtype=torch.int64)
        noise_method = str(openpi_cfg.get("noise_method", "flow_sde"))
        noise_level = float(openpi_cfg.get("noise_level", 0.5))
        sigmas = np.zeros((batch_size, num_steps), dtype=np.float32)
        if noise_method == "flow_sde" and noise_level != 0.0:
            timesteps = np.concatenate(
                [np.linspace(1.0, 1.0 / num_steps, num_steps, dtype=np.float32), np.zeros(1, dtype=np.float32)]
            )
            denom = np.where(timesteps == 1.0, timesteps[1], timesteps)
            schedule = noise_level * np.sqrt(timesteps / (1.0 - denom))[:-1]
            sigmas[:, selected] = schedule[selected]
        return _OmniSamplingPlan(
            sigmas=sigmas,
            denoise_inds=denoise_inds,
            action_chunk=action_chunk,
            action_dim=action_dim,
        )

    @Worker.timer("predict")
    def predict(
        self, env_obs: dict[str, Any], mode: Literal["train", "eval"] = "eval"
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        assert self._client is not None and self._output_transform_fn is not None
        preprocessed, processed = self._build_preprocessed(env_obs)
        batch_size = int(preprocessed["lang_tokens"].shape[0])
        self._step_counter += 1

        plan = None
        if mode == "train":
            plan = self._build_rollout_plan(batch_size)
            preprocessed["sigmas"] = plan.sigmas

        resp = self._client.batch_step(
            {
                "mode": "policy_inference",
                "request_id": f"rlinf-{uuid.uuid4().hex}",
                "step_id": self._step_counter,
                "expected_policy_version": str(self.version),
                "num_inference_steps": self._num_steps,
                "return_trajectory_latents": mode == "train",
                "batched_response": True,
                "preprocessed_inputs": preprocessed,
            }
        )
        model_actions = torch.from_numpy(np.asarray(resp["model_actions"], dtype=np.float32))
        actions = apply_output_transform(
            self._output_transform_fn,
            {"actions": model_actions, "state": processed.state.cpu()},
        )["actions"]
        requested_chunks = int(self.model_cfg.num_action_chunks)
        actions = actions[:, :requested_chunks].to(dtype=torch.float32).contiguous()

        if mode == "eval":
            return actions, {
                "prev_logprobs": None,
                "prev_values": None,
                "forward_inputs": {
                    "action": actions.reshape(batch_size, -1),
                    "model_action": model_actions.reshape(batch_size, -1),
                },
                "expert_label_flag": False,
            }

        assert plan is not None
        chains = torch.from_numpy(np.asarray(resp["chains"], dtype=np.float32))
        trans_lp = torch.from_numpy(np.asarray(resp["transition_logprobs"], dtype=np.float32))
        cropped = trans_lp[:, :, : plan.action_chunk, : plan.action_dim]
        selected = plan.denoise_inds[:, 0]
        prev_logprobs = cropped[torch.arange(batch_size), selected].to(torch.float32).contiguous()

        state = processed.state.cpu().to(torch.float32)
        if state.shape[-1] < self._model_action_dim:
            state = torch.nn.functional.pad(state, (0, self._model_action_dim - state.shape[-1]))
        forward_inputs = {
            "chains": chains.contiguous(),
            "denoise_inds": plan.denoise_inds.contiguous(),
            "obs_state": state.contiguous(),
            "tokenized_prompt": processed.tokenized_prompt.cpu().contiguous(),
            "tokenized_prompt_mask": processed.tokenized_prompt_mask.cpu().contiguous(),
            "action": actions.reshape(batch_size, -1).contiguous(),
            "model_action": model_actions.reshape(batch_size, -1).contiguous(),
        }
        for key in IMAGE_KEYS:
            forward_inputs[f"obs_image__{key}"] = processed.images[key].cpu().contiguous()
            forward_inputs[f"obs_image_mask__{key}"] = processed.image_masks[key].cpu().contiguous()

        return actions, {
            "prev_logprobs": prev_logprobs,
            "prev_values": None,
            "forward_inputs": forward_inputs,
            "expert_label_flag": False,
        }

    # ------------------------------------------------------------------
    # RLinf Channel / Ray Runner Lifecycle (mirrors PhyAIRolloutWorker)
    # ------------------------------------------------------------------
    @staticmethod
    def _infer_policy_input_batch_size(policy_input: PolicyInput) -> int:
        return infer_obs_batch_size(policy_input.obs)

    @staticmethod
    def _decompress_policy_input(policy_input: PolicyInput) -> PolicyInput:
        policy_input.obs = decompress_obs(policy_input.obs)
        for env_part in policy_input.env_parts:
            if env_part is not None and env_part.next_obs is not None:
                env_part.next_obs = decompress_obs(env_part.next_obs)
        return policy_input

    @classmethod
    def _merge_policy_inputs(cls, policy_inputs: list[PolicyInput]) -> PolicyInput:
        return PolicyInput.merge(
            [cls._decompress_policy_input(item) for item in policy_inputs]
        )

    async def _receive_policy_input(
        self,
        channel: Channel,
        tag: str,
        stage_id: int,
    ) -> PolicyInput:
        return await self.recv_from(
            group_name=self.cfg.env.group_name,
            channel=channel,
            tag=f"train_{tag}",
            route_key=stage_id,
            async_op=True,
            batch_size=self.train_batch_size,
            merge_fn=self._merge_policy_inputs,
            infer_batch_size_fn=self._infer_policy_input_batch_size,
        ).async_wait()

    def _build_policy_output(self, result: dict[str, Any]) -> PolicyOutput:
        return PolicyOutput(
            prev_logprobs=result["prev_logprobs"] if self.collect_prev_infos else None,
            prev_values=result["prev_values"] if self.collect_prev_infos else None,
            intervene_flags=None,
            forward_inputs=result["forward_inputs"],
            versions=torch.full_like(
                result["prev_logprobs"], float(self.version), dtype=torch.float32
            )
            if self.collect_prev_infos and result["prev_logprobs"] is not None
            else None,
        )

    def _publish_env_part(
        self,
        env_part: EnvPart,
        policy_obs: dict[str, Any] | None,
        actor_channel: Channel,
    ) -> None:
        next_obs = env_part.next_obs if env_part.next_obs is not None else policy_obs
        actor_channel.put(
            env_part.complete(
                next_obs=(next_obs if self.collect_raw_transition_obs else None),
                next_rlt_obs=None,
                final_prev_values=None,
            ),
            async_op=True,
        )

    def _publish_env_parts(
        self,
        policy_input: PolicyInput,
        actor_channel: Channel,
    ) -> None:
        if not policy_input.env_parts:
            return
        needs_policy_obs = any(
            part is not None
            and (
                self.collect_raw_transition_obs
                or (part.requires_inference and part.next_obs is None)
            )
            for part in policy_input.env_parts
        )
        policy_observations = (
            split_batch_value(policy_input.obs, policy_input.request_sizes)
            if needs_policy_obs
            else [None] * len(policy_input.env_parts)
        )
        for env_part, policy_obs in zip(policy_input.env_parts, policy_observations):
            if env_part is not None:
                self._publish_env_part(env_part, policy_obs, actor_channel)

    @staticmethod
    def _split_actions(actions: torch.Tensor, sizes: list[int]) -> list[torch.Tensor]:
        return [shard.contiguous() for shard in torch.split(actions, sizes, dim=0)]

    def _send_actions(
        self,
        channel: Channel,
        actions: torch.Tensor,
        stage_id: int,
    ) -> None:
        self.send_to(
            group_name=self.cfg.env.group_name,
            channel=channel,
            data=actions.detach().cpu().contiguous(),
            tag="policy",
            route_key=stage_id,
            async_op=True,
            batch_size=self.train_batch_size,
            split_fn=self._split_actions,
        )

    @Worker.timer("generate_one_epoch")
    async def generate_one_epoch(
        self,
        input_channel: Channel,
        output_channel: Channel,
        actor_channel: Channel,
    ) -> None:
        for _ in range(self.n_train_chunk_steps):
            for stage_id in range(self.num_pipeline_stages):
                policy_input = await self._receive_policy_input(
                    input_channel, "policy", stage_id
                )
                if policy_input.is_last:
                    raise ValueError("Received a final input in the policy stream.")
                transition_obs = (
                    policy_input.obs if self.collect_raw_transition_obs else {}
                )
                if policy_input.requires_inference:
                    actions, result = self.predict(policy_input.obs, mode="train")
                    policy_output = self._build_policy_output(result)
                    self._send_actions(output_channel, actions.contiguous(), stage_id)
                    trajectory_part = PolicyPart(
                        sources=policy_input.sources,
                        obs=transition_obs,
                        output=policy_output,
                    )
                else:
                    trajectory_part = PolicyPart(
                        sources=policy_input.sources,
                        obs=transition_obs,
                        external_actions=policy_input.external_actions,
                    )
                actor_channel.put(trajectory_part, async_op=True)
                self._publish_env_parts(policy_input, actor_channel)

        for stage_id in range(self.num_pipeline_stages):
            policy_input = await self._receive_policy_input(
                input_channel, "policy", stage_id
            )
            if not policy_input.is_last:
                raise ValueError("Expected a final policy input at epoch end.")
            self._publish_env_parts(policy_input, actor_channel)

    @Worker.timer("rollout/generate")
    async def generate(
        self,
        input_channel: Channel,
        output_channel: Channel,
        actor_channel: Channel,
    ) -> None:
        for _ in tqdm(
            range(self.rollout_epoch),
            desc="Generating Rollout Epochs (vLLM-Omni)",
            disable=(self._rank != 0),
        ):
            await self.generate_one_epoch(input_channel, output_channel, actor_channel)

    @staticmethod
    def _merge_obs_batches(obs_batches: list[dict[str, Any]]) -> dict[str, Any]:
        if not obs_batches:
            return {}
        obs_batches = [decompress_obs(obs_batch) for obs_batch in obs_batches]
        obs_dicts = [
            obs_batch["obs"] if "obs" in obs_batch else obs_batch
            for obs_batch in obs_batches
        ]
        merged: dict[str, Any] = {}
        for key in obs_dicts[0]:
            values = [obs_dict[key] for obs_dict in obs_dicts]
            first = next((value for value in values if value is not None), None)
            if first is None:
                merged[key] = None
            elif isinstance(first, torch.Tensor):
                merged[key] = torch.cat(values, dim=0)
            elif isinstance(first, list):
                merged[key] = [item for value in values for item in value]
            else:
                merged[key] = values
        return {"obs": merged}

    @Worker.timer("evaluate")
    async def evaluate(self, input_channel: Channel, output_channel: Channel) -> None:
        for _ in tqdm(
            range(self.eval_rollout_epoch),
            desc="Evaluating Rollout Epochs (vLLM-Omni)",
            disable=(self._rank != 0),
        ):
            for _ in range(self.n_eval_chunk_steps):
                for stage_id in range(self.num_pipeline_stages):
                    env_output = await self.recv_from(
                        group_name=self.cfg.env.group_name,
                        channel=input_channel,
                        tag="eval_rollout_results",
                        route_key=stage_id,
                        async_op=True,
                        batch_size=self.eval_batch_size,
                        merge_fn=self._merge_obs_batches,
                        infer_batch_size_fn=infer_obs_batch_size,
                    ).async_wait()
                    actions, _ = self.predict(env_output["obs"], mode="eval")
                    self.send_to(
                        group_name=self.cfg.env.group_name,
                        channel=output_channel,
                        data=actions.detach().cpu().contiguous(),
                        tag="eval_rollout_results",
                        route_key=stage_id,
                        async_op=True,
                        batch_size=self.eval_batch_size,
                    )

    @Worker.timer("sync_model_from_actor")
    async def sync_model_from_actor(self) -> None:
        """Receive actor weights via BucketWeightSyncer and push to vLLM-Omni via native WTE."""
        if self._client is None or self._weight_target is None:
            raise RuntimeError("init_worker() must be called before weight sync.")
        if self.weight_syncer is None or not isinstance(self.weight_syncer, BucketWeightSyncer):
            raise NotImplementedError("VllmOmniRolloutWorker requires BucketWeightSyncer.")

        async def recv_func() -> Any:
            return await self.broadcast(
                None,
                groups=[
                    (self.actor_group_name, self.actor_weight_src_rank),
                    (self._group_name, self._weight_sync_rollout_ranks),
                ],
                src=(self.actor_group_name, self.actor_weight_src_rank),
                async_op=True,
                options=self._sync_weight_comm_options,
            ).async_wait()

        async def send_func(data: Any) -> None:
            if not self._weight_sync_is_sender:
                return
            actor_world_size = self.placement.get_world_size("actor")
            for actor_rank in range(actor_world_size):
                await self.send(
                    data,
                    dst_group_name=self.actor_group_name,
                    dst_rank=actor_rank,
                    async_op=True,
                    options=self._sync_weight_comm_options,
                ).async_wait()

        if not self.weight_syncer.receiver_initialized():
            await self.weight_syncer.init_receiver(
                state_dict=None,
                recv=recv_func,
                send=send_func,
            )

        self._weight_target.loaded_count = 0
        next_ver = str(self.version + 1)
        update_id = f"rlinf-rank{self._rank}-v{next_ver}-{uuid.uuid4().hex[:8]}"
        self._client.start_weight_update(update_id=update_id)
        try:
            applied_version = await self.weight_syncer.apply(
                self._weight_target,
                recv_func,
            )
            fin = self._client.finish_weight_update(
                update_id=update_id,
                weight_version=str(applied_version),
            )
        except Exception:
            self._client.abort_weight_update(update_id=update_id)
            raise
        actual_ver = str(fin.get("weight_version", applied_version))
        self.version = int(actual_ver) if actual_ver.isdigit() else int(applied_version)
        self.log_info(
            f"vLLM-Omni WTE weight sync applied: version={self.version}, "
            f"loaded={self._weight_target.loaded_count}."
        )
        gc.collect()
        if self.torch_platform is not None:
            self.torch_platform.empty_cache()

    def set_global_step(self, global_step: int) -> None:
        del global_step

    def sync_model_from_actor_state_dict(self, state_dict: dict[str, torch.Tensor]) -> str:
        """Direct helper for pushing an actor state_dict to vLLM-Omni via native WTE."""
        assert self._client is not None and self._weight_target is not None
        next_ver = str(self.version + 1)
        update_id = f"rlinf-sync-v{next_ver}-{uuid.uuid4().hex[:8]}"
        self._client.start_weight_update(update_id=update_id)
        try:
            self._weight_target.load_state_dict(state_dict, strict=False)
            fin = self._client.finish_weight_update(update_id=update_id, weight_version=next_ver)
        except Exception:
            self._client.abort_weight_update(update_id=update_id)
            raise
        actual_ver = str(fin.get("weight_version", next_ver))
        self.version = int(actual_ver) if actual_ver.isdigit() else self.version + 1
        return actual_ver
