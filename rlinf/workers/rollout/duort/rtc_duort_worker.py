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

"""Asynchronous Real-Time Control (RTC) rollout worker backed by ``duort.Engine``."""

from __future__ import annotations

import time

from omegaconf import DictConfig
from tqdm import tqdm

from rlinf.data.schema.embodied_types import RTCActionResponse, RTCRequest
from rlinf.scheduler import Channel, ComponentPlacement, Worker
from rlinf.workers.rollout.duort.duort_rollout_worker import DuoRTRolloutWorker


class RTCDuoRTRolloutWorker(DuoRTRolloutWorker):
    """Serve asynchronous RTC bootstrap and replan requests via ``duort.Engine``."""

    def __init__(
        self, cfg: DictConfig, placement: ComponentPlacement | None = None
    ) -> None:
        super().__init__(cfg, placement)
        rtc_cfg = self.cfg.runner.get("rtc", {})
        self.inject_delay_ms = float(rtc_cfg.get("inject_delay_ms", 0.0))
        self.fixed_delay_steps = int(rtc_cfg.get("fixed_delay_steps", 0))
        self.eval_chunk_pause_seconds = float(rtc_cfg.get("chunk_pause_seconds", 0.0))
        self.rtc_async_slow = bool(self._duort_cfg.get("rtc_async_slow", False))
        self._default_max_slice_ms = 4.0 if self.rtc_async_slow else 100.0

    async def evaluate(self, input_channel: Channel, output_channel: Channel) -> None:
        """Serve RTC requests until the env worker sends an explicit ``stop``."""
        if self._engine is None:
            raise RuntimeError("init_worker() must be called before DuoRT rollout.")
        self._engine.resume()
        pbar = tqdm(desc="Evaluating DuoRT RTC Rollout", disable=(self._rank != 0))
        try:
            while True:
                rtc_request: RTCRequest = await self.recv_from(
                    group_name=self.cfg.env.group_name,
                    channel=input_channel,
                    tag="eval_rtc",
                    route_key=0,
                    async_op=True,
                    batch_size=self.total_num_eval_envs,
                    merge_fn=lambda items: items[0],
                    infer_batch_size_fn=lambda _data: 1,
                ).async_wait()
                if rtc_request.request_type == "stop":
                    break
                self.send_to(
                    group_name=self.cfg.env.group_name,
                    channel=output_channel,
                    data=self._predict_rtc(rtc_request),
                    tag="eval_rtc",
                    route_key=0,
                    batch_size=self.total_num_eval_envs,
                    split_fn=lambda data, _sizes: [data],
                )
                pbar.update(1)
        finally:
            pbar.close()
            self._engine.pause()

    @Worker.timer("predict_rtc")
    def _predict_rtc(self, rtc_request: RTCRequest) -> RTCActionResponse:
        start_time = time.time()
        wait_slow = (
            rtc_request.request_type != "replan" if self.rtc_async_slow else True
        )
        actions, result = self.predict(
            rtc_request.obs, mode="eval", wait_slow=wait_slow
        )
        if rtc_request.request_type == "replan":
            from rlinf.envs import EnvRegistry

            eval_env_dir = (
                self.cfg.env.eval.get("dir") or self.cfg.env.get("dir") or ".rlinf"
            )
            is_physical = EnvRegistry.get(
                self.cfg.env.eval.env_type, env_dir=eval_env_dir
            ).physical
            if not is_physical and self.eval_chunk_pause_seconds > 0:
                delay = max(self.fixed_delay_steps, rtc_request.predicted_delay_steps)
                target_s = (delay - 1) * self.eval_chunk_pause_seconds
            elif is_physical and self.inject_delay_ms > 0:
                target_s = self.inject_delay_ms / 1000.0
            else:
                target_s = 0.0
            remaining = target_s - (time.time() - start_time)
            if remaining > 0.0:
                time.sleep(remaining)

        return RTCActionResponse(
            actions=actions.detach().cpu().contiguous(),
            model_actions=result["model_actions"].detach().cpu().contiguous(),
            chunk_id=rtc_request.chunk_id,
            guidance_applied=False,
        )
