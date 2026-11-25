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

"""GR00T N1.5 evaluation over SGLang's ``/v1/actions/generations`` endpoint.

The server owns preprocessing and action decoding. A request carries raw env
observations (uint8 main and wrist images, raw state, task strings), and the
response holds LIBERO env actions (``action_space="env"``): the server
un-normalizes with the checkpoint's statistics and maps the gripper with
``sign(1 - 2g)``, the same conversion as
:func:`rlinf.models.embodiment.gr00t.simulation_io.convert_to_libero_action_n1d5`.
The env side applies no further gripper change for ``model_type=gr00t``.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch

from rlinf.models.embodiment.sglang_adapter import SGLangEmbodiedAdapter


class GR00TSGLangAdapter(SGLangEmbodiedAdapter):
    """Send one env step of GR00T N1.5 observations and parse env action chunks.

    All envs of a step go in one request: the server runs a request as one
    batch, and splitting the envs changes the padded batch and the actions.
    """

    supports_training = False

    def __init__(self, cfg: Any, rank: int):
        model_cfg = cfg.rollout.model
        self.rank = rank
        self.num_action_chunks = int(model_cfg.num_action_chunks)
        self.action_dim = int(model_cfg.action_dim)
        self.num_inference_steps = int(model_cfg.denoising_steps)

    def build_request(
        self, env_obs: dict[str, Any], mode: Literal["train", "eval"] = "eval"
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build the action request for every env in ``env_obs``.

        Args:
            env_obs: LIBERO observations with ``main_images`` and
                ``wrist_images`` (uint8 ``[N, H, W, 3]``), ``states``
                (``[N, 8]``) and ``task_descriptions`` (``N`` strings).
            mode: Only ``"eval"`` is supported.

        Returns:
            The request payload and the state :meth:`parse_response` checks.
        """
        if mode != "eval":
            raise ValueError(f"GR00T SGLang supports eval only, got mode={mode!r}")
        tasks = [str(task) for task in env_obs["task_descriptions"]]
        payload = {
            "input": {
                "task": tasks,
                "observation": {
                    "images": {
                        "image": _uint8_images(env_obs["main_images"]),
                        "wrist_image": _uint8_images(env_obs["wrist_images"]),
                    },
                    "state": torch.as_tensor(env_obs["states"]).float().cpu().numpy(),
                },
            },
            "parameters": {
                "action_space": "env",
                "action_chunk": self.num_action_chunks,
                "num_inference_steps": self.num_inference_steps,
            },
            "runtime": {"response_format": "envelope", "output_format": "numpy"},
        }
        return payload, {"batch_size": len(tasks)}

    def parse_response(
        self, resp: dict[str, Any], state: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Return env actions ``[N, num_action_chunks, action_dim]`` in env order."""
        data = sorted(resp.get("data") or [], key=lambda item: item["input_index"])
        expected = (self.num_action_chunks, self.action_dim)
        if len(data) != state["batch_size"]:
            raise RuntimeError(
                f"Expected {state['batch_size']} GR00T actions, got {len(data)}"
            )
        actions = np.stack(
            [np.asarray(item["action"]["values"], dtype=np.float32) for item in data]
        )
        if actions.shape[1:] != expected:
            raise RuntimeError(
                f"Expected GR00T action chunks of shape {expected}, "
                f"got {actions.shape[1:]}"
            )
        return torch.from_numpy(actions), {}


def _uint8_images(images: Any) -> np.ndarray:
    array = torch.as_tensor(images).cpu().numpy()
    if array.dtype != np.uint8:
        raise ValueError(f"Expected uint8 env images, got {array.dtype}")
    return array
