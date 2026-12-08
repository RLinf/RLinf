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

"""Run the Tianji eval policy on a saved LeRobot frame on the GPU."""

import argparse
import io
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from rlinf.envs.real.tianji.tcp import prepare_tianji_action
from rlinf.models.embodiment.openpi import get_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    os.environ["EMBODIED_PATH"] = str(repo / "examples/embodiment")
    with initialize_config_dir(
        version_base="1.1", config_dir=str(repo / "evaluations/realworld")
    ):
        cfg = compose(config_name="realworld_tianji_pi0_eval")
    OmegaConf.resolve(cfg.rollout.model)
    parquet = pq.ParquetFile(args.episode)
    if not 0 <= args.frame < parquet.metadata.num_rows:
        parser.error(f"frame must be in [0, {parquet.metadata.num_rows})")
    columns = ["image", "extra_view_image", "state", "actions"]
    index = args.frame
    for batch in parquet.iter_batches(batch_size=16, columns=columns):
        if index < len(batch):
            row = batch.slice(index, 1).to_pylist()[0]
            break
        index -= len(batch)

    def rgb(column: str) -> torch.Tensor:
        with Image.open(io.BytesIO(row[column]["bytes"])) as image:
            return torch.from_numpy(np.array(image.convert("RGB")))

    obs = {
        "main_images": rgb("image")[None],
        "extra_view_images": rgb("extra_view_image")[None, None],
        "states": torch.tensor([row["state"]], dtype=torch.float32),
        "task_descriptions": [cfg.env.eval.override_cfg.task_description],
    }
    model = get_model(cfg.rollout.model).to("cuda").eval()
    with torch.inference_mode():
        actions, _ = model.predict_action_batch(obs, mode="eval")
    values = torch.as_tensor(actions).detach().cpu().numpy()
    expected = (1, cfg.rollout.model.num_action_chunks, cfg.rollout.model.action_dim)
    if values.shape != expected:
        raise RuntimeError(f"Expected action batch {expected}, got {values.shape}")
    print("Action batch", values.shape)
    print("First predicted target", values[0, 0])
    print("Recorded target       ", np.asarray(row["actions"]))
    print("Raw left/right aperture per step (m)", values[0][:, [6, 13]])
    allow_overshoot = cfg.env.eval.override_cfg.get("allow_gripper_overshoot", False)
    effective = np.stack(
        [
            prepare_tianji_action(action, allow_gripper_overshoot=allow_overshoot)
            for action in values[0]
        ]
    )
    print("Effective left/right aperture per step (m)", effective[:, [6, 13]])


if __name__ == "__main__":
    main()
