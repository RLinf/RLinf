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

"""Export the online actor and target critic used for EXPO-FT evaluation."""

import argparse
import tempfile
from pathlib import Path

import torch

from rlinf.algorithms.prefix_off_policy.base import rollout_actor_target_critic


def export_expo_ft_checkpoint(actor_dir: Path) -> Path:
    """Write the rollout weights from a saved EXPO-FT actor directory."""
    online = torch.load(
        actor_dir / "model_state_dict/full_weights.pt",
        map_location="cpu",
        weights_only=True,
    )
    target = torch.load(
        actor_dir / "sac_components/target_model/checkpoint_rank_0.pt",
        map_location="cpu",
        weights_only=True,
    )
    weights = rollout_actor_target_critic(online, target)
    output = actor_dir / "expo_ft_eval.pt"
    with tempfile.TemporaryDirectory(dir=actor_dir) as temp:
        staged = Path(temp) / output.name
        torch.save(weights, staged)
        staged.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "actor_dir", type=Path, help="Path to checkpoints/global_step_N/actor"
    )
    print(export_expo_ft_checkpoint(parser.parse_args().actor_dir))
