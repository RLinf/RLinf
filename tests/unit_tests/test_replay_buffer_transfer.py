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

import json
import tempfile
import unittest
from pathlib import Path

from toolkits.replay_buffer.merge_or_split_replay_buffer import (
    merge_replay_buffers,
    split_replay_buffer,
)


class ReplayBufferTransferTests(unittest.TestCase):
    def test_missing_input_preserves_earlier_trajectories(self):
        for merge in (False, True):
            for move in (False, True):
                with self.subTest(merge=merge, move=move), tempfile.TemporaryDirectory() as tmp:
                    source = Path(tmp) / "source"
                    rank = source / "rank_0" if merge else source
                    rank.mkdir(parents=True)
                    output = Path(tmp) / "output"
                    (rank / "metadata.json").write_text('{"trajectory_format":"pt"}')
                    index = {
                        "trajectory_index": {str(i): {"model_weights_id": "v1"} for i in (0, 1)},
                        "trajectory_id_list": [0, 1],
                    }
                    (rank / "trajectory_index.json").write_text(json.dumps(index))
                    first = rank / "trajectory_0_v1.pt"
                    first.write_bytes(b"first")

                    def transfer():
                        if merge:
                            merge_replay_buffers(str(source), str(output), move)
                        else:
                            split_replay_buffer(str(source), str(output), 2, move)

                    with self.assertRaises(FileNotFoundError):
                        transfer()
                    self.assertEqual(first.read_bytes(), b"first")
                    self.assertFalse(list(output.glob("trajectory_*.pt")))

                    (rank / "trajectory_1_v1.pt").write_bytes(b"second")
                    transfer()
                    self.assertEqual((output / first.name).read_bytes(), b"first")
                    self.assertEqual((output / "trajectory_1_v1.pt").read_bytes(), b"second")
                    self.assertEqual(first.exists(), not move)
                    result = json.loads((output / "trajectory_index.json").read_text())
                    self.assertEqual(result["trajectory_id_list"], [0, 1])
