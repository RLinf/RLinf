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

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from omegaconf import OmegaConf

# Loaded by path: importing rlinf.algorithms.rewards pulls in the math reward's
# dependencies, which the embodied unit-test environment does not install.
_spec = importlib.util.spec_from_file_location(
    "insync_reward",
    Path(__file__).parents[2] / "rlinf/algorithms/rewards/insync/__init__.py",
)
insync_reward = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(insync_reward)


@pytest.fixture
def pool():
    """Fake InSync pool: state 0 scores 1.0, state 1 fails once then scores -0.5,
    state 2 always fails."""
    calls = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state = body["state_idx"]
            calls[state] = calls.get(state, 0) + 1
            if state == 0:
                out = {"reward": 1.0, "success": True, "violations": 0}
            elif state == 1 and calls[state] > 1:
                out = {"reward": -0.5, "success": False, "violations": 1}
            else:
                out = {"error": "worker crashed"}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", calls
    server.shutdown()


def _reward(url, monkeypatch):
    monkeypatch.setattr(insync_reward.time, "sleep", lambda s: None)
    return insync_reward.InsyncReward(OmegaConf.create({"pool_url": url, "retries": 3}))


def test_insync_reward_scores_through_pool(pool, monkeypatch):
    url, calls = pool
    reward = _reward(url, monkeypatch)

    scores = reward.get_reward(["plan a", "plan b"], [0, "1"])

    assert scores == [1.0, -0.5]
    assert calls == {0: 1, 1: 2}


def test_insync_reward_raises_when_unscored(pool, monkeypatch):
    url, calls = pool
    reward = _reward(url, monkeypatch)

    with pytest.raises(RuntimeError, match="worker crashed"):
        reward.get_reward(["plan c"], [2])
    assert calls == {2: 3}

    dead = _reward("http://127.0.0.1:1", monkeypatch)
    with pytest.raises(RuntimeError, match="did not score state 0"):
        dead.get_reward(["plan a"], [0])
