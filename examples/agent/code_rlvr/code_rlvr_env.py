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

"""Minimal Code RLVR ``AgentEnv`` example using ``@tool``, ``self.sandboxes``, and MCP."""

from __future__ import annotations

import asyncio
import secrets
import sys
from typing import Any

from rlinf.envs import (
    AgentEnv,
    BwrapSandbox,
    EnvClient,
    EvalResult,
    LocalSandbox,
    register_env,
    tool,
)
from rlinf.utils.logging import get_logger

logger = get_logger()


@register_env("code_rlvr_demo", sandbox="bwrap")
class CodeRLVRDemoEnv(AgentEnv):
    """Single-sandbox Code RLVR environment exposing ``@tool`` methods over MCP."""

    required_sandboxes = ("code",)

    def __init__(self) -> None:
        self._tests = "assert solve(2, 3) == 5\n"

    async def setup(self, sample: dict[str, Any]) -> str:
        """Store hidden tests on the trusted side and return the coding prompt."""
        self._tests = str(sample.get("tests", self._tests))
        return str(
            sample.get(
                "prompt",
                "Implement solve(a, b) in solution.py returning a + b.",
            )
        )

    @tool
    async def write_solution(self, code: str) -> str:
        """Write Python source code to ``solution.py`` inside the code sandbox."""
        await self.sandboxes["code"].put_file("solution.py", code.encode("utf-8"))
        return "wrote solution.py"

    @tool
    async def run_python(self, snippet: str, timeout_s: float = 10.0) -> dict[str, Any]:
        """Run a short Python snippet inside the code sandbox."""
        res = await self.sandboxes["code"].exec(
            [sys.executable, "-c", snippet], timeout_s=timeout_s
        )
        return res.to_dict()

    async def evaluate(self, sample: dict[str, Any] | None = None) -> EvalResult:
        """Grade ``solution.py`` against hidden tests kept outside the sandbox."""
        tests = str((sample or {}).get("tests", self._tests))
        # Per-evaluation nonce prevents solution.py from printing a fixed sentinel and exiting early.
        nonce = secrets.token_hex(16)
        script = f"from solution import *\n{tests}\nprint({nonce!r})\n"
        res = await self.sandboxes["code"].exec(
            [sys.executable, "-c", script], timeout_s=10.0
        )
        passed = res.exit_code == 0 and nonce in res.stdout.splitlines()
        return EvalResult(
            reward=1.0 if passed else 0.0,
            success=passed,
            info={"exit_code": res.exit_code, "stderr": res.stderr},
        )

    def get_state(self) -> dict[str, str]:
        return {"tests": self._tests}

    def load_state(self, state: dict[str, str]) -> None:
        self._tests = str(state["tests"])


async def _run_local_demo() -> None:
    sandbox = BwrapSandbox() if BwrapSandbox.probe().available else LocalSandbox()
    async with EnvClient.launch(CodeRLVRDemoEnv, num_envs=1, sandbox=sandbox) as env:
        prompt, _ = await env.reset(
            options={
                "prompt": "Implement solve(a, b) returning a * b.",
                "tests": "assert solve(6, 7) == 42",
            }
        )
        logger.info("Prompt: %s", prompt)
        logger.info("MCP URL: %s", env.mcp_url)
        await env.step(
            {
                "tool": "write_solution",
                "arguments": {"code": "def solve(a, b):\n    return a * b\n"},
            }
        )
        result = await env.evaluate()
        logger.info("EvalResult: %s", result)


if __name__ == "__main__":
    asyncio.run(_run_local_demo())
