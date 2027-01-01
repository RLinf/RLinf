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

"""Built-in sandboxed Python code-execution environment for rStar2."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Annotated, Any, ClassVar

from rlinf.envs.agent_env import AgentEnv, ToolSpec, tool
from rlinf.envs.env import EvalResult
from rlinf.envs.manifest import cfg_get
from rlinf.envs.sandbox.base import CoWWorkspaceMixin, Sandbox
from rlinf.envs.sandbox.container import ContainerSandbox

# Executed inside each isolated per-call sandbox via
# ``python -u -I -c _RUNNER_SOURCE payload.json``.
# Reads and unlinks the JSON payload before running untrusted code so
# concurrent calls cannot interfere or shadow stdlib.
_RUNNER_SOURCE = r"""
import ast
import contextlib
import io
import json
import os
import signal
import sys
import threading
import traceback


class CodeExecutionError(Exception):
    def __init__(self, original_exc, code, line_offset=0):
        self.original_exc = original_exc
        self.code = code
        self.line_offset = line_offset
        super().__init__(self._format_error())

    def _format_error(self):
        exc_type = type(self.original_exc).__name__
        exc_msg = str(self.original_exc)
        if isinstance(self.original_exc, SyntaxError):
            error_line = (self.original_exc.lineno or 1) + self.line_offset
        else:
            tb = traceback.extract_tb(self.original_exc.__traceback__)
            error_line = 1 + self.line_offset
            for frame in reversed(tb):
                if frame.filename == "<string>":
                    error_line = frame.lineno + self.line_offset
                    break
        code_lines = self.code.splitlines()
        original_line_idx = error_line - 1 - self.line_offset
        error_line_content = ""
        if 0 <= original_line_idx < len(code_lines):
            error_line_content = code_lines[original_line_idx].strip()
        if error_line_content:
            return (
                f"{exc_type} at line {error_line}: {exc_msg}\n"
                f"  -> {error_line_content}"
            )
        return f"{exc_type} at line {error_line}: {exc_msg}"


class PersistentExecutor:
    def __init__(self):
        self.exec_globals = {
            "__name__": "__main__",
            "__file__": "<string>",
            "__builtins__": __builtins__,
        }

    def split_code(self, code):
        try:
            tree = ast.parse(code)
            if not tree.body:
                return "", None
            last_node = tree.body[-1]
            if isinstance(last_node, ast.Expr):
                lines = code.splitlines(keepends=True)
                last_start = last_node.lineno - 1
                main_code = "".join(lines[:last_start])
                last_expr = "".join(lines[last_start:])
                return main_code, last_expr
            return code, None
        except SyntaxError:
            return code, None

    def execute_code(self, code, finish_fn):
        stdout_context = contextlib.redirect_stdout(sys.stdout)
        stderr_context = contextlib.redirect_stderr(sys.stderr)
        try:
            main_code, last_expr = self.split_code(code)

            if main_code:
                try:
                    compiled_code = compile(main_code, "<string>", "exec")
                    with stdout_context, stderr_context:
                        exec(compiled_code, self.exec_globals)
                except Exception as exc:
                    raise CodeExecutionError(exc, main_code)

            if last_expr:
                try:
                    compiled_expr = compile(last_expr, "<string>", "eval")
                except SyntaxError:
                    compiled_expr = None
                try:
                    if compiled_expr is not None:
                        with stdout_context, stderr_context:
                            last_value = eval(compiled_expr, self.exec_globals)
                        if last_value is not None:
                            print(repr(last_value), file=sys.stdout)
                    else:
                        compiled_stmt = compile(last_expr, "<string>", "exec")
                        with stdout_context, stderr_context:
                            exec(compiled_stmt, self.exec_globals)
                except Exception as exc:
                    line_offset = len(main_code.splitlines()) if main_code else 0
                    raise CodeExecutionError(exc, last_expr, line_offset)
        except Exception as exc:
            if isinstance(exc, CodeExecutionError):
                print(str(exc), file=sys.stderr)
            else:
                traceback.print_exc(file=sys.stderr)
            finish_fn(1)


def _main() -> None:
    payload_file = sys.argv[1]
    try:
        with open(payload_file, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
    finally:
        try:
            os.unlink(payload_file)
        except OSError:
            pass
    code = str(payload.get("code", ""))
    stdin_text = str(payload.get("input", ""))

    def _flush() -> None:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        try:
            sys.stderr.flush()
        except Exception:
            pass

    def _finish(exit_code: int) -> None:
        _flush()
        os._exit(exit_code)

    raw_timeout = os.environ.get("RLINF_TIMEOUT_S")
    timer = None
    has_sigalrm = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
    if raw_timeout:
        try:
            timeout_s = float(raw_timeout)
        except ValueError:
            timeout_s = 0.0
        if timeout_s > 0:
            timer = threading.Timer(timeout_s, lambda: _finish(124))
            timer.daemon = True
            timer.start()
            # OS-level fallback kills GIL-bound C code before outer sandbox exec timeout.
            if has_sigalrm:
                signal.signal(signal.SIGALRM, signal.SIG_DFL)
                signal.setitimer(signal.ITIMER_REAL, timeout_s + 0.25)

    try:
        sys.stdin = io.StringIO(stdin_text)
        PersistentExecutor().execute_code(code, _finish)
    finally:
        if timer is not None:
            timer.cancel()
        if has_sigalrm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        _flush()


if __name__ == "__main__":
    _main()
"""


class Rstar2CodeEnv(AgentEnv):
    """Shared sandboxed Python execution environment for rStar2 math reasoning.

    Executes untrusted model-generated Python snippets inside the injected
    ``"code"`` :class:`Sandbox` (``bwrap``, ``nono``, ``container``, or
    ``local``), preserving rStar2's AST last-expression printing, line-numbered
    error formatting, and ``Tool call success`` / ``Tool call failure`` output.
    """

    required_sandboxes: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, cfg: Any = None) -> None:
        self._cfg = cfg
        self._timeout_s: float = float(cfg_get(cfg, "timeout_s", 10.0))
        max_conc = int(cfg_get(cfg, "max_concurrency", 128))
        if max_conc <= 0:
            raise ValueError(f"Expected max_concurrency > 0, got {max_conc}.")
        self._max_concurrency: int = max_conc
        raw_py = cfg_get(cfg, "python_bin", None)
        if raw_py is not None and str(raw_py).strip():
            self._python_bin: str = str(raw_py).strip()
        elif isinstance(self.sandboxes["code"], ContainerSandbox):
            self._python_bin = "python3"
        else:
            self._python_bin = sys.executable
        self._semaphore: asyncio.Semaphore | None = None

    @classmethod
    def tool_schemas(cls) -> list[dict[str, Any]]:
        """Return OpenAI tool schemas matching rStar2's chat-template format."""
        schemas: list[dict[str, Any]] = []
        for spec in ToolSpec.collect(cls):
            entry = spec.to_openai_dict()
            params = dict(entry["function"]["parameters"])
            params.pop("additionalProperties", None)
            props = {k: dict(v) for k, v in params.get("properties", {}).items()}
            for prop in props.values():
                prop.pop("default", None)
            params["properties"] = props
            params["required"] = list(props.keys())
            entry["function"]["parameters"] = params
            schemas.append(entry)
        return schemas

    def _get_semaphore(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self._max_concurrency)
        return self._semaphore

    def setup(self, sample: dict[str, Any]) -> str:
        """No-op setup for shared code execution."""
        del sample
        return ""

    def evaluate(self, sample: dict[str, Any] | None = None) -> EvalResult:
        """Return a neutral :class:`EvalResult` (math grading runs in ``RewardWorker``)."""
        del sample
        return EvalResult(reward=0.0, success=False)

    @tool(
        name="python_code_with_standard_io",
        description=(
            "Execute Python code with standard input and capture standard output. "
            "This function takes a Python code string and an input string, provides "
            "the input string through standard input (stdin) to the code, and "
            "captures and returns any output produced through standard output "
            "(stdout). If the executed code raises an exception, the error message "
            "will be captured and returned instead."
        ),
    )
    async def python_code_with_standard_io(
        self,
        code: Annotated[
            str,
            "A string containing Python code to be executed. The code can read from standard input using the input() function.",
        ] = "",
        input: Annotated[
            str,
            "A string that will be provided as standard input to the code when it calls input().",
        ] = "",
    ) -> str:
        """Execute ``code`` with ``input`` wired to ``sys.stdin`` inside the sandbox."""
        if not isinstance(code, str) or not isinstance(input, str):
            return (
                "Tool call failure\n"
                "reason: Type error: 'code' and 'input' must be strings."
            )

        sb = self.sandboxes["code"]
        call_id = f"rstar2-{uuid.uuid4().hex[:12]}"
        payload_bytes = json.dumps({"code": code, "input": input}).encode("utf-8")

        # Clone an ephemeral per-call sandbox rooted in its own temp parent directory so
        # concurrent calls never share writable workspace state (including '..' traversal)
        # and cancelled or timed-out container runs are discarded instead of tainting a
        # shared container.
        async with self._get_semaphore():
            call_root = Path(tempfile.mkdtemp(prefix=f"rlinf-{call_id}-"))
            call_workdir = call_root / "work"
            call_workdir.mkdir()
            call_sb: Sandbox | None = None
            try:
                call_sb = await sb.start_clone(
                    instance_id=call_id,
                    workdir=call_workdir,
                )
                await call_sb.put_file("payload.json", payload_bytes)
                res = await call_sb.exec(
                    [
                        self._python_bin,
                        "-u",
                        "-I",
                        "-c",
                        _RUNNER_SOURCE,
                        "payload.json",
                    ],
                    timeout_s=self._timeout_s + 1.0,
                    env={"RLINF_TIMEOUT_S": str(self._timeout_s)},
                )
            finally:

                async def _cleanup() -> None:
                    try:
                        # Clean up files created inside a container (potentially
                        # root-owned on a non-root host) before removing it.
                        if call_sb is not None and isinstance(
                            call_sb, ContainerSandbox
                        ):
                            with contextlib.suppress(Exception):
                                await call_sb.terminate_active_execs()
                            needs_container_rm = False
                            try:
                                CoWWorkspaceMixin.clear_directory(call_workdir)
                                needs_container_rm = call_workdir.is_dir() and any(
                                    call_workdir.iterdir()
                                )
                            except OSError:
                                needs_container_rm = True
                            if needs_container_rm:
                                with contextlib.suppress(Exception):
                                    await call_sb.exec(
                                        [
                                            "/bin/sh",
                                            "-c",
                                            "chmod u+rwx /workspace 2>/dev/null || true; "
                                            "rm -rf /workspace/* /workspace/.[!.]* /workspace/..?*",
                                        ],
                                        timeout_s=5.0,
                                    )
                    finally:
                        if call_sb is not None:
                            with contextlib.suppress(Exception):
                                await call_sb.close()
                        CoWWorkspaceMixin.remove_workspace(call_root)

                cleanup_task = asyncio.create_task(_cleanup())
                cancelled_in_cleanup = False
                while not cleanup_task.done():
                    try:
                        await asyncio.shield(cleanup_task)
                    except asyncio.CancelledError:
                        cancelled_in_cleanup = True
                if cancelled_in_cleanup:
                    with contextlib.suppress(Exception):
                        cleanup_task.result()
                    raise asyncio.CancelledError

        if not res.timed_out and res.exit_code == 0:
            parts = ["Tool call success"]
            if res.stdout:
                parts.append(f"stdout: {res.stdout}")
            if res.stderr:
                parts.append(f"stderr: {res.stderr}")
            parts.append(f"execution time: {res.duration_s:.2f}s")
            return "\n".join(parts)

        # Include "error" in failure reasons so rStar2's roc_error_ratio filter
        # detects failed tool responses consistently across timeouts and crashes.
        if res.timed_out or res.exit_code in (124, 142, -14):
            reason = "Timeout error"
        else:
            reason = "Runtime error"
        parts = ["Tool call failure", f"reason: {reason}"]
        if res.stdout:
            parts.append(f"stdout: {res.stdout}")
        if res.stderr:
            parts.append(f"stderr: {res.stderr}")
        parts.append(f"execution time: {res.duration_s:.2f}s")
        return "\n".join(parts)
