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

from typing import Any

from omegaconf import DictConfig

from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.workers.agent.agent_loop import AgentLoopOutput, AgentLoopWorker


class Rstar2AgentLoopWorker(AgentLoopWorker):
    """Multi-turn tool agent loop for rStar2 backed by :class:`Rstar2CodeEnv`."""

    def __init__(
        self,
        cfg: DictConfig,
        placement: ModelParallelComponentPlacement,
    ):
        super().__init__(cfg, placement)
        if self.cfg.rollout.get("custom_chat_template", None) is not None:
            self.tokenizer.chat_template = cfg.rollout.custom_chat_template

        self.max_prompt_len = int(self.cfg.data.max_prompt_length)
        max_total_len = int(self.cfg.actor.model.encoder_seq_length)
        self.max_resp_len = max(1, max_total_len - self.max_prompt_len)

        self.max_user_turns = cfg.agentloop.get("max_user_turns", 5)
        self.max_assistant_turns = cfg.agentloop.get("max_assistant_turns", 5)
        self.max_parallel_calls = cfg.agentloop.get("max_parallel_calls", 3)
        self.max_tool_response_length = cfg.agentloop.get(
            "max_tool_response_length", 500
        )
        self.tool_response_truncate_side = cfg.agentloop.get(
            "tool_response_truncate_side", "right"
        )
        self.apply_chat_template_kwargs = cfg.data.get("apply_chat_template_kwargs", {})
        # return_dict=False keeps these as list[int] on transformers 5, which
        # otherwise returns a BatchEncoding from apply_chat_template.
        self.system_prompt = self.tokenizer.apply_chat_template(
            [{}],
            add_generation_prompt=False,
            tokenize=True,
            return_dict=False,
            **self.apply_chat_template_kwargs,
        )
        assert self.toolcall_parser is not None, "toolcall_parser must be set in rstar2"

    def pre_process(self, prompt_ids: list[int]) -> dict[str, Any]:
        del prompt_ids
        return {
            "user_turns": 0,
            "assistant_turns": 0,
        }

    async def post_process(
        self, generate_context: dict[str, Any], output: AgentLoopOutput
    ) -> AgentLoopOutput:
        output.extra_fields = {
            "num_turns": generate_context["user_turns"]
            + generate_context["assistant_turns"]
            + 1
        }
        if self.print_outputs:
            output.trace_prints.append(
                {
                    "prompt": output.prompt_text,
                    "generate": output.response_text,
                    "num_turns": output.extra_fields["num_turns"],
                }
            )
        return output

    async def generate_llm_response(
        self,
        generate_context: dict[str, Any],
        trace_prints,
        problem_prompt_ids: list[int],
        turn_prompt_ids: list[int],
    ):
        del trace_prints
        max_resp_len = self.max_resp_len - (
            len(turn_prompt_ids) - len(problem_prompt_ids)
        )

        generate_result = await self.generate(
            turn_prompt_ids, sampling_params={"max_new_tokens": max_resp_len}
        )
        response_ids = generate_result["output_ids"]
        generate_logprobs = (
            generate_result["logprobs"] if self.return_logprobs else None
        )
        if len(response_ids) > max_resp_len:
            response_ids = response_ids[:max_resp_len]
            if generate_logprobs is not None:
                generate_logprobs = generate_logprobs[:max_resp_len]

        llm_response_mask = [1] * len(response_ids)
        llm_response_text = self.tokenizer.decode(response_ids)
        generate_context["assistant_turns"] += 1
        if len(response_ids) == max_resp_len:
            return (
                False,
                response_ids,
                llm_response_mask,
                generate_logprobs,
                llm_response_text,
            )
        if (
            self.max_assistant_turns
            and generate_context["assistant_turns"] >= self.max_assistant_turns
        ):
            return (
                False,
                response_ids,
                llm_response_mask,
                generate_logprobs,
                llm_response_text,
            )
        if (
            self.max_user_turns
            and generate_context["user_turns"] >= self.max_user_turns
        ):
            return (
                False,
                response_ids,
                llm_response_mask,
                generate_logprobs,
                llm_response_text,
            )
        return (
            True,
            response_ids,
            llm_response_mask,
            generate_logprobs,
            llm_response_text,
        )

    async def generate_tool_response(
        self,
        generate_context: dict[str, Any],
        trace_prints,
        problem_prompt_ids: list[int],
        turn_prompt_ids: list[int],
        llm_response_ids: list[int],
        llm_response_text: str,
    ):
        del trace_prints
        empty_logprobs = [] if self.return_logprobs else None
        _, tool_requests = await self.toolcall_parser(llm_response_text)
        if not tool_requests:
            return False, [], [], empty_logprobs

        async with self.open_env() as env:
            tool_messages = await self.call_env_tools(
                env,
                tool_requests[: self.max_parallel_calls],
                max_response_chars=self.max_tool_response_length,
                truncate_side=self.tool_response_truncate_side,
            )

        tool_response_ids = self.tokenizer.apply_chat_template(
            tool_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            **self.apply_chat_template_kwargs,
        )
        tool_response_ids = tool_response_ids[len(self.system_prompt) :]
        max_tool_resp_len = self.max_resp_len - (
            len(turn_prompt_ids) + len(llm_response_ids) - len(problem_prompt_ids)
        )
        if len(tool_response_ids) > max_tool_resp_len:
            return False, [], [], empty_logprobs

        tool_response_mask = [0] * len(tool_response_ids)
        tool_response_logprobs = [0.0] * len(tool_response_ids)

        generate_context["user_turns"] += 1
        return (
            True,
            tool_response_ids,
            tool_response_mask,
            tool_response_logprobs,
        )
