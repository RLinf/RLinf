# Copyright 2025 The RLinf Authors.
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

"""Reasoning rollout result structures and post-processing helpers."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Optional, Union

import torch
from omegaconf import DictConfig

from rlinf.data.schema.actor_batch import DynamicActorBatch, TokenRows
from rlinf.scheduler import Worker
from rlinf.utils.data_iter_utils import (
    get_iterator_k_split,
    merge_list,
    merge_tensor,
    split_list,
)
from rlinf.utils.torch_functionals import batch_pad_to_fixed_len

if TYPE_CHECKING:
    from vllm.outputs import CompletionOutput
    from vllm.outputs import RequestOutput as VllmRequestOutput

from rlinf.data.schema.reasoning_requests import SeqGroupInfo, get_batch_size


def _has_image_payload(payloads: Optional[list[Optional[dict]]]) -> bool:
    """Return True when at least one row carries a non-empty multimodal payload."""
    return payloads is not None and any(payloads)


def _validate_image_rows(
    payloads: Optional[list[Optional[dict]]], num_sequence: int
) -> None:
    if payloads is not None and len(payloads) != num_sequence:
        raise ValueError(
            "multi_modal_inputs must contain one entry per sequence (use None for text rows): "
            f"expected {num_sequence}, got {len(payloads)}."
        )


def _align_image_batches(batches: list[dict]) -> list[dict]:
    """Supply empty slots only for batches that have no image column at all."""
    if not any("multi_modal_inputs" in batch for batch in batches):
        return batches
    has_images = False
    for batch in batches:
        if "multi_modal_inputs" in batch:
            nrows = len(batch["input_ids"])
            payloads = batch["multi_modal_inputs"]
            if len(payloads) != nrows:
                raise ValueError(
                    "multi_modal_inputs must contain one entry per sequence: "
                    f"expected {nrows}, got {len(payloads)}."
                )
            if _has_image_payload(payloads):
                has_images = True
    if not has_images:
        return [
            {key: value for key, value in batch.items() if key != "multi_modal_inputs"}
            for batch in batches
        ]
    aligned = []
    for batch in batches:
        nrows = len(batch["input_ids"])
        if "multi_modal_inputs" not in batch:
            batch = {**batch, "multi_modal_inputs": [None] * nrows}
        aligned.append(batch)
    return aligned


def _normalize_mm_tensor(value: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
    if torch.is_tensor(value):
        return value
    return torch.cat(list(value), dim=0)


def _mm_inputs_prefix_matches(
    left_mm: Optional[dict], right_mm: Optional[dict], left_len: int
) -> bool:
    """Verify that ``left_mm`` is an exact multimodal prefix of ``right_mm``."""
    if left_mm is None:
        if right_mm is None:
            return True
        right_types = right_mm.get("mm_token_type_ids")
        if right_types is None:
            return False
        return not bool(torch.as_tensor(right_types)[:left_len].any().item())
    if right_mm is None:
        return False
    left_types = left_mm.get("mm_token_type_ids")
    right_types = right_mm.get("mm_token_type_ids")
    if left_types is None or right_types is None:
        return False
    left_types_t = torch.as_tensor(left_types, dtype=torch.uint8)
    right_types_t = torch.as_tensor(right_types, dtype=torch.uint8)
    if len(left_types_t) < left_len or len(right_types_t) < left_len:
        return False
    if not torch.equal(left_types_t[:left_len], right_types_t[:left_len]):
        return False
    left_grids = _normalize_mm_tensor(left_mm["image_grid_thw"])
    right_grids = _normalize_mm_tensor(right_mm["image_grid_thw"])
    num_left_images = left_grids.shape[0]
    if right_grids.shape[0] < num_left_images:
        return False
    if not torch.equal(left_grids, right_grids[:num_left_images]):
        return False
    left_pixels = _normalize_mm_tensor(left_mm["pixel_values"])
    right_pixels = _normalize_mm_tensor(right_mm["pixel_values"])
    num_left_patches = left_pixels.shape[0]
    if right_pixels.shape[0] < num_left_patches:
        return False
    return torch.equal(left_pixels, right_pixels[:num_left_patches])


@dataclass(kw_only=True)
class RolloutResult:
    """Container for reasoning rollout sequences and training metadata."""

    num_sequence: int
    group_size: int
    prompt_lengths: list[int]
    prompt_ids: list[list[int]]
    response_lengths: list[int]
    response_ids: list[list[int]]
    is_end: list[bool]
    rewards: Optional[list[float] | torch.Tensor] = None
    advantages: Optional[list[float] | torch.Tensor] = None
    prompt_texts: Optional[list[str]] = None
    response_texts: Optional[list[str]] = None
    answers: Optional[list[str | dict]] = None
    image_data: Optional[Union[list[list[bytes]], list[list[str]]]] = None
    multi_modal_inputs: Optional[list[Optional[dict]]] = None
    response_mask: Optional[list[list[int]]] = None
    # Inference
    # Logprobs returned by rollout engines
    rollout_logprobs: Optional[list[list[float]]] = None
    # Logprobs recomputed by the actor model's inference forward,
    # used as old_logprobs in policy loss when available.
    recomputed_logprobs: Optional[torch.Tensor] = None
    # Reference logprobs for comparison
    ref_logprobs: Optional[torch.Tensor] = None
    # values generated by critic model in actor-critic algorithm
    values: Optional[torch.Tensor] = None
    returns: Optional[torch.Tensor] = None
    # Id of the query group this result belongs to when rollout runs
    # asynchronously; None in synchronous training.
    group_id: Optional[int] = None
    # Agent task name of the group this result belongs to, set by the agent
    # loop from the issuing request's task_names.
    task_name: Optional[str] = None

    def _validate_image_rows(self) -> None:
        _validate_image_rows(self.multi_modal_inputs, self.num_sequence)

    @property
    def batch_size(self):
        return self.num_sequence // self.group_size

    @staticmethod
    def _get_attention_masks_and_position_ids(
        prompt_lengths: torch.Tensor,
        response_lengths: torch.Tensor,
        max_prompt_len: int,
        total_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = prompt_lengths.size(0)
        arange_ids = torch.arange(total_len).unsqueeze(0).expand(B, -1)

        # Compute the start and end positions of the prompt and response tokens
        prompt_start = max_prompt_len - prompt_lengths
        prompt_end = torch.full_like(prompt_start, max_prompt_len)
        response_end = max_prompt_len + response_lengths

        # Broadcast [B, total_len]
        prompt_start = prompt_start.unsqueeze(1)
        prompt_end = prompt_end.unsqueeze(1)
        response_end = response_end.unsqueeze(1)
        attention_mask = (arange_ids >= prompt_start) & (arange_ids < response_end)
        response_mask = (arange_ids >= prompt_end) & (arange_ids < response_end)

        position_ids = torch.zeros_like(arange_ids)
        for i in range(B):
            ps = prompt_start[i].item()
            position_ids[i, ps:] = torch.arange(total_len - ps)

        return attention_mask, response_mask, position_ids

    @staticmethod
    def _get_response_masks(
        response_mask: list[list[int]],
        max_prompt_len: int,
        total_len: int,
    ) -> torch.Tensor:
        response_mask = batch_pad_to_fixed_len(
            [
                torch.as_tensor([0] * max_prompt_len + ids, dtype=torch.long)
                for ids in response_mask
            ],
            max_batch_len=total_len,
            pad_token=0,
        ).bool()
        return response_mask

    @staticmethod
    def from_vllm_results(
        group_size: int,
        results: list["VllmRequestOutput"],
        answers: Optional[Union[list[str], dict]] = None,
        multi_modal_inputs: Optional[list[dict]] = None,
        return_logprobs: bool = False,
    ) -> "RolloutResult":
        """
        Create a RolloutResult from the given vLLM results. every result is generated with n=1,
        so its outputs len is 1

        Args:
            group_size (int): The group size used during rollout.
            results (list[VllmRequestOutput]): The rollout results from vLLM.
            answers (Optional[Union[list[str], dict]]): The answers corresponding to the inputs, notably, if task type is vqa, answers is a dict.
            multi_modal_inputs (Optional[list[dict]]): The multi-modal inputs corresponding to the inputs.
            return_logprobs (bool): Whether to return log probabilities.

        Returns:
            RolloutResult: The constructed RolloutResult object.
        """

        def get_logprobs(
            response_ids: list[int], output: "CompletionOutput"
        ) -> list[float]:
            logprobs = []
            returned_logprobs = output.logprobs
            assert logprobs is not None, (
                "vllm returned None logprobs, while return_logprobs is set."
            )
            for i, logprob in enumerate(returned_logprobs):
                logprobs.append(logprob[response_ids[i]].logprob)
            return logprobs

        # for VQA task, answers is a dict
        if isinstance(answers, dict):
            answers = [answers]

        # here vllm must return prompt ids because we pass input_ids as input
        prompt_ids = [vllm_result.prompt_token_ids for vllm_result in results]
        prompt_lengths = [len(vllm_result.prompt_token_ids) for vllm_result in results]
        response_ids = [vllm_result.outputs[0].token_ids for vllm_result in results]
        response_texts = [vllm_result.outputs[0].text for vllm_result in results]
        response_lengths = [
            len(vllm_result.outputs[0].token_ids) for vllm_result in results
        ]
        is_end = [vllm_result.finished for vllm_result in results]
        if return_logprobs:
            logprobs = [
                get_logprobs(
                    list(vllm_result.outputs[0].token_ids), vllm_result.outputs[0]
                )
                for vllm_result in results
            ]
        result: RolloutResult = RolloutResult(
            group_size=group_size,
            num_sequence=len(results),
            answers=answers,
            prompt_ids=prompt_ids,
            prompt_lengths=prompt_lengths,
            response_ids=response_ids,
            response_lengths=response_lengths,
            response_texts=response_texts,
            multi_modal_inputs=multi_modal_inputs,
            is_end=is_end,
        )
        if return_logprobs:
            result.rollout_logprobs = logprobs
        return result

    @staticmethod
    def from_sglang_results(
        results: list[dict],
        group_size: int,
        input_ids: list[list[int]],
        answers: Optional[list[list[int]]] = None,
        image_data: Optional[Union[list[list[bytes]], list[list[str]]]] = None,
        multi_modal_inputs: Optional[list[dict]] = None,
        return_logprobs: bool = False,
    ) -> "RolloutResult":
        """Create a RolloutResult from the given results and input IDs.

        Args:
            results (list[dict]): The rollout results from the model.
            input_ids (list[list[int]]): The input IDs for the prompts.
            return_logprobs (bool): Whether to return log probabilities.
        """

        assert len(results) == len(input_ids), (
            f"Results length {len(results)} does not match input_ids length {len(input_ids)}"
        )
        assert isinstance(results, list) and all(
            isinstance(res, dict) for res in results
        ), "Results should be a list of dictionaries."
        assert isinstance(input_ids, list) and all(
            isinstance(id_list, list) for id_list in input_ids
        ), "Input IDs should be a list of lists."
        result = RolloutResult(
            num_sequence=len(results),
            group_size=group_size,
            prompt_lengths=[len(input_id) for input_id in input_ids],
            prompt_ids=input_ids,
            response_lengths=[len(res["output_ids"]) for res in results],
            response_ids=[res["output_ids"] for res in results],
            answers=answers,
            image_data=image_data,
            multi_modal_inputs=multi_modal_inputs,
            is_end=[
                res["meta_info"]["finish_reason"]["type"] == "stop" for res in results
            ],
        )
        if return_logprobs:
            logprobs = [
                [item[0] for item in res["meta_info"]["output_token_logprobs"]]
                for res in results
            ]
            result.rollout_logprobs = logprobs
        return result

    @classmethod
    def from_sglang_seq_group(cls, seq_group: SeqGroupInfo, return_logprobs: bool):
        return cls.from_sglang_results(
            seq_group.results,
            seq_group.group_size,
            [seq_group.input_ids] * seq_group.group_size,
            [seq_group.answer] * seq_group.group_size,
            image_data=[seq_group.image_data] * seq_group.group_size,
            multi_modal_inputs=[seq_group.multi_modal_inputs] * seq_group.group_size,
            return_logprobs=return_logprobs,
        )

    @classmethod
    def from_vllm_seq_group(cls, seq_group: SeqGroupInfo, return_logprobs: bool):
        return cls.from_vllm_results(
            seq_group.group_size,
            seq_group.results,
            answers=[seq_group.answer] * seq_group.group_size,
            multi_modal_inputs=[seq_group.multi_modal_inputs] * seq_group.group_size,
            return_logprobs=return_logprobs,
        )

    @staticmethod
    def merge_result_list(
        rollout_results: list["RolloutResult"],
    ) -> "RolloutResult":
        assert len(rollout_results) > 0, "No rollout results to merge."
        for result in rollout_results:
            result._validate_image_rows()
        if len(rollout_results) == 1:
            return rollout_results[0]
        merged_result = RolloutResult(
            num_sequence=sum(res.num_sequence for res in rollout_results),
            group_size=rollout_results[0].group_size,
            prompt_lengths=[],
            prompt_ids=[],
            response_lengths=[],
            response_ids=[],
            is_end=[],
        )

        # Pad text-only rows with None whenever any merged result carries images.
        carry_payloads = any(
            _has_image_payload(res.multi_modal_inputs) for res in rollout_results
        )
        for res in rollout_results:
            merged_result.prompt_lengths.extend(res.prompt_lengths)
            merged_result.prompt_ids.extend(res.prompt_ids)
            merged_result.response_lengths.extend(res.response_lengths)
            merged_result.response_ids.extend(res.response_ids)
            merged_result.is_end.extend(res.is_end)
            if res.response_mask is not None:
                merged_result.response_mask = merge_list(
                    merged_result.response_mask, res.response_mask
                )
            if res.answers is not None:
                merged_result.answers = merge_list(merged_result.answers, res.answers)
            if res.advantages is not None:
                if isinstance(res.advantages, list):
                    merged_result.advantages = merge_list(
                        merged_result.advantages, res.advantages
                    )
                elif isinstance(res.advantages, torch.Tensor):
                    merged_result.advantages = merge_tensor(
                        merged_result.advantages, res.advantages
                    )
                else:
                    raise ValueError(
                        f"Wrong type of advantages {type(merged_result.advantages)}"
                    )
            if res.rewards is not None:
                if isinstance(res.rewards, list):
                    merged_result.rewards = merge_list(
                        merged_result.rewards, res.rewards
                    )
                elif isinstance(res.rewards, torch.Tensor):
                    merged_result.rewards = merge_tensor(
                        merged_result.rewards, res.rewards
                    )
                else:
                    raise ValueError(
                        f"Wrong type of rewards {type(merged_result.rewards)}"
                    )
            if res.rollout_logprobs is not None:
                merged_result.rollout_logprobs = merge_list(
                    merged_result.rollout_logprobs, res.rollout_logprobs
                )
            if res.recomputed_logprobs is not None:
                merged_result.recomputed_logprobs = merge_tensor(
                    merged_result.recomputed_logprobs, res.recomputed_logprobs
                )
            if res.ref_logprobs is not None:
                merged_result.ref_logprobs = merge_tensor(
                    merged_result.ref_logprobs, res.ref_logprobs
                )
            if carry_payloads:
                payloads = res.multi_modal_inputs
                if payloads is None:
                    payloads = [None] * res.num_sequence
                if merged_result.multi_modal_inputs is None:
                    merged_result.multi_modal_inputs = []
                merged_result.multi_modal_inputs.extend(payloads)
            if res.values is not None:
                merged_result.values = merge_tensor(merged_result.values, res.values)
            if res.returns is not None:
                merged_result.returns = merge_tensor(merged_result.returns, res.returns)

        return merged_result

    @staticmethod
    def split_result_list_by_group(
        rollout_results: list["RolloutResult"],
    ) -> list["RolloutResult"]:
        """
        Split RolloutResult objects by group_size.

        If input has only one RolloutResult, split it into multiple RolloutResult objects by group_size.
        If input has multiple RolloutResult objects, split each one and merge the results.

        Args:
            rollout_results: list of input RolloutResult objects

        Returns:
            list of RolloutResult objects grouped by group_size
        """

        assert len(rollout_results) > 0, "No rollout results to split."

        all_split_results = []
        for rollout_result in rollout_results:
            split_results = RolloutResult._split_single_result_by_group(rollout_result)
            all_split_results.extend(split_results)
        return all_split_results

    @staticmethod
    def _split_single_result_by_group(
        rollout_result: "RolloutResult",
    ) -> list["RolloutResult"]:
        """
        Split a single RolloutResult into multiple RolloutResult objects by group_size.

        Args:
            rollout_result: The RolloutResult to be split

        Returns:
            list of split RolloutResult objects
        """

        rollout_result._validate_image_rows()
        group_size = rollout_result.group_size
        num_sequence = rollout_result.num_sequence

        assert num_sequence % group_size == 0, (
            f"num_sequence ({num_sequence}) must be divisible by group_size ({group_size})"
        )

        num_groups = num_sequence // group_size
        split_results = []

        # Split list fields
        prompt_lengths_split = split_list(rollout_result.prompt_lengths, num_groups)
        prompt_ids_split = split_list(rollout_result.prompt_ids, num_groups)
        response_lengths_split = split_list(rollout_result.response_lengths, num_groups)
        response_ids_split = split_list(rollout_result.response_ids, num_groups)
        is_end_split = split_list(rollout_result.is_end, num_groups)

        # Handle optional fields
        answers_split = None
        if rollout_result.answers is not None:
            answers_split = split_list(rollout_result.answers, num_groups)

        image_data_split = None
        if rollout_result.image_data is not None:
            image_data_split = split_list(rollout_result.image_data, num_groups)

        multi_modal_inputs_split = None
        if rollout_result.multi_modal_inputs is not None:
            multi_modal_inputs_split = split_list(
                rollout_result.multi_modal_inputs, num_groups
            )

        prompt_texts_split = None
        if rollout_result.prompt_texts is not None:
            prompt_texts_split = split_list(rollout_result.prompt_texts, num_groups)

        response_texts_split = None
        if rollout_result.response_texts is not None:
            response_texts_split = split_list(rollout_result.response_texts, num_groups)

        rollout_logprobs_split = None
        if rollout_result.rollout_logprobs is not None:
            rollout_logprobs_split = split_list(
                rollout_result.rollout_logprobs, num_groups
            )

        # Handle tensor fields
        rewards_split = None
        if rollout_result.rewards is not None:
            if isinstance(rollout_result.rewards, torch.Tensor):
                rewards_split = torch.chunk(rollout_result.rewards, num_groups, dim=0)
            else:
                rewards_split = split_list(rollout_result.rewards, num_groups)

        advantages_split = None
        if rollout_result.advantages is not None:
            if isinstance(rollout_result.advantages, torch.Tensor):
                advantages_split = torch.chunk(
                    rollout_result.advantages, num_groups, dim=0
                )
            else:
                advantages_split = split_list(rollout_result.advantages, num_groups)

        recomputed_logprobs_split = None
        if rollout_result.recomputed_logprobs is not None:
            recomputed_logprobs_split = torch.chunk(
                rollout_result.recomputed_logprobs, num_groups, dim=0
            )

        ref_logprobs_split = None
        if rollout_result.ref_logprobs is not None:
            ref_logprobs_split = torch.chunk(
                rollout_result.ref_logprobs, num_groups, dim=0
            )

        values_split = None
        if rollout_result.values is not None:
            values_split = torch.chunk(rollout_result.values, num_groups, dim=0)

        returns_split = None
        if rollout_result.returns is not None:
            returns_split = torch.chunk(rollout_result.returns, num_groups, dim=0)

        # Create split RolloutResult objects
        for i in range(num_groups):
            split_result = RolloutResult(
                num_sequence=group_size,
                group_size=group_size,
                prompt_lengths=prompt_lengths_split[i],
                prompt_ids=prompt_ids_split[i],
                response_lengths=response_lengths_split[i],
                response_ids=response_ids_split[i],
                is_end=is_end_split[i],
                answers=answers_split[i] if answers_split is not None else None,
                image_data=image_data_split[i]
                if image_data_split is not None
                else None,
                multi_modal_inputs=multi_modal_inputs_split[i]
                if multi_modal_inputs_split is not None
                else None,
                prompt_texts=prompt_texts_split[i]
                if prompt_texts_split is not None
                else None,
                response_texts=response_texts_split[i]
                if response_texts_split is not None
                else None,
                rollout_logprobs=rollout_logprobs_split[i]
                if rollout_logprobs_split is not None
                else None,
                rewards=rewards_split[i] if rewards_split is not None else None,
                advantages=advantages_split[i]
                if advantages_split is not None
                else None,
                recomputed_logprobs=recomputed_logprobs_split[i]
                if recomputed_logprobs_split is not None
                else None,
                ref_logprobs=ref_logprobs_split[i]
                if ref_logprobs_split is not None
                else None,
                values=values_split[i] if values_split is not None else None,
                returns=returns_split[i] if returns_split is not None else None,
            )
            split_results.append(split_result)

        return split_results

    def to_actor_batch(
        self,
        data_seq_length: int,
        training_seq_length: int,
        pad_token: int,
    ) -> dict[str, torch.Tensor]:
        """
        Transform the rollout result into a format suitable for the actor.

        Args:
            data_seq_length (int): Maximum prompt length, e.g., 1024.
            training_seq_length (int): Total sequence length for training, e.g., 8192.
                The maximum response length is calculated as `training_seq_length - data_seq_length`.
            pad_token (int): Token used for padding, e.g., `tokenizer.pad_token_id`.

        Returns:
            dict[str, torch.Tensor]: A dictionary with keys:

            input_ids (torch.Tensor):
                Concatenated prompt and response token IDs,
                shape ``[batch_size, training_seq_length]``.

            attention_mask (torch.Tensor):
                Attention mask for the whole input sequence,
                Value: True for or prompt_ids and response_ids, False for others
                shape ``[batch_size, training_seq_length]``.

            response_mask (torch.Tensor):
                Mask participate in adv and loss calculation for the whole input sequence,
                To filter ids not generated by llm,
                Value: True for or response_ids generated by llm, False for others
                shape ``[batch_size, training_seq_length]``.

            is_end (torch.Tensor):
                Boolean tensor indicating whether the sequence ends,
                shape ``[batch_size]``.

            position_ids (torch.Tensor):
                Position IDs for the input sequence,
                shape ``[batch_size, training_seq_length]``.

            prompt_lengths (torch.Tensor):
                Lengths of the prompt sequences,
                shape ``[batch_size]``.

            response_lengths (torch.Tensor):
                Lengths of the response sequences,
                shape ``[batch_size]``.

            advantages (torch.Tensor), optional:
                Advantage values for the responses,
                shape ``[batch_size, training_seq_length - data_seq_length]``.
        """

        # len = training_seq_length: input_ids, attention_mask, position_ids, response_mask
        # each row: [prompt_padding, prompt_ids,    response_ids, ... ,response_padding]
        #           |<-- padding -->|<-- pmp len -->|<-- resp len --->|<-- padding --->|
        #           |<---- cfg.data.seq_length ---->|
        #           |<------------------ cfg.runner.seq_length --------------------->|
        # each row: [response_mask]
        #           |<------- padding ------->|<- llm resp ->|<- tool resp ->|<- llm resp ->|<- padding ->|
        #           |<-------- False -------->|<--- True --->|<--- False --->|<--- True --->|<-- False -->|
        #           |<- cfg.data.seq_length ->|<------ cfg.runner.seq_length - cfg.data.seq_length ------>|
        #           |<------------------------------ cfg.runner.seq_length ------------------------------>|

        # len = training_seq_length - data_seq_length: advantage, recomputed_logprobs/rollout_logprobs, ref_logprobs
        # each row: [response_ids, ...,                , response_padding]
        #           |<----- true response length ----->|<--- padding --->|
        #           |<-- cfg.runner.seq_length - cfg.data.seq_length ->|

        max_response_len = training_seq_length - data_seq_length

        # when do_down_sample is enabled, there might be no valid rewards
        if self.rewards is not None and self.rewards.numel() == 0:
            device = Worker.torch_device_type
            batch = {
                "input_ids": torch.zeros(
                    (0, training_seq_length), dtype=torch.long, device=device
                ),
                "attention_mask": torch.zeros(
                    (0, training_seq_length), dtype=torch.bool, device=device
                ),
                "response_mask": torch.zeros(
                    (0, training_seq_length), dtype=torch.bool, device=device
                ),
                "is_end": torch.zeros(0, dtype=torch.bool, device=device),
                "position_ids": torch.zeros(
                    (0, training_seq_length), dtype=torch.long, device=device
                ),
                "prompt_lengths": torch.zeros(0, dtype=torch.long, device=device),
                "response_lengths": torch.zeros(0, dtype=torch.long, device=device),
            }
            if self.advantages is not None:
                batch["advantages"] = torch.zeros(
                    (0, max_response_len), dtype=torch.float32, device=device
                )
            if self.recomputed_logprobs is not None:
                batch["recomputed_logprobs"] = torch.zeros(
                    (0, max_response_len), dtype=torch.float32, device=device
                )
            if self.ref_logprobs is not None:
                batch["ref_logprobs"] = torch.zeros(
                    (0, max_response_len), dtype=torch.float32, device=device
                )
            if self.rewards is not None:
                batch["rewards"] = torch.zeros(0, dtype=torch.float32, device=device)
            if self.values is not None:
                batch["values"] = torch.zeros(
                    (0, max_response_len), dtype=torch.float32, device=device
                )
            if self.returns is not None:
                batch["returns"] = torch.zeros(
                    (0, max_response_len), dtype=torch.float32, device=device
                )
            if self.rollout_logprobs is not None:
                batch["rollout_logprobs"] = torch.zeros(
                    (0, max_response_len), dtype=torch.float32, device=device
                )
            return batch

        prompt_lengths = torch.tensor(self.prompt_lengths)
        response_lengths = torch.tensor(self.response_lengths)
        is_end = torch.tensor(self.is_end, dtype=torch.bool)

        attention_mask, response_mask, position_ids = (
            self._get_attention_masks_and_position_ids(
                prompt_lengths=prompt_lengths,
                response_lengths=response_lengths,
                max_prompt_len=data_seq_length,
                total_len=training_seq_length,
            )
        )
        if self.response_mask is not None:
            response_mask = self._get_response_masks(
                self.response_mask,
                max_prompt_len=data_seq_length,
                total_len=training_seq_length,
            )

        prompt_ids = batch_pad_to_fixed_len(
            [torch.as_tensor(ids, dtype=torch.long) for ids in self.prompt_ids],
            max_batch_len=data_seq_length,
            pad_token=pad_token,
            left_pad=True,
        )

        response_ids = batch_pad_to_fixed_len(
            [torch.as_tensor(ids, dtype=torch.long) for ids in self.response_ids],
            max_batch_len=max_response_len,
            pad_token=pad_token,
        )
        input_ids = torch.cat(
            [prompt_ids, response_ids], dim=1
        )  # [B, training_seq_length]

        batch = {
            "input_ids": input_ids.to(Worker.torch_device_type),
            "attention_mask": attention_mask.to(Worker.torch_device_type),
            "response_mask": response_mask.to(Worker.torch_device_type),
            "is_end": is_end.to(Worker.torch_device_type),
            "position_ids": position_ids.to(Worker.torch_device_type),
            "prompt_lengths": prompt_lengths.to(Worker.torch_device_type),
            "response_lengths": response_lengths.to(Worker.torch_device_type),
        }

        self._validate_image_rows()
        if _has_image_payload(self.multi_modal_inputs):
            batch["multi_modal_inputs"] = list(self.multi_modal_inputs)

        if self.advantages is not None:
            if isinstance(self.advantages, torch.Tensor):
                batch["advantages"] = self.advantages.to(Worker.torch_device_type)
            else:
                response_attention_mask = attention_mask[
                    :, -max_response_len:
                ]  # [B, max_response_len]
                advantages = torch.tensor(self.advantages, dtype=torch.float32).reshape(
                    -1, 1
                )  # [B, 1]
                advantages = response_attention_mask.float().to(
                    Worker.torch_device_type
                ) * advantages.to(Worker.torch_device_type)
                batch["advantages"] = advantages.to(Worker.torch_device_type)

        if self.rewards is not None:
            batch["rewards"] = self.rewards.to(Worker.torch_device_type)
        if self.values is not None:
            batch["values"] = self.values.to(Worker.torch_device_type)
        if self.returns is not None:
            batch["returns"] = self.returns.to(Worker.torch_device_type)
        if self.rollout_logprobs is not None:
            logprobs = batch_pad_to_fixed_len(
                [
                    torch.as_tensor(logprobs, dtype=torch.float)
                    for logprobs in self.rollout_logprobs
                ],
                max_batch_len=max_response_len,
                pad_token=0,
            )
            batch["rollout_logprobs"] = logprobs.to(Worker.torch_device_type)
        if self.recomputed_logprobs is not None:
            batch["recomputed_logprobs"] = self.recomputed_logprobs.to(
                Worker.torch_device_type
            )
        if self.ref_logprobs is not None:
            batch["ref_logprobs"] = self.ref_logprobs.to(Worker.torch_device_type)
        return batch

    @staticmethod
    def merge_batches(
        batches: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        merged_batch = {}
        if len(batches) == 0:
            return merged_batch
        batches = _align_image_batches(batches)
        if len(batches) == 1:
            return batches[0]
        assert all(batch.keys() == batches[0].keys() for batch in batches[1:]), (
            f"All batches must have the same keys, got "
            f"{[sorted(batch.keys()) for batch in batches]}"
        )
        for key in batches[0].keys():
            if torch.is_tensor(batches[0][key]):
                merged_batch[key] = torch.cat([batch[key] for batch in batches], dim=0)
            elif isinstance(batches[0][key], list):
                merged_batch[key] = []
                for batch in batches:
                    merged_batch[key].extend(batch[key])
            else:
                raise ValueError(f"Unsupported batch key type: {type(batches[0][key])}")
        return merged_batch

    @staticmethod
    def split_results(
        rollout_result: "RolloutResult",
        split_num: int,
    ) -> list["RolloutResult"]:
        """
        Split a single RolloutResult into multiple RolloutResult objects by group_size.

        Args:
            rollout_result: The RolloutResult to be split

        Returns:
            list of split RolloutResult objects
        """

        rollout_result._validate_image_rows()
        group_size = rollout_result.group_size
        num_sequence = rollout_result.num_sequence
        assert num_sequence % (rollout_result.group_size * split_num) == 0, (
            f"num_sequence ({num_sequence}) must be divisible by split_num ({split_num}) and group_size ({rollout_result.group_size})"
        )

        list_none = [None for _ in range(split_num)]
        fields_split = {}
        list_fields = [
            "prompt_lengths",
            "prompt_ids",
            "response_lengths",
            "response_ids",
            "is_end",
        ]
        for k in list_fields:
            v = getattr(rollout_result, k)
            fields_split[k] = split_list(v, split_num)

        list_fields = [
            "answers",
            "image_data",
            "multi_modal_inputs",
            "prompt_texts",
            "response_texts",
            "rollout_logprobs",
            "response_mask",
        ]
        for k in list_fields:
            v = getattr(rollout_result, k)
            if v is not None:
                fields_split[k] = split_list(v, split_num)
            else:
                fields_split[k] = list_none

        optional_tensor_fields = [
            "recomputed_logprobs",
            "ref_logprobs",
            "values",
            "returns",
        ]
        for k in optional_tensor_fields:
            v = getattr(rollout_result, k)
            if v is not None:
                fields_split[k] = torch.chunk(v, split_num, dim=0)
            else:
                fields_split[k] = list_none

        optional_tensor_list_fields = [
            "rewards",
            "advantages",
        ]
        for k in optional_tensor_list_fields:
            v = getattr(rollout_result, k)
            if v is not None:
                if isinstance(v, torch.Tensor):
                    fields_split[k] = torch.chunk(v, split_num, dim=0)
                else:
                    fields_split[k] = split_list(v, split_num)
            else:
                fields_split[k] = list_none

        split_results = []
        for i in range(split_num):
            split_result = RolloutResult(
                num_sequence=num_sequence // split_num,
                group_size=group_size,
                prompt_lengths=fields_split["prompt_lengths"][i],
                prompt_ids=fields_split["prompt_ids"][i],
                response_lengths=fields_split["response_lengths"][i],
                response_ids=fields_split["response_ids"][i],
                is_end=fields_split["is_end"][i],
                rewards=fields_split["rewards"][i],
                advantages=fields_split["advantages"][i],
                prompt_texts=fields_split["prompt_texts"][i],
                response_texts=fields_split["response_texts"][i],
                answers=fields_split["answers"][i],
                image_data=fields_split["image_data"][i],
                multi_modal_inputs=fields_split["multi_modal_inputs"][i],
                response_mask=fields_split["response_mask"][i],
                rollout_logprobs=fields_split["rollout_logprobs"][i],
                recomputed_logprobs=fields_split["recomputed_logprobs"][i],
                ref_logprobs=fields_split["ref_logprobs"][i],
                values=fields_split["values"][i],
                returns=fields_split["returns"][i],
            )
            split_results.append(split_result)
        return split_results


@dataclass(kw_only=True)
class PayloadRef:
    """Where the training data of one finished group lives.

    The session server writes each group's payload parts to a channel and
    reports this locator with the group's completion metadata; the consumer
    (actor) gets the payload back with a keyed get on the channel. ``key``
    is the payload channel key, equal to the group id.
    """

    # Channel location, "channel://<channel-name>".
    locator: str
    key: int


@dataclass(kw_only=True)
class GroupMetadata:
    """Decision-relevant view of one finished query group.

    A rollout receiver can route, filter and order groups on this view
    alone and forward the result itself untouched. Producers that want
    the same treatment (a remote rollout client, a control/data-plane
    split) only need to emit an object with these fields.
    """

    group_id: Optional[int]
    # Agent task name of the group the result belongs to.
    task_name: Optional[str] = None
    # One reward per trajectory, in trajectory order.
    rewards: Optional[list[float]]
    # Weight version the group's earliest generate call started under and
    # the one its last call ended under; None when the rollout stamped no
    # versions.
    earliest_version: Optional[int]
    completion_version: Optional[int]
    # Total generated tokens across the group's sequences.
    num_gen_tokens: int
    # Number of generate calls the group took; one call per sequence,
    # since each turn of a multi-turn rollout is its own sequence.
    num_generate_calls: int
    # Where the group's training payload is stored, when the producer
    # keeps the result itself out-of-band (with the session server); None when
    # the result travels with this metadata.
    payload_ref: Optional[PayloadRef] = None


@dataclass(kw_only=True)
class DiscardedGroup:
    """Record of one group dropped before training; reasons are free-form
    task strings or "equal_reward" / "stale" from the rollout buffer."""

    group_id: int
    reason: str


@dataclass(kw_only=True)
class GroupDelivery:
    """Message the rollout buffer puts on the actor's channel when the
    session server is enabled.

    The training data itself stays in the payload channel named by
    ``payload_ref``; the actor fetches it with a keyed get on the group's
    key before training.
    """

    group_id: int
    task_name: Optional[str]
    payload_ref: PayloadRef


@dataclass(kw_only=True)
class DynamicRolloutResult:
    """Grouped multi-turn rollouts with real-length token sequences.

    Both Megatron and FSDP consume the same DynamicActorBatch conversion.
    """

    num_sequence: int
    group_size: int

    # index to trajectory.
    # idx_to_traj[i] = j means the i-th sequence is in the j-th trajectory.
    # 0 <= j < group_size.
    idx_to_traj: list[int]

    # size of belows are num_sequence
    input_ids: list[list[int]]
    rollout_logprobs: Optional[list[list[float]]] = None
    multi_modal_inputs: Optional[list[Optional[dict]]] = None
    response_mask: Optional[list[list[bool]]] = None
    recomputed_logprobs: Optional[TokenRows] = None
    ref_logprobs: Optional[TokenRows] = None
    prompt_lengths: list[int]
    response_lengths: list[int]
    is_end: list[bool]
    rewards: Optional[torch.Tensor | list[float]] = None
    advantages: Optional[TokenRows] = None
    values: Optional[TokenRows] = None
    returns: Optional[TokenRows] = None

    # Weight versions of the generate call that produced each sequence
    # (one entry per sequence, aligned with input_ids): the version the
    # rollout instance had loaded when the call started and when it ended.
    # None when the rollout did not stamp versions (synchronous training).
    version_start: Optional[list[int]] = None
    version_end: Optional[list[int]] = None

    # Id of the query group this result belongs to, set by the agent loop
    # from the issuing request's group_ids. Merged results span several
    # groups and split results are rebuilt without it, so both carry None.
    group_id: Optional[int] = None

    # Agent task name of the group this result belongs to, set by the agent
    # loop from the issuing request's task_names; merges and splits leave
    # it None for the same reason as group_id above.
    task_name: Optional[str] = None

    # extra fields used in training for custom process
    extra_fields_train: dict[str, list] = field(default_factory=dict)

    # extra fields used in reward / eval. not used in training
    extra_fields_turn: Optional[dict] = None  # [num_sequence]
    extra_fields_traj: Optional[dict] = None  # [group_size]
    extra_fields_group: Optional[dict] = None  # [1]

    def _validate_image_rows(self) -> None:
        _validate_image_rows(self.multi_modal_inputs, self.num_sequence)

    def group_metadata(self) -> GroupMetadata:
        """Summarize this group for routing and filtering decisions.

        Trajectory rewards are read per trajectory (one value per
        trajectory, first sequence's reward of each); a trajectory with no
        retained sequence contributes None.
        """
        rewards: list[Optional[float]] = [None] * self.group_size
        for seq_idx, traj_idx in enumerate(self.idx_to_traj):
            if self.rewards is not None and rewards[traj_idx] is None:
                rewards[traj_idx] = float(self.rewards[seq_idx])

        versions = (
            self.version_start + self.version_end
            if self.version_start is not None and self.version_end is not None
            else None
        )
        num_gen_tokens = (
            sum(sum(1 for flag in mask if flag) for mask in self.response_mask)
            if self.response_mask is not None
            else sum(self.response_lengths)
        )
        return GroupMetadata(
            group_id=self.group_id,
            task_name=self.task_name,
            rewards=rewards,
            earliest_version=min(versions) if versions else None,
            completion_version=max(versions) if versions else None,
            num_gen_tokens=num_gen_tokens,
            num_generate_calls=self.num_sequence,
        )

    def to_actor_batch(self) -> DynamicActorBatch:
        """Build CPU rows with token fields indexed by absolute token position."""
        lengths = [p + r for p, r in zip(self.prompt_lengths, self.response_lengths)]
        if self.response_mask is not None:
            if len(self.response_mask) != self.num_sequence:
                raise ValueError(
                    "response_mask must have one entry per sequence: "
                    f"expected {self.num_sequence}, got {len(self.response_mask)}."
                )
            response_mask_rows = []
            for idx, (mask, length) in enumerate(zip(self.response_mask, lengths)):
                mask_tensor = torch.as_tensor(mask, dtype=torch.bool)
                if len(mask_tensor) != length:
                    raise ValueError(
                        f"response_mask[{idx}] length ({len(mask_tensor)}) does not "
                        f"match sequence length ({length})."
                    )
                response_mask_rows.append(mask_tensor)
        else:
            response_mask_rows = [
                torch.arange(n) >= p for n, p in zip(lengths, self.prompt_lengths)
            ]
        batch: DynamicActorBatch = {
            "idx_to_traj": list(self.idx_to_traj),
            "input_ids": [
                torch.as_tensor(ids, dtype=torch.long) for ids in self.input_ids
            ],
            "attention_mask": [torch.ones(n, dtype=torch.bool) for n in lengths],
            "response_mask": response_mask_rows,
            "position_ids": [torch.arange(n) for n in lengths],
            "prompt_lengths": torch.tensor(self.prompt_lengths, dtype=torch.int32),
            "response_lengths": torch.tensor(self.response_lengths, dtype=torch.int32),
            "is_end": torch.tensor(self.is_end, dtype=torch.bool),
            **{
                f"extra:{k}": torch.as_tensor(v).cpu()
                for k, v in self.extra_fields_train.items()
            },
        }
        self._validate_image_rows()
        if _has_image_payload(self.multi_modal_inputs):
            batch["multi_modal_inputs"] = list(self.multi_modal_inputs)
        if self.rewards is not None:
            batch["rewards"] = (
                self.rewards.detach().cpu()
                if torch.is_tensor(self.rewards)
                else torch.as_tensor(self.rewards, dtype=torch.float32)
            ).flatten()
        if self.rollout_logprobs is not None:
            batch["rollout_logprobs"] = [
                torch.cat((torch.zeros(p), torch.as_tensor(row, dtype=torch.float32)))
                for p, row in zip(self.prompt_lengths, self.rollout_logprobs)
            ]
        for key in (
            "recomputed_logprobs",
            "ref_logprobs",
            "advantages",
            "values",
            "returns",
        ):
            values = getattr(self, key)
            if values is not None:
                batch[key] = [
                    row[:n].detach().cpu().clone() for row, n in zip(values, lengths)
                ]
        return batch

    @staticmethod
    def materialize_actor_batch(
        batch: dict, seq_length: int, pad_token: int, device: torch.device | str = "cpu"
    ) -> dict:
        """Pad one microbatch for the existing loss contract."""
        result = {}
        for key, value in batch.items():
            if isinstance(value, list) and value and torch.is_tensor(value[0]):
                padded = batch_pad_to_fixed_len(
                    value, seq_length, pad_token if key == "input_ids" else 0
                )
                result[key] = padded.to(device)
            elif torch.is_tensor(value):
                result[key] = value.to(device)
            else:
                result[key] = value
        return result

    @staticmethod
    def merge_batches(
        batches: list[DynamicActorBatch],
        group_size: int | None = None,
        adjust_traj_indices: bool = True,
        return_num_sequence_per_group: bool = False,
    ) -> DynamicActorBatch | tuple[DynamicActorBatch, list[int]]:
        """
        Merge multiple batches into one batch.

        Args:
            batches: List of batch dictionaries to merge
            group_size: The group_size for adjusting trajectory indices.Required if adjust_traj_indices is True.
            adjust_traj_indices: If True, adjusts idx_to_traj with trajectory offset (for training).
                            If False, keeps original indices (for inference).
            return_num_sequence_per_group: If True, returns tuple (merged_batch, num_sequence_per_group).
                                        If False, returns only merged_batch.

        Returns:
            If return_num_sequence_per_group is False: merged_batch
            If return_num_sequence_per_group is True: (merged_batch, num_sequence_per_group)
        """

        merged_batch = {}
        if len(batches) == 0:
            if return_num_sequence_per_group:
                return merged_batch, []
            return merged_batch

        batches = _align_image_batches(batches)
        if len(batches) == 1:
            if return_num_sequence_per_group:
                num_sequence_per_group = [batches[0]["response_lengths"].shape[0]]
                return batches[0], num_sequence_per_group
            return batches[0]

        # Compute num_sequence_per_group if needed
        num_sequence_per_group = None
        if return_num_sequence_per_group:
            num_sequence_per_group = [
                batch["response_lengths"].shape[0] for batch in batches
            ]

        # Validate group_size if adjusting indices
        if adjust_traj_indices and group_size is None:
            raise ValueError(
                "group_size must be provided when adjust_traj_indices is True"
            )

        for key in batches[0].keys():
            if key == "idx_to_traj" and adjust_traj_indices:
                # Special handling for idx_to_traj: adjust with trajectory offset
                merged_batch[key] = []
                for i, batch in enumerate(batches):
                    merged_batch[key].extend([j + i * group_size for j in batch[key]])
            elif torch.is_tensor(batches[0][key]):
                merged_batch[key] = torch.cat([batch[key] for batch in batches], dim=0)
            elif isinstance(batches[0][key], list):
                merged_batch[key] = []
                for batch in batches:
                    merged_batch[key].extend(batch[key])
            elif isinstance(batches[0][key], (int, float)):
                # Sum scalar values (e.g., num_valid_planner_turns, num_valid_worker_turns)
                merged_batch[key] = sum(batch[key] for batch in batches)
            else:
                raise ValueError(f"Unsupported batch key type: {type(batches[0][key])}")

        if return_num_sequence_per_group:
            return merged_batch, num_sequence_per_group
        return merged_batch

    @staticmethod
    def pack_traj_batch(
        context: dict,
        batch: DynamicActorBatch,
    ) -> DynamicActorBatch:
        """Pack multi-turn samples from the same trajectory into fewer sequences.

        This function detects prefix/suffix relationships among turns that belong
        to the same trajectory, then folds compatible turns into a single packed
        sequence while merging token-level fields such as advantages/logprobs.

        Args:
            context: Runtime context containing packing options (e.g. folding_scale).
            batch: Dynamic rollout actor batch before packing.

        Returns:
            Packed batch with updated tensors and `idx_to_traj` mapping.
        """

        # calculate pack map
        traj_to_idx = {}
        for idx, traj in enumerate(batch["idx_to_traj"]):
            if traj not in traj_to_idx:
                traj_to_idx[traj] = []
            traj_to_idx[traj].append(idx)

        prompt_lengths = batch["prompt_lengths"].tolist()
        response_lengths = batch["response_lengths"].tolist()
        mm_inputs = batch.get("multi_modal_inputs")
        pack_map: dict[int, list[int]] = {}
        passed_as_suffix = set()
        for traj, idxes in traj_to_idx.items():
            idxes = sorted(idxes, key=lambda x: prompt_lengths[x])
            for i, left in enumerate(idxes):
                for right in idxes[i + 1 :]:
                    if right in passed_as_suffix:
                        continue
                    # Skip overlapping response spans to avoid mixing turns.
                    left_mask = batch["response_mask"][left]
                    right_mask = batch["response_mask"][right]
                    common_length = min(left_mask.numel(), right_mask.numel())
                    mask_overlap = torch.logical_and(
                        left_mask[:common_length], right_mask[:common_length]
                    )
                    if mask_overlap.any():
                        continue
                    left_len = prompt_lengths[left] + response_lengths[left]
                    left_ids = batch["input_ids"][left][:left_len]
                    right_ids = batch["input_ids"][right][:left_len]
                    if not torch.equal(left_ids, right_ids):
                        continue
                    if mm_inputs is not None and not _mm_inputs_prefix_matches(
                        mm_inputs[left], mm_inputs[right], left_len
                    ):
                        continue
                    pack_map[right] = [*pack_map.pop(left, []), left]
                    passed_as_suffix.add(right)
                    break

        num_sequence = len(batch["idx_to_traj"])
        new_idx_to_traj = []
        split_params: dict[str, Union[torch.Tensor, list]] = {}
        tensor_keys = [
            "input_ids",
            "attention_mask",
            "response_mask",
            "position_ids",
            "is_end",
            "prompt_lengths",
            "response_lengths",
            "recomputed_logprobs",
            "rollout_logprobs",
            "ref_logprobs",
            "rewards",
            "advantages",
            "values",
            "returns",
            "loss_scales",
            *(k for k in batch.keys() if k.startswith("extra:")),
        ]
        token_keys = {
            "input_ids",
            "attention_mask",
            "response_mask",
            "position_ids",
            "recomputed_logprobs",
            "rollout_logprobs",
            "ref_logprobs",
            "advantages",
            "values",
            "returns",
            "loss_scales",
        }
        custom_keys = [
            "idx_to_traj",
            "multi_modal_inputs",
        ]
        for k, v in batch.items():
            if k in tensor_keys:
                split_params[k] = (
                    [row.clone().unsqueeze(0) for row in v]
                    if k in token_keys
                    else list(torch.chunk(v.clone(), num_sequence, dim=0))
                )
            else:
                assert k in custom_keys, f"bad key {k}"

        # fit values after pack
        for suffix, prefixes in pack_map.items():
            idxes = [*prefixes, suffix]
            assert len(idxes) >= 2
            assert len({split_params["rewards"][idx].item() for idx in idxes}) == 1

            target_length = split_params["input_ids"][suffix].shape[1]
            for key in (
                "response_mask",
                "recomputed_logprobs",
                "rollout_logprobs",
                "ref_logprobs",
                "advantages",
                "values",
                "returns",
                "loss_scales",
            ):
                if key in split_params:
                    rows = batch_pad_to_fixed_len(
                        [split_params[key][idx].squeeze(0) for idx in idxes],
                        target_length,
                        0,
                    )
                    for idx, row in zip(idxes, rows):
                        split_params[key][idx] = row.unsqueeze(0)

            # Copy fixed token targets at each turn's disjoint action positions.
            for key in [
                "recomputed_logprobs",
                "rollout_logprobs",
                "ref_logprobs",
                "advantages",
                "values",
                "returns",
            ]:
                if key not in split_params:
                    continue
                value = [
                    split_params[key][idx].masked_fill(
                        ~split_params["response_mask"][idx], 0
                    )
                    for idx in idxes
                ]
                split_params[key][suffix] = torch.stack(value).sum(dim=0)

            # Re-scale loss_scales to preserve total per-turn contribution.
            if "loss_scales" in split_params:
                masked_counts = [
                    split_params["response_mask"][idx].sum().item() for idx in idxes
                ]
                masked_count_all = sum(masked_counts)
                value = [
                    split_params["loss_scales"][idx].masked_fill(
                        ~split_params["response_mask"][idx], 0
                    )
                    * (masked_count_all / masked_counts[i])
                    for i, idx in enumerate(idxes)
                ]
                split_params["loss_scales"][suffix] = torch.stack(value).sum(dim=0)

            response_mask = [split_params["response_mask"][idx] for idx in idxes]
            split_params["response_mask"][suffix] = (
                torch.stack(response_mask).sum(dim=0).bool()
            )

            all_length = (
                split_params["prompt_lengths"][suffix]
                + split_params["response_lengths"][suffix]
            )
            prompt_length = split_params["prompt_lengths"][prefixes[0]]
            split_params["prompt_lengths"][suffix] = prompt_length
            split_params["response_lengths"][suffix] = all_length - prompt_length

        all_prefixes = {j for i in pack_map.values() for j in i}
        pack_params = {k: [] for k in batch.keys() if k not in custom_keys}
        new_mm_inputs = [] if mm_inputs is not None else None
        for i in range(num_sequence):
            if i in all_prefixes:
                continue

            for k in tensor_keys:
                if k not in pack_params:
                    continue
                pack_params[k].append(split_params[k][i])
            new_idx_to_traj.append(batch["idx_to_traj"][i])
            if new_mm_inputs is not None:
                new_mm_inputs.append(mm_inputs[i])

        packed_batch = {}
        for k, v in pack_params.items():
            assert k in tensor_keys, k
            packed_batch[k] = (
                [row.squeeze(0) for row in v]
                if k in token_keys
                else torch.cat(v, dim=0)
            )
        packed_batch["idx_to_traj"] = new_idx_to_traj
        if new_mm_inputs is not None:
            packed_batch["multi_modal_inputs"] = new_mm_inputs
        num_sequence_after = len(new_idx_to_traj)
        folding_scale = context.get("folding_scale", [])
        if "group_level" in folding_scale:
            ratio = num_sequence_after / num_sequence
            packed_batch["loss_scales"] = [
                row * ratio for row in packed_batch["loss_scales"]
            ]

        return packed_batch

    @staticmethod
    def _merge_version_fields(
        rollout_results: list["DynamicRolloutResult"],
    ) -> tuple[Optional[list[int]], Optional[list[int]]]:
        """Concatenate version_start/version_end across results, or None if absent.

        Results with versions and results without cannot be mixed: downstream
        staleness statistics would silently drop the version-less part.
        """
        has_version = [
            res.version_start is not None and res.version_end is not None
            for res in rollout_results
        ]
        if not any(has_version):
            return None, None
        assert all(has_version), (
            "cannot merge rollout results that mix results with weight "
            "versions and results without (version_start/version_end)"
        )
        version_start = sum((list(res.version_start) for res in rollout_results), [])
        version_end = sum((list(res.version_end) for res in rollout_results), [])
        return version_start, version_end

    @staticmethod
    def merge_result_list(
        rollout_results: list["DynamicRolloutResult"],
    ) -> "DynamicRolloutResult":
        """
        Merge a list of DynamicRolloutResult objects into a single DynamicRolloutResult.

        Args:
            rollout_results: List of DynamicRolloutResult objects to merge

        Returns:
            A single merged DynamicRolloutResult
        """

        assert len(rollout_results) > 0, "No rollout results to merge."
        for res in rollout_results:
            res._validate_image_rows()
        if len(rollout_results) == 1:
            return rollout_results[0]

        version_start, version_end = DynamicRolloutResult._merge_version_fields(
            rollout_results
        )

        merged_result = DynamicRolloutResult(
            num_sequence=sum(res.num_sequence for res in rollout_results),
            group_size=rollout_results[0].group_size,
            idx_to_traj=[],
            input_ids=[],
            rollout_logprobs=None,
            prompt_lengths=[],
            response_lengths=[],
            is_end=[],
            version_start=version_start,
            version_end=version_end,
            extra_fields_train=dict.fromkeys(
                rollout_results[0].extra_fields_train.keys()
            ),
        )

        carry_payloads = any(
            _has_image_payload(res.multi_modal_inputs) for res in rollout_results
        )
        carry_response_mask = any(
            res.response_mask is not None for res in rollout_results
        )
        for res in rollout_results:
            # Merge required list fields (size: num_sequence)
            merged_result.idx_to_traj.extend(res.idx_to_traj)
            merged_result.input_ids.extend(res.input_ids)
            merged_result.prompt_lengths.extend(res.prompt_lengths)
            merged_result.response_lengths.extend(res.response_lengths)
            merged_result.is_end.extend(res.is_end)
            if res.rollout_logprobs is not None:
                merged_result.rollout_logprobs = (
                    merged_result.rollout_logprobs or []
                ) + list(res.rollout_logprobs)

            if carry_payloads:
                payloads = res.multi_modal_inputs
                if payloads is None:
                    payloads = [None] * res.num_sequence
                merged_result.multi_modal_inputs = (
                    merged_result.multi_modal_inputs or []
                ) + list(payloads)

            if carry_response_mask:
                masks = res.response_mask
                if masks is None:
                    masks = [
                        [False] * p + [True] * r
                        for p, r in zip(res.prompt_lengths, res.response_lengths)
                    ]
                merged_result.response_mask = (
                    merged_result.response_mask or []
                ) + list(masks)

            # Merge tensor fields (size: num_sequence)
            for key in ("recomputed_logprobs", "ref_logprobs"):
                value = getattr(res, key)
                if value is None:
                    continue
                previous = getattr(merged_result, key)
                setattr(merged_result, key, (previous or []) + value)

            if res.rewards is not None:
                if isinstance(res.rewards, list):
                    merged_result.rewards = merge_list(
                        merged_result.rewards, res.rewards
                    )
                elif isinstance(res.rewards, torch.Tensor):
                    merged_result.rewards = merge_tensor(
                        merged_result.rewards, res.rewards
                    )
                else:
                    raise ValueError(f"Wrong type of rewards {type(res.rewards)}")

            for name in ("values", "returns"):
                value = getattr(res, name)
                if value is not None:
                    setattr(
                        merged_result,
                        name,
                        (getattr(merged_result, name) or []) + value,
                    )

            if res.advantages is not None:
                merged_result.advantages = (
                    merged_result.advantages or []
                ) + res.advantages

            for k, v in res.extra_fields_train.items():
                if v is not None:
                    if merged_result.extra_fields_train[k] is None:
                        merged_result.extra_fields_train[k] = []
                    merged_result.extra_fields_train[k].extend(v)

        return merged_result

    @staticmethod
    def split_results(
        rollout_result: "DynamicRolloutResult",
        num_sequence_per_group: list[int],
    ) -> list["DynamicRolloutResult"]:
        """
        split the DynamicRolloutResult into multiple smaller DynamicRolloutResult objects.

        Args:
            rollout_result: The DynamicRolloutResult to split
            num_sequence_per_group: The number of sequences in each group

        Returns:
            A list of split DynamicRolloutResult objects
        """

        rollout_result._validate_image_rows()
        num_sequence = rollout_result.num_sequence
        if sum(num_sequence_per_group) != num_sequence:
            raise ValueError("sum(num_sequence_per_group) != num_sequence")

        split_results: list[DynamicRolloutResult] = []
        start_idx = 0

        for split_size in num_sequence_per_group:
            end_idx = start_idx + split_size

            split_idx_to_traj = rollout_result.idx_to_traj[start_idx:end_idx]
            split_version_start = (
                None
                if rollout_result.version_start is None
                else rollout_result.version_start[start_idx:end_idx]
            )
            split_version_end = (
                None
                if rollout_result.version_end is None
                else rollout_result.version_end[start_idx:end_idx]
            )
            split_input_ids = rollout_result.input_ids[start_idx:end_idx]
            split_prompt_lengths = rollout_result.prompt_lengths[start_idx:end_idx]
            split_response_lengths = rollout_result.response_lengths[start_idx:end_idx]
            split_is_end = rollout_result.is_end[start_idx:end_idx]
            split_rewards = rollout_result.rewards[start_idx:end_idx]
            if rollout_result.rollout_logprobs is not None:
                split_rollout_logprobs = rollout_result.rollout_logprobs[
                    start_idx:end_idx
                ]
            else:
                split_rollout_logprobs = None
            split_extra_fields_train = {
                k: v[start_idx:end_idx]
                for k, v in rollout_result.extra_fields_train.items()
            }

            split_recomputed_logprobs = None
            if rollout_result.recomputed_logprobs is not None:
                split_recomputed_logprobs = rollout_result.recomputed_logprobs[
                    start_idx:end_idx
                ]

            split_ref_logprobs = None
            if rollout_result.ref_logprobs is not None:
                split_ref_logprobs = rollout_result.ref_logprobs[start_idx:end_idx]

            split_multi_modal_inputs = None
            if rollout_result.multi_modal_inputs is not None:
                slice_payloads = rollout_result.multi_modal_inputs[start_idx:end_idx]
                if _has_image_payload(slice_payloads):
                    split_multi_modal_inputs = slice_payloads

            split_response_mask = (
                rollout_result.response_mask[start_idx:end_idx]
                if rollout_result.response_mask is not None
                else None
            )

            # construct the split DynamicRolloutResult
            split_result = DynamicRolloutResult(
                num_sequence=split_size,
                group_size=rollout_result.group_size,
                idx_to_traj=split_idx_to_traj,
                input_ids=split_input_ids,
                rollout_logprobs=split_rollout_logprobs,
                multi_modal_inputs=split_multi_modal_inputs,
                response_mask=split_response_mask,
                recomputed_logprobs=split_recomputed_logprobs,
                ref_logprobs=split_ref_logprobs,
                prompt_lengths=split_prompt_lengths,
                response_lengths=split_response_lengths,
                is_end=split_is_end,
                rewards=split_rewards,
                version_start=split_version_start,
                version_end=split_version_end,
                advantages=rollout_result.advantages[start_idx:end_idx]
                if rollout_result.advantages is not None
                else None,
                values=rollout_result.values[start_idx:end_idx]
                if rollout_result.values is not None
                else None,
                returns=rollout_result.returns[start_idx:end_idx]
                if rollout_result.returns is not None
                else None,
                extra_fields_train=split_extra_fields_train,
            )

            split_results.append(split_result)
            start_idx = end_idx
        return split_results


class BatchResizingIterator:
    """The iterator for handling getting a batch and split it as a batch iterator with optional dynamic batch size."""

    def __init__(
        self,
        cfg: DictConfig,
        get_batch_fn: Callable,
        micro_batch_size: int,
        total_batch_size: int,
        num_global_batches: int,
        forward_only: bool,
        batch_tensor_key: str = "input_ids",
    ):
        """Initialize the BatchResizingIterator.

        Args:
            cfg (DictConfig): The configuration object.
            get_batch_fn (Callable): The function to get the batch.
            micro_batch_size (int): The size of the micro batch.
            total_batch_size (int): The total batch size.
            num_global_batches (int): The number of global batches.
            forward_only (bool): Whether to run in forward-only mode.
            batch_tensor_key (str): The key for retrieving a sample batch tensor, which will be used to measure the batch size and sequence length. By default, this is "input_ids", which means the input_ids tensor's shape will be used to determine batch size and sequence length.
        """
        self.cfg = cfg
        self.get_batch_fn = get_batch_fn
        self.micro_batch_size = micro_batch_size
        self.num_global_batches = num_global_batches
        self.total_batch_size = total_batch_size
        self.global_batch_size = total_batch_size // num_global_batches
        self.forward_only = forward_only
        self.batch_tensor_key = batch_tensor_key

        self.consumed_batch_size = 0
        self.micro_batch_iter = iter([])
        self.global_batch_iter = iter([])
        self.prefetch_micro_batch = None
        self.global_batch_done = False
        self.batches = []
        self.get_batch_fn_handler = None
        self.global_batch_handler: Optional[Callable] = None

    def register_get_batch_handler(self, handler: Callable):
        """This enables processing a batch after calling self.get_batch_fn.

        Args:
            handler (Callable): The handler function to process the return value of self.get_batch_fn.
        """
        self.get_batch_fn_handler = handler

    def reset_total_batch_size(self, total_batch_size: int):
        self.total_batch_size = total_batch_size
        self.global_batch_size = total_batch_size // self.num_global_batches

    def check_finished_global_batch(self):
        assert self.global_batch_done, (
            f"Batch iterator has not finished for this global batch, only consumed {self.consumed_batch_size} sequences, expected {self.global_batch_size}"
        )

    def get_all_batches(self):
        """Retrieve all the batches (merged) iterated after the last call to get_all_batches."""
        batch = RolloutResult.merge_batches(self.batches)
        self.batches = []
        return batch

    def prefetch_one_batch(self):
        """Get the total sequence length, number of microbatches, and indices based on the batch information and dynamic batch sizing."""
        if self.prefetch_micro_batch is None:
            self.prefetch_micro_batch = next(self)
        return self.prefetch_micro_batch

    def _get_next_micro_batch(self):
        """Retrieve the next micro batch from the current microbatch iterator."""
        if self.prefetch_micro_batch is not None:
            # If a microbatch has already been prefetched for batch info computation
            # Return the prefetched microbatch
            micro_batch = self.prefetch_micro_batch
            self.prefetch_micro_batch = None
        else:
            micro_batch: dict[str, torch.Tensor] = next(self.micro_batch_iter)
            self.global_batch_done = False
            self.consumed_batch_size += micro_batch[self.batch_tensor_key].shape[0]
            self.batches.append(micro_batch)
            if self.consumed_batch_size == self.global_batch_size:
                # A global batch has been consumed, store the global batch step history
                self.consumed_batch_size = 0
                self.global_batch_done = True
            else:
                assert self.consumed_batch_size < self.global_batch_size, (
                    f"Received batches with a total size of {self.consumed_batch_size}, which exceeds the global batch size per dp {self.global_batch_size}. This suggests that the configured global batch size cannot be divided by the actual batch size."
                )
        return micro_batch

    def register_global_batch_handler(self, handler: Callable):
        """This enables processing a global batch before it's splitting into microbatches and consumed.

        Args:
            handler (Callable): The handler function to process the global batch. This function will receive a single argument, which is the global batch to process, and returns the processed global batch.
        """
        self.global_batch_handler = handler

    def _fill_global_batches(self, current_batch: dict[str, torch.Tensor]):
        """Keep getting batches until the batch size is multiple of a global batch if requires_global_batch."""
        current_batch_size = current_batch[self.batch_tensor_key].shape[0]
        while (
            current_batch_size < self.global_batch_size
            and current_batch_size % self.global_batch_size != 0
        ):
            new_batch, result = self.get_batch_fn()
            if self.get_batch_fn_handler is not None:
                new_batch = self.get_batch_fn_handler(new_batch)
            current_batch = RolloutResult.merge_batches([current_batch, new_batch])
            current_batch_size = current_batch[self.batch_tensor_key].shape[0]
        return current_batch

    def _get_global_batches(self):
        """Split a batch into multiple global batches, each of which will be used for one step of inference/training."""
        batch, result = self.get_batch_fn()
        if self.get_batch_fn_handler is not None:
            batch = self.get_batch_fn_handler(batch)
        batch_size = result.num_sequence
        if batch_size % self.global_batch_size != 0:
            if self.global_batch_handler is not None:
                # No need to fill global batches if it's already filled by full batches
                batch = self._fill_global_batches(batch)
                batch_size = get_batch_size(batch, self.batch_tensor_key)
            else:
                # If the batch size is smaller than the global batch size per data parallel group,
                # we can return the batch as is
                return iter([batch])
        num_splits = batch_size // self.global_batch_size
        return get_iterator_k_split(
            batch,
            num_splits=num_splits,
            shuffle=self.cfg.algorithm.get("shuffle_rollout", True),
            shuffle_seed=self.cfg.actor.seed,
        )

    def __iter__(self):
        """Return the iterator object itself."""
        return self

    def __next__(self):
        """Retrieve the next micro batch from the current microbatch iterator."""
        try:
            return self._get_next_micro_batch()
        except StopIteration:
            try:
                global_batch = next(self.global_batch_iter)
            except StopIteration:
                # If both the current micro and global batch iterators are exhausted, fetch a new batch
                self.global_batch_iter = self._get_global_batches()
                global_batch = next(self.global_batch_iter)

            if self.global_batch_handler is not None:
                global_batch = self.global_batch_handler(global_batch)
                assert global_batch is not None, (
                    f"global batch handler {self.global_batch_handler} must not return None."
                )

            global_batch_size = get_batch_size(global_batch, self.batch_tensor_key)
            self.micro_batch_iter = get_iterator_k_split(
                global_batch,
                num_splits=global_batch_size // self.micro_batch_size,
                shuffle=self.cfg.algorithm.get("shuffle_rollout", True),
                shuffle_seed=self.cfg.actor.seed,
            )

            return self._get_next_micro_batch()
