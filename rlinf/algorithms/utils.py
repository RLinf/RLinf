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

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Callable, Optional

import torch

from rlinf.utils.utils import masked_mean


def resolve_clip_ratio_c(clip_ratio_c: Any) -> Optional[float]:
    """Validate and normalize PPO dual-clip bound ``algorithm.clip_ratio_c``.

    ``None`` disables dual-clip; otherwise a finite number strictly greater than
    ``1.0`` is required.
    """
    if clip_ratio_c is None:
        return None
    if (
        isinstance(clip_ratio_c, bool)
        or not isinstance(clip_ratio_c, (int, float))
        or not math.isfinite(clip_ratio_c)
        or float(clip_ratio_c) <= 1.0
    ):
        raise ValueError(
            "Expected algorithm.clip_ratio_c to be None or a finite number > 1.0, "
            f"got {clip_ratio_c!r}."
        )
    return float(clip_ratio_c)


def apply_importance_sampling_correction(
    advantages: torch.Tensor,
    recomputed_logprobs: torch.Tensor,
    rollout_logprobs: torch.Tensor,
    clip: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reweight advantages when rollout and actor score actions differently.

    Rollout samples with one implementation and the actor recomputes the same
    actions with another, so the two log-probabilities can differ. Each
    advantage is scaled by the detached weight ``min(exp(recomputed -
    rollout), clip)``.

    Args:
        advantages: Advantages to correct.
        recomputed_logprobs: Actor log-probabilities of the sampled actions.
        rollout_logprobs: Rollout log-probabilities of the same actions, with
            the same shape as ``recomputed_logprobs``.
        clip: Positive upper bound on the importance weight.

    Returns:
        The corrected advantages, the unclipped importance weights, and the log
        ratios ``recomputed - rollout``. Callers report metrics from the last
        two.

    Raises:
        ValueError: If the log-probability shapes differ or ``clip`` is not
            positive.
    """
    if recomputed_logprobs.shape != rollout_logprobs.shape:
        raise ValueError(
            "Expected recomputed_logprobs and rollout_logprobs to have the same "
            f"shape, got {tuple(recomputed_logprobs.shape)} and "
            f"{tuple(rollout_logprobs.shape)}."
        )
    if clip <= 0:
        raise ValueError(f"Expected a positive importance_sampling_clip, got {clip}.")

    log_ratio = recomputed_logprobs - rollout_logprobs
    importance_weight = torch.clamp(log_ratio, min=-20.0, max=20.0).exp()
    corrected_advantages = (
        advantages * torch.clamp(importance_weight, max=clip).detach()
    )
    return corrected_advantages, importance_weight, log_ratio


def huber_loss(error: torch.Tensor, delta: float) -> torch.Tensor:
    return torch.where(
        error.abs() < delta, 0.5 * error**2, delta * (error.abs() - 0.5 * delta)
    )


def kl_penalty(
    logprob: torch.FloatTensor, ref_logprob: torch.FloatTensor, kl_penalty
) -> torch.FloatTensor:
    """
    Compute KL divergence given logprob and ref_logprob.
    Copied from https://github.com/huggingface/trl/blob/main/trl/trainer/ppo_trainer.py#L1104
    See more description in http://joschu.net/blog/kl-approx.html

    Args:
        logprob:
        ref_logprob:

    Returns:

    """
    if kl_penalty in ("kl", "k1"):
        return logprob - ref_logprob

    if kl_penalty == "abs":
        return (logprob - ref_logprob).abs()

    if kl_penalty in ("mse", "k2"):
        return 0.5 * (logprob - ref_logprob).square()

    # J. Schulman. Approximating kl divergence, 2020.
    # # URL http://joschu.net/blog/kl-approx.html.
    if kl_penalty in ("low_var_kl", "k3"):
        kl = ref_logprob - logprob
        # For numerical stability
        kl = torch.clamp(kl, min=-20, max=20)
        ratio = torch.exp(kl)
        kld = (ratio - kl - 1).contiguous()
        return torch.clamp(kld, min=-10, max=10)

    if kl_penalty == "full":
        # so, here logprob and ref_logprob should contain the logits for every token in vocabulary
        raise NotImplementedError

    raise NotImplementedError


def preprocess_embodied_advantages_inputs(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: Optional[torch.Tensor] = None,
    loss_mask: Optional[torch.Tensor] = None,
    loss_mask_sum: Optional[torch.Tensor] = None,
    valid_action_mask: Optional[torch.Tensor] = None,
    **kwargs,
) -> dict:
    """
    Preprocess inputs before computing advantages & returns.
    Unify names & formats, align with math interfaces.
    """
    if kwargs["reward_type"] == "chunk_level":
        # TODO: need check
        # rewards, dones, loss_mask, loss_mask_sum: [n_chunk_steps, bsz, num_action_chunks] -> [n_chunk_steps, bsz, 1]
        rewards = rewards.sum(dim=-1, keepdim=True)
        dones = dones.max(dim=-1, keepdim=True)[0]
        if loss_mask is not None:
            loss_mask = loss_mask.max(dim=-1, keepdim=True)[0]
        if loss_mask_sum is not None:
            loss_mask_sum = loss_mask_sum.max(dim=-1, keepdim=True)[0]
        if valid_action_mask is not None:
            valid_action_mask = valid_action_mask.any(dim=-1, keepdim=True)

    num_chunk, bsz, chunk_size = rewards.shape
    n_steps = num_chunk * chunk_size
    kwargs.update(
        {
            "num_chunk": num_chunk,
            "batch_size": bsz,
            "chunk_size": chunk_size,
            "n_steps": n_steps,
        }
    )

    # Transpose(1, 2) -> [num-chunk, chunk-size, bsz]
    # Reshape -> [n_steps, bsz]
    # Rewards [n_steps, bsz]
    rewards = rewards.transpose(1, 2).reshape(n_steps, bsz)

    # Loss Mask (T steps) [bsz, n_steps]
    if loss_mask is not None:
        loss_mask = loss_mask.transpose(1, 2).reshape(n_steps, bsz)

    if valid_action_mask is not None:
        valid_action_mask = (
            valid_action_mask.transpose(1, 2)
            .reshape(n_steps, bsz)
            .to(device=rewards.device, dtype=torch.bool)
        )

    # Dones (T+1 steps) [num-chunk+1, bsz, chunk-size]
    flattened_dones_full = dones.transpose(1, 2).reshape(
        (num_chunk + 1) * chunk_size, bsz
    )
    dones = flattened_dones_full[-(n_steps + 1) :]

    if kwargs["adv_type"] == "gae":
        flattened_values_full = values.transpose(1, 2).reshape(
            (num_chunk + 1) * chunk_size, bsz
        )
        values = flattened_values_full[: n_steps + 1]

    kwargs.update(
        {
            "rewards": rewards,
            "dones": dones,
            "values": values,
            "loss_mask": loss_mask,
            "loss_mask_sum": loss_mask_sum,
            "valid_action_mask": valid_action_mask,
        }
    )

    return kwargs


def calculate_scores(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    **kwargs,
) -> dict:
    scores = torch.zeros(kwargs["batch_size"])
    for step in reversed(range(kwargs["n_steps"])):
        scores = scores * ~dones[step + 1]
        scores += rewards[step]
    scores = scores.reshape(-1, kwargs["group_size"])

    kwargs.update(
        {
            "rewards": scores,
            "dones": dones,
        }
    )

    return kwargs


def postprocess_embodied_advantages_outputs(
    advantages: torch.Tensor,
    num_chunk: int,
    chunk_size: int,
    returns: Optional[torch.Tensor] = None,
    **kwargs,
) -> dict:
    """
    Post-process results for Embodiment tasks; unflatten tensors.
    """
    res = {}

    advantages = advantages.reshape(num_chunk, chunk_size, -1).transpose(1, 2)
    res.update({"advantages": advantages})

    if returns is not None:
        returns = returns.reshape(num_chunk, chunk_size, -1).transpose(1, 2)
        res.update({"returns": returns})

    return res


def preprocess_reasoning_advantages_inputs(
    rewards: torch.Tensor,
    loss_mask: torch.Tensor,
    values: Optional[torch.Tensor] = None,
    logprob: Optional[torch.Tensor] = None,
    ref_logprob: Optional[torch.Tensor] = None,
    **kwargs,
) -> dict:
    # NOTE: to align with embodied inputs, we transpose loss mask and rewards when needed.

    bsz, seq_len = loss_mask.shape
    loss_mask = loss_mask.transpose(0, 1)  # [seq_len, bsz]

    assert rewards.ndim == 1, f"Unsupported reward shape {rewards.shape}"

    adv_type = kwargs["adv_type"].lower()
    if adv_type == "gae":
        expanded_rewards = torch.zeros(
            (seq_len, bsz), dtype=rewards.dtype, device=rewards.device
        )
        expanded_rewards[-1] = rewards  # only last token has reward
        kwargs.update({"rewards": expanded_rewards})

    elif adv_type == "grpo":
        grouped_rewards = rewards.reshape(-1, kwargs["group_size"]).contiguous()
        kwargs.update(
            {
                "rewards": grouped_rewards,
            }
        )

    elif adv_type == "reinpp":
        kwargs.update({"rewards": rewards.unsqueeze(0)})

    else:
        # "raw" and custom registered reasoning estimators receive 1D rewards [bsz].
        kwargs.update({"rewards": rewards})

    if values is not None:  # [bsz, seq_len]
        assert values.ndim == 2, f"Unsupported values shape {values.shape}"
        values = values.transpose(0, 1)  # [seq_len, bsz]
        # Pad values with zeros at the end for bootstrapping.
        values = torch.cat(
            [
                values,
                torch.zeros(
                    (1, values.shape[-1]), dtype=values.dtype, device=values.device
                ),
            ],
            dim=0,
        )  # [seq_len+1, bsz]

        kwargs.update({"values": values})

    if logprob is not None:
        logprob = logprob.transpose(0, 1)
        kwargs.update({"logprob": logprob})

    if ref_logprob is not None:
        ref_logprob = ref_logprob.transpose(0, 1)
        kwargs.update({"ref_logprob": ref_logprob})

    # Create done flags (episode ends at the last token)
    dones = torch.zeros(seq_len + 1, bsz, dtype=torch.bool, device=rewards.device)
    dones[-1] = True
    kwargs.update(
        {
            "dones": dones,
            "loss_mask": loss_mask,
        }
    )

    return kwargs


def postprocess_reasoning_advantages_outputs(
    advantages: torch.Tensor,
    returns: Optional[torch.Tensor] = None,
) -> dict:
    """
    Post-process results for Reasoning tasks; transpose tensors back.
    """

    # remember to call contiguous() to ensure correctness when being
    # transmitted through channels
    advantages = advantages.transpose(0, 1).contiguous()  # [bsz, seq_len]
    if returns is not None:
        returns = returns.transpose(0, 1).contiguous()  # [bsz, seq_len]

    return advantages, returns


def _to_device(value: Any, device: Optional[torch.device | str]) -> Any:
    if device is None or value is None:
        return value
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, list):
        return [row.to(device) if torch.is_tensor(row) else row for row in value]
    return value


def extract_extra_fields(
    batch: Mapping[str, Any],
    device: Optional[torch.device | str] = None,
) -> dict[str, Any]:
    """Extract ``extra:<name>`` metadata columns from a dynamic actor batch.

    Keys are returned without the ``extra:`` prefix so custom advantage
    estimators receive a namespaced dict that cannot collide with core kwargs.
    """
    return {
        key.removeprefix("extra:"): _to_device(value, device)
        for key, value in batch.items()
        if key.startswith("extra:")
    }


def build_dynamic_advantage_kwargs(
    batch: Mapping[str, Any],
    algorithm_cfg: Mapping[str, Any],
    *,
    task_type: str,
    device: Optional[torch.device | str] = None,
    kl_beta: float = 0.0,
    kl_penalty_type: Optional[str] = None,
    sequence_length: Optional[int] = None,
    normalize_advantages: Optional[bool] = None,
) -> dict[str, Any]:
    """Build ``calculate_adv_and_returns`` kwargs for dynamic multi-turn batches.

    Forwards core ``DynamicActorBatch`` fields, namespaced ``extra:*`` metadata
    (under ``extra_fields``), and ``algorithm_cfg`` so built-in and out-of-tree
    dynamic estimators receive a consistent contract across FSDP and Megatron.
    """
    logprob = batch.get("recomputed_logprobs")
    if logprob is None:
        logprob = batch.get("rollout_logprobs")

    kwargs: dict[str, Any] = {
        "task_type": task_type,
        "adv_type": algorithm_cfg["adv_type"],
        "rewards": _to_device(batch["rewards"], device),
        "loss_mask": _to_device(batch["response_mask"], device),
        "num_sequence": len(batch["response_mask"]),
        "group_size": algorithm_cfg["group_size"],
        "idx_to_traj": batch["idx_to_traj"],
        "gamma": algorithm_cfg.get("gamma", 1.0),
        "kl_beta": kl_beta,
        "kl_penalty_type": kl_penalty_type,
        "logprob": _to_device(logprob, device),
        "ref_logprob": _to_device(batch.get("ref_logprobs"), device),
        "use_reinpp_baseline": algorithm_cfg.get("use_reinpp_baseline", False),
        "extra_fields": extract_extra_fields(batch, device=device),
        "algorithm_cfg": algorithm_cfg,
    }
    if "advantage_mode" in algorithm_cfg:
        kwargs["advantage_mode"] = algorithm_cfg["advantage_mode"]
    if algorithm_cfg.get("grpo_normalize_std", None) is not None:
        kwargs["grpo_normalize_std"] = bool(algorithm_cfg["grpo_normalize_std"])
    if "gae_lambda" in algorithm_cfg:
        kwargs["gae_lambda"] = algorithm_cfg["gae_lambda"]
    if "prompt_lengths" in batch:
        kwargs["prompt_lengths"] = _to_device(batch["prompt_lengths"], device)
    if "is_end" in batch:
        kwargs["is_end"] = _to_device(batch["is_end"], device)
    if "values" in batch:
        kwargs["values"] = _to_device(batch["values"], device)
    if sequence_length is not None:
        kwargs["sequence_length"] = sequence_length
    if normalize_advantages is not None:
        kwargs["normalize_advantages"] = normalize_advantages
    return kwargs


def normalize_valid_action_mask(
    valid_action_mask: torch.Tensor,
    *,
    batch_size: int,
    chunk_count: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Validate and convert ``valid_action_mask`` to a bool ``[B, C]`` tensor."""
    action_mask = valid_action_mask.to(
        device=device if device is not None else valid_action_mask.device,
        dtype=torch.bool,
    )
    if action_mask.shape != (batch_size, chunk_count):
        raise ValueError(
            "valid_action_mask shape must match [bsz, num_action_chunks], "
            f"got {tuple(action_mask.shape)} vs {(batch_size, chunk_count)}."
        )
    return action_mask


def align_valid_action_mask(
    valid_action_mask: torch.Tensor,
    target_shape: tuple[int, ...] | torch.Size,
    *,
    device: torch.device | str | None = None,
    collapse_chunk: bool = False,
) -> torch.Tensor:
    """Align a ``[B, C]`` ``valid_action_mask`` to ``target_shape``.

    When ``collapse_chunk`` is True, collapses the chunk axis via ``any(dim=1)``
    and unsqueezes trailing singleton dimensions to match ``len(target_shape)``.
    Otherwise validates ``target_shape[:2]`` and unsqueezes trailing dimensions.
    """
    if valid_action_mask.ndim != 2 or valid_action_mask.shape[0] != int(
        target_shape[0]
    ):
        raise ValueError(
            "valid_action_mask shape must match [bsz, num_action_chunks], "
            f"got {tuple(valid_action_mask.shape)} for target {tuple(target_shape)}."
        )
    if collapse_chunk:
        mask = valid_action_mask.to(
            device=device if device is not None else valid_action_mask.device,
            dtype=torch.bool,
        ).any(dim=1)
    else:
        if len(target_shape) < 2:
            raise ValueError(
                "Non-collapsed valid_action_mask requires >=2D target shape, "
                f"got {tuple(target_shape)}."
            )
        mask = normalize_valid_action_mask(
            valid_action_mask,
            batch_size=int(target_shape[0]),
            chunk_count=int(target_shape[1]),
            device=device,
        )
    while mask.ndim < len(target_shape):
        mask = mask.unsqueeze(-1)
    return mask


def _intersect_chunk_loss_mask(
    loss_mask: Optional[torch.Tensor],
    action_mask: torch.Tensor,
    *,
    bsz: int,
    device: torch.device,
) -> torch.Tensor:
    """Intersect an optional chunk/action loss mask with ``action_mask.any(dim=1)``."""
    chunk_valid = action_mask.any(dim=1)
    if loss_mask is None:
        return chunk_valid
    base_mask = loss_mask.to(device=device, dtype=torch.bool)
    if base_mask.ndim == 2 and base_mask.shape == action_mask.shape:
        return (base_mask & action_mask).any(dim=1)
    return base_mask.reshape(bsz) & chunk_valid


def preprocess_loss_inputs(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    logprob_type: Optional[str] = None,
    single_action_dim: Optional[int] = None,
    loss_mask: Optional[torch.Tensor] = None,
    loss_mask_ratio: Optional[torch.Tensor] = None,
    valid_action_mask: Optional[torch.Tensor] = None,
    values: Optional[torch.Tensor] = None,
    prev_values: Optional[torch.Tensor] = None,
    returns: Optional[torch.Tensor] = None,
    reward_type: Optional[str] = None,
    versions: Optional[torch.Tensor] = None,
    logprob_mask: Optional[torch.Tensor] = None,
    **kwargs,
) -> dict:
    has_critic_loss_mask = False
    critic_loss_mask: Optional[torch.Tensor] = None
    if reward_type == "chunk_level":
        advantages = advantages.flatten()
        if loss_mask is not None:
            loss_mask = loss_mask.flatten()
        if loss_mask_ratio is not None:
            loss_mask_ratio = loss_mask_ratio.flatten()
        if values is not None:
            values = values.flatten()
        if prev_values is not None:
            prev_values = prev_values.flatten()
        if returns is not None:
            returns = returns.flatten()

    bsz = logprobs.shape[0]
    # A 3D logprobs tensor [bsz, num_action_chunks, action_dim] already carries
    # this batch's action width, which can vary across heterogeneous envs.
    action_dim = int(logprobs.shape[-1]) if logprobs.ndim == 3 else single_action_dim
    proximal_logprobs = kwargs.get("proximal_logprobs", None)
    rollout_logprobs = kwargs.get("rollout_logprobs", None)

    if logprob_type == "sequence_token_level":
        if logprobs.ndim != 2 or old_logprobs.shape != logprobs.shape:
            raise ValueError(
                "sequence_token_level expects matching [batch, token] logprobs, got "
                f"{tuple(logprobs.shape)} and {tuple(old_logprobs.shape)}"
            )
        if logprob_mask is None or logprob_mask.shape != logprobs.shape:
            mask_shape = None if logprob_mask is None else tuple(logprob_mask.shape)
            raise ValueError(
                "sequence_token_level requires logprob_mask with shape "
                f"{tuple(logprobs.shape)}, got {mask_shape}"
            )
        token_mask = logprob_mask.to(device=logprobs.device, dtype=torch.bool)
        advantages = advantages.unsqueeze(-1)
        if loss_mask is not None:
            loss_mask = loss_mask.unsqueeze(-1).to(dtype=torch.bool) & token_mask
        else:
            loss_mask = token_mask
        if loss_mask_ratio is not None:
            loss_mask_ratio = loss_mask_ratio.unsqueeze(-1)

    elif logprob_type == "token_level":
        # logprobs, old_logprobs: [bsz, num_action_chunks, action_dim] -> [bsz, num_action_chunks, action_dim]
        logprobs = logprobs.reshape(bsz, -1, action_dim)
        old_logprobs = old_logprobs.reshape(bsz, -1, action_dim)
        if proximal_logprobs is not None:
            proximal_logprobs = proximal_logprobs.reshape(bsz, -1, action_dim)
        if rollout_logprobs is not None:
            rollout_logprobs = rollout_logprobs.reshape(bsz, -1, action_dim)
        if versions is not None:
            versions = versions.reshape(bsz, -1, action_dim)
        if str(kwargs.get("loss_type", "")).lower() == "opd":
            assert advantages.shape == logprobs.shape, (
                f"OPD advantages shape {advantages.shape} must match "
                f"logprobs shape {logprobs.shape}."
            )
        else:
            advantages = advantages.unsqueeze(-1)
        if valid_action_mask is not None:
            action_mask = normalize_valid_action_mask(
                valid_action_mask,
                batch_size=bsz,
                chunk_count=logprobs.shape[1],
                device=logprobs.device,
            )
            if reward_type == "chunk_level":
                has_critic_loss_mask = True
                critic_loss_mask = _intersect_chunk_loss_mask(
                    loss_mask, action_mask, bsz=bsz, device=logprobs.device
                )
            aligned_mask = align_valid_action_mask(
                action_mask, logprobs.shape, device=logprobs.device
            )
            if loss_mask is None:
                loss_mask = aligned_mask
            else:
                base_mask = loss_mask.to(device=logprobs.device, dtype=torch.bool)
                while base_mask.ndim < 3:
                    base_mask = base_mask.unsqueeze(-1)
                loss_mask = base_mask & aligned_mask
        elif loss_mask is not None:
            loss_mask = loss_mask.unsqueeze(-1)
        if loss_mask_ratio is not None:
            loss_mask_ratio = loss_mask_ratio.unsqueeze(-1)

    elif logprob_type == "action_level":
        # logprobs, old_logprobs: [bsz, num_action_chunks, action_dim] -> [bsz, num_action_chunks]
        logprobs = logprobs.reshape(bsz, -1, action_dim).sum(dim=-1)
        old_logprobs = old_logprobs.reshape(bsz, -1, action_dim).sum(dim=-1)
        if proximal_logprobs is not None:
            proximal_logprobs = proximal_logprobs.reshape(bsz, -1, action_dim).sum(
                dim=-1
            )
        if rollout_logprobs is not None:
            rollout_logprobs = rollout_logprobs.reshape(bsz, -1, action_dim).sum(dim=-1)
        if versions is not None:
            versions = versions.reshape(bsz, -1, action_dim)[..., 0]
        if valid_action_mask is not None:
            action_mask = normalize_valid_action_mask(
                valid_action_mask,
                batch_size=bsz,
                chunk_count=logprobs.shape[1],
                device=logprobs.device,
            )
            if reward_type == "chunk_level":
                has_critic_loss_mask = True
                critic_loss_mask = _intersect_chunk_loss_mask(
                    loss_mask, action_mask, bsz=bsz, device=logprobs.device
                )
            if loss_mask is None:
                loss_mask = action_mask
            else:
                base_mask = loss_mask.to(device=logprobs.device, dtype=torch.bool)
                if base_mask.ndim == 1:
                    base_mask = base_mask.unsqueeze(-1)
                loss_mask = base_mask & action_mask

    elif logprob_type == "chunk_level":
        # logprobs, old_logprobs: [bsz, num_action_chunks, action_dim] -> [bsz]
        chunk_count = logprobs.reshape(bsz, -1, action_dim).shape[1]
        action_mask = (
            normalize_valid_action_mask(
                valid_action_mask,
                batch_size=bsz,
                chunk_count=chunk_count,
                device=logprobs.device,
            )
            if valid_action_mask is not None
            else None
        )

        def _sum_chunk_logprobs(tensor: torch.Tensor) -> torch.Tensor:
            reshaped = tensor.reshape(bsz, -1, action_dim)
            if action_mask is not None:
                reshaped = reshaped.masked_fill(~action_mask.unsqueeze(-1), 0.0)
            return reshaped.sum(dim=[1, 2])

        logprobs = _sum_chunk_logprobs(logprobs)
        old_logprobs = _sum_chunk_logprobs(old_logprobs)
        if proximal_logprobs is not None:
            proximal_logprobs = _sum_chunk_logprobs(proximal_logprobs)
        if rollout_logprobs is not None:
            rollout_logprobs = _sum_chunk_logprobs(rollout_logprobs)
        if versions is not None:
            versions = versions.reshape(bsz, -1, action_dim)[:, 0, 0]
        if action_mask is not None:
            loss_mask = _intersect_chunk_loss_mask(
                loss_mask, action_mask, bsz=bsz, device=logprobs.device
            )

    target_shape = logprobs.shape
    advantages = expand_to_target_dim(advantages, target_shape)
    loss_mask = expand_to_target_dim(loss_mask, target_shape)
    loss_mask_ratio = expand_to_target_dim(loss_mask_ratio, target_shape)
    values = expand_to_target_dim(values, target_shape)
    prev_values = expand_to_target_dim(prev_values, target_shape)
    returns = expand_to_target_dim(returns, target_shape)
    versions = expand_to_target_dim(versions, target_shape)

    kwargs.update(
        {
            "logprobs": logprobs,
            "old_logprobs": old_logprobs,
            "proximal_logprobs": proximal_logprobs,
            "rollout_logprobs": rollout_logprobs,
            "versions": versions,
            "advantages": advantages,
            "loss_mask": loss_mask,
            "loss_mask_ratio": loss_mask_ratio,
            "values": values,
            "prev_values": prev_values,
            "returns": returns,
        }
    )
    if has_critic_loss_mask:
        kwargs["critic_loss_mask"] = expand_to_target_dim(
            critic_loss_mask, target_shape
        )

    return kwargs


def postprocess_loss_metric(metrics_data: dict) -> dict:
    for k, v in metrics_data.items():
        if isinstance(v, torch.Tensor):
            metrics_data[k] = v.detach().item()
        elif isinstance(v, (float, int)):
            metrics_data[k] = v
    return metrics_data


def build_policy_loss_kwargs(
    *,
    task_type: str,
    algorithm_cfg: Mapping[str, Any],
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
    loss_agg_func: Optional[Callable[..., torch.Tensor]] = None,
    ref_logprobs: Optional[torch.Tensor] = None,
    rollout_logprobs: Optional[torch.Tensor] = None,
    clip_ratio_low: Optional[float] = None,
    clip_ratio_high: Optional[float] = None,
    clip_ratio_c: Optional[float] = None,
    importance_sampling_fix: Optional[bool] = None,
    importance_sampling_clip: Optional[float] = None,
    importance_sampling_mask_low: Optional[float] = None,
    importance_sampling_mask_high: Optional[float] = None,
    fast_path_zero_loss_mask: bool = True,
    **extra_kwargs: Any,
) -> dict[str, Any]:
    """Build shared ``policy_loss`` kwargs for FSDP, Megatron, and embodied actors.

    Resolves clipping, dual-clip (``clip_ratio_c``: ``None`` disables, finite
    ``> 1.0`` enables), log-ratio clamping, and importance-sampling options from
    ``algorithm_cfg`` uniformly across all actor workers and model types.
    """
    clip_ratio = algorithm_cfg.get("ratio_clip_eps", None)
    if clip_ratio_low is None:
        clip_ratio_low = algorithm_cfg.get("clip_ratio_low", None)
        if clip_ratio_low is None:
            clip_ratio_low = clip_ratio
    if clip_ratio_high is None:
        clip_ratio_high = algorithm_cfg.get("clip_ratio_high", None)
        if clip_ratio_high is None:
            clip_ratio_high = clip_ratio
    if clip_ratio_c is None:
        clip_ratio_c = algorithm_cfg.get("clip_ratio_c", None)
    clip_ratio_c = resolve_clip_ratio_c(clip_ratio_c)
    if importance_sampling_fix is None:
        importance_sampling_fix = bool(
            algorithm_cfg.get("importance_sampling_fix", False)
        )
    if importance_sampling_clip is None:
        importance_sampling_clip = algorithm_cfg.get("importance_sampling_clip", None)
    if importance_sampling_mask_low is None:
        importance_sampling_mask_low = algorithm_cfg.get(
            "importance_sampling_mask_low", None
        )
    if importance_sampling_mask_high is None:
        importance_sampling_mask_high = algorithm_cfg.get(
            "importance_sampling_mask_high", None
        )

    log_logprob_diagnostics = bool(
        extra_kwargs.pop(
            "log_logprob_diagnostics",
            algorithm_cfg.get("log_logprob_diagnostics", False),
        )
    )

    kwargs: dict[str, Any] = {
        **extra_kwargs,
        "task_type": task_type,
        "loss_type": algorithm_cfg["loss_type"],
        "logprobs": logprobs,
        "old_logprobs": old_logprobs,
        "advantages": advantages,
        "ref_logprobs": ref_logprobs,
        "rollout_logprobs": rollout_logprobs,
        "clip_ratio_c": clip_ratio_c,
        "clip_ratio_low": clip_ratio_low,
        "clip_ratio_high": clip_ratio_high,
        "loss_mask": loss_mask,
        "clip_log_ratio_min": algorithm_cfg.get("clip_log_ratio_min", None),
        "clip_log_ratio_max": algorithm_cfg.get("clip_log_ratio_max", None),
        "importance_sampling_fix": importance_sampling_fix,
        "importance_sampling_clip": importance_sampling_clip,
        "importance_sampling_mask_low": importance_sampling_mask_low,
        "importance_sampling_mask_high": importance_sampling_mask_high,
        "fast_path_zero_loss_mask": fast_path_zero_loss_mask,
        "log_logprob_diagnostics": log_logprob_diagnostics,
        "algorithm_cfg": algorithm_cfg,
    }
    if loss_agg_func is not None:
        kwargs["loss_agg_func"] = loss_agg_func
    return kwargs


def expand_to_target_dim(tensor, target_shape):
    if tensor is None:
        return None
    if tensor.shape != target_shape:
        while len(tensor.shape) < len(target_shape):
            tensor = tensor.unsqueeze(-1)
    return tensor


def safe_normalize(array, loss_mask):
    valid_array = array[loss_mask]
    if len(valid_array) > 0:
        mean = valid_array.mean()
        # Sample std is NaN for a single element, which happens when one env
        # contributes only one chunk. That sample is already at the mean.
        std = (
            valid_array.std()
            if valid_array.numel() > 1
            else torch.zeros((), device=valid_array.device, dtype=valid_array.dtype)
        )
        array = (array - mean) / (std + 1e-5)

    return array


def reshape_entropy(
    entropy: Optional[torch.Tensor],
    entropy_type: str,
    action_dim: int = 7,
    batch_size: int = 1,
) -> Optional[torch.Tensor]:
    """
    Reshape entropy based on the entropy type.If entropy is None, return None.
    If entropy_type is "action_level", reshape entropy to [batch_size, seq_len] by summing over action_dim.
    If entropy_type is "chunk_level", reshape entropy to [batch_size, seq_len]

    Args:
        entropy(Optional[torch.Tensor]): [B, seq_len * action_dim] or [B, seq_len] or None
        entropy_type(str): "action_level" or "chunk_level"
        action_dim(int): action dimension, default is 7

    Returns:
        entropy(Optional[torch.Tensor]): reshaped entropy or None
    """
    if entropy is not None:
        if entropy_type == "action_level":
            if entropy.ndim == 3:
                entropy = entropy.sum(dim=-1)
            else:
                entropy = entropy.reshape(batch_size, -1, action_dim).sum(dim=-1)
        elif entropy_type == "chunk_level":
            entropy = entropy.sum(dim=-1)
    return entropy


def compute_entropy_loss(
    entropy: Optional[torch.Tensor],
    entropy_type: str,
    loss_mask: Optional[torch.Tensor],
    action_dim: int = 7,
    batch_size: int = 1,
    valid_action_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Reshape entropy for ``entropy_type`` and average it over the valid entries.

    ``entropy`` and ``loss_mask`` need not agree on shape, and the scalar means
    something different depending on how they differ. A wider mask weights each
    sample by its number of valid steps: a per-sample [bsz, 1] entropy against a
    [bsz, num_action_chunks] mask averages over steps rather than over samples.
    A narrower mask is broadcast over the entries it covers, so those entries
    are averaged individually rather than summed.

    Args:
        entropy(Optional[torch.Tensor]): entropy as the model produced it. The
            parameter is optional because models that compute no entropy return
            None, which is an error here rather than a silent zero.
        entropy_type(str): the reshaping applied first. "action_level" sums over
            the action dimension and "chunk_level" over the last one; any other
            value, "token_level" included, leaves the entropy as it is.
        loss_mask(Optional[torch.Tensor]): valid-entry mask, or None to average all.
        action_dim(int): action dimension, default is 7.
        batch_size(int): batch size used to reshape action-level entropy.
        valid_action_mask(Optional[torch.Tensor]): executed-action mask of shape
            ``[bsz, num_action_chunks]``; applied whenever ``entropy`` has a
            matching chunk axis.

    Returns:
        torch.Tensor: scalar mean entropy over the valid entries.

    Raises:
        ValueError: if ``entropy`` is None.
    """
    if entropy is None:
        raise ValueError(
            "The model returned entropy=None, so it has no entropy to regularize. "
            "Set algorithm.entropy_bonus to 0 for this model."
        )

    if (
        valid_action_mask is not None
        and entropy_type == "chunk_level"
        and entropy.ndim == 2
        and valid_action_mask.ndim == 2
        and valid_action_mask.shape[0] == entropy.shape[0]
    ):
        raw_action_mask = normalize_valid_action_mask(
            valid_action_mask,
            batch_size=entropy.shape[0],
            chunk_count=valid_action_mask.shape[1],
            device=entropy.device,
        )
        if entropy.shape[1] == raw_action_mask.shape[1] * action_dim:
            entropy = entropy.masked_fill(
                ~raw_action_mask.repeat_interleave(action_dim, dim=1), 0.0
            )
        elif entropy.shape == raw_action_mask.shape:
            entropy = entropy.masked_fill(~raw_action_mask, 0.0)

    entropy = reshape_entropy(
        entropy,
        entropy_type=entropy_type,
        action_dim=action_dim,
        batch_size=batch_size,
    )

    def _align_entropy_mask(
        target: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask_bool = mask.to(device=target.device, dtype=torch.bool)
        if (
            entropy_type == "token_level"
            and target.ndim == 2
            and mask_bool.ndim == 2
            and action_dim > 1
            and mask_bool.shape[0] == target.shape[0]
            and mask_bool.shape[1] > 1
            and mask_bool.shape[1] * action_dim == target.shape[1]
        ):
            mask_bool = mask_bool.repeat_interleave(action_dim, dim=1)
        while target.dim() < mask_bool.dim():
            target = target.unsqueeze(-1)
        while mask_bool.dim() < target.dim():
            mask_bool = mask_bool.unsqueeze(-1)
        if mask_bool.shape != target.shape:
            broadcast_shape = torch.broadcast_shapes(mask_bool.shape, target.shape)
            mask_bool = mask_bool.expand(broadcast_shape)
            target = target.expand(broadcast_shape)
        return target, mask_bool

    action_mask: Optional[torch.Tensor] = None
    if (
        valid_action_mask is not None
        and valid_action_mask.ndim == 2
        and valid_action_mask.shape[0] == entropy.shape[0]
    ):
        if entropy.ndim == 1 or (entropy.ndim == 2 and entropy.shape[1] == 1):
            action_mask = align_valid_action_mask(
                valid_action_mask,
                entropy.shape,
                device=entropy.device,
                collapse_chunk=True,
            )
        elif entropy.ndim >= 2 and valid_action_mask.shape == entropy.shape[:2]:
            action_mask = align_valid_action_mask(
                valid_action_mask, entropy.shape, device=entropy.device
            )
        elif (
            entropy_type == "token_level"
            and entropy.ndim == 2
            and action_dim > 1
            and valid_action_mask.shape[1] * action_dim == entropy.shape[1]
        ):
            action_mask = normalize_valid_action_mask(
                valid_action_mask,
                batch_size=entropy.shape[0],
                chunk_count=valid_action_mask.shape[1],
                device=entropy.device,
            ).repeat_interleave(action_dim, dim=1)

    effective_mask: Optional[torch.Tensor] = None
    for candidate in (loss_mask, action_mask):
        if candidate is None:
            continue
        entropy, aligned = _align_entropy_mask(entropy, candidate)
        if effective_mask is None:
            effective_mask = aligned
        else:
            if effective_mask.shape != aligned.shape:
                broadcast_shape = torch.broadcast_shapes(
                    effective_mask.shape, aligned.shape
                )
                effective_mask = effective_mask.expand(broadcast_shape)
                aligned = aligned.expand(broadcast_shape)
                entropy = entropy.expand(broadcast_shape)
            effective_mask = effective_mask & aligned

    return masked_mean(entropy, mask=effective_mask)
