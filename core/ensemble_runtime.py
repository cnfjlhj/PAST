"""Runtime-neutral UG-TTT ensemble routing contracts.

This module contains the pieces that must be identical whether NanoDiscover
eventually executes ensemble members sequentially or through vLLM multi-LoRA.
Keeping routing and reward composition pure makes them independently auditable
before the expensive four-NPU integration gate.
"""
from __future__ import annotations

import math


SUPPORTED_UNCERTAINTY_METRICS = frozenset(
    {"true_mi", "rmi", "variance", "predictive_entropy"}
)


def rollout_member_assignments(*, epoch: int, group_size: int, member_count: int) -> list[int]:
    """Return the historical UG-TTT round-robin adapter assignment.

    This intentionally mirrors ``mlora_train.py``:

    ``(epoch * group_size + rollout_index) % member_count``.

    Including the epoch offset matters when ``group_size`` is not divisible by
    ``member_count``: the member receiving the extra rollout rotates across
    epochs instead of being permanently biased toward member zero.
    """

    epoch = int(epoch)
    group_size = int(group_size)
    member_count = int(member_count)
    if epoch < 0:
        raise ValueError("epoch must be non-negative")
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if member_count < 2:
        raise ValueError("UG-TTT ensemble requires at least two members")
    return [(epoch * group_size + index) % member_count for index in range(group_size)]


def compose_exploration_reward(*, task_reward: float, uncertainty: float, rmi_coef: float) -> float:
    """Return the reporting-only execution-plus-uncertainty reward.

    Historical UG-TTT logs ``R_exec + gamma * RMI`` as ``reward_total``, but
    its optimizer does *not* feed this raw scalar through the advantage
    estimator.  Training first computes advantages from execution reward only
    and then injects a centered, normalized RMI term in advantage space.  Keep
    this helper for audit/reporting and use :func:`apply_rmi_advantage_bonus`
    for the optimizer path.
    """

    rmi_coef = float(rmi_coef)
    if rmi_coef < 0.0:
        raise ValueError("rmi_coef must be non-negative")
    return float(task_reward) + rmi_coef * float(uncertainty)


def apply_rmi_advantage_bonus(
    base_advantages: list[float],
    rmi_values: list[float],
    *,
    rmi_coef: float,
    beta: float,
    beta_ref: float = 2.0,
    gamma_max_ratio: float = 10.0,
) -> tuple[list[float], dict[str, float]]:
    """Apply the historical UG-TTT RMI bonus in advantage space.

    This mirrors ``ug_ttt/rl/mlora_train.py``: beta is estimated from
    execution rewards, RMI is centered within the rollout group, normalized by
    the sample standard deviation, clipped to ``[-3, 3]``, scaled by the mean
    absolute execution advantage, and only then added to the advantages.
    Non-finite RMI values are neutralized to zero before centering.
    """

    if len(base_advantages) != len(rmi_values):
        raise ValueError("base advantages and RMI values must have equal length")
    if not base_advantages:
        return [], {"ug_ttt/gamma_eff": 0.0, "ug_ttt/advantage_scale": 0.0}
    rmi_coef = float(rmi_coef)
    beta = float(beta)
    beta_ref = float(beta_ref)
    gamma_max_ratio = float(gamma_max_ratio)
    if rmi_coef < 0.0:
        raise ValueError("rmi_coef must be non-negative")
    if beta < 0.0:
        raise ValueError("beta must be non-negative")
    if beta_ref <= 0.0:
        raise ValueError("beta_ref must be positive")
    if gamma_max_ratio <= 0.0:
        raise ValueError("gamma_max_ratio must be positive")

    clean_rmi = [float(value) if math.isfinite(float(value)) else 0.0 for value in rmi_values]
    mean_rmi = sum(clean_rmi) / len(clean_rmi)
    centered = [value - mean_rmi for value in clean_rmi]
    if len(centered) > 1:
        variance = sum(value * value for value in centered) / (len(centered) - 1)
        rmi_std = math.sqrt(max(variance, 0.0))
    else:
        rmi_std = 0.0
    normalized = (
        [max(-3.0, min(3.0, value / rmi_std)) for value in centered]
        if rmi_std > 1e-8
        else [max(-3.0, min(3.0, value)) for value in centered]
    )
    advantage_scale = max(
        sum(abs(float(value)) for value in base_advantages) / len(base_advantages),
        1e-8,
    )
    gamma_eff = rmi_coef * min(beta / beta_ref, gamma_max_ratio)
    augmented = [
        float(advantage) + gamma_eff * advantage_scale * rmi
        for advantage, rmi in zip(base_advantages, normalized, strict=True)
    ]
    return augmented, {
        "ug_ttt/gamma_eff": float(gamma_eff),
        "ug_ttt/advantage_scale": float(advantage_scale),
        "ug_ttt/rmi_group_mean": float(mean_rmi),
        "ug_ttt/rmi_group_std": float(rmi_std),
    }


def select_trainable_member_logprobs(
    member_logprobs: list[list[float]], *, mask: list[float]
) -> list[list[float]]:
    """Select completion/action positions from an auditable ``K × T_all`` matrix."""

    if len(member_logprobs) < 2:
        raise ValueError("UG-TTT uncertainty requires at least two scored members")
    token_count = len(mask)
    if token_count < 1:
        raise ValueError("uncertainty mask must be non-empty")
    if any(len(scores) != token_count for scores in member_logprobs):
        raise ValueError("every member score vector must align with the token mask")
    selected = [
        [float(score) for score, keep in zip(scores, mask, strict=True) if float(keep) > 0.0]
        for scores in member_logprobs
    ]
    selected_lengths = {len(scores) for scores in selected}
    if selected_lengths == {0}:
        raise ValueError("uncertainty mask selects no trainable completion tokens")
    if len(selected_lengths) != 1:
        raise RuntimeError("member score selection produced inconsistent token counts")
    return selected


def apply_generated_token_rmi_bonus(
    rollout,
    *,
    member_logprobs: list[list[float]],
    rmi_coef: float,
    top_fraction: float | None = 0.07,
) -> dict[str, float]:
    """Score and annotate one rollout without changing execution reward.

    ``member_logprobs`` must score every next-token position in
    ``prompt + completion`` under every ensemble member. Prompt positions and
    zero-masked forced tokens are excluded using the same alignment as
    :func:`core.trainer.build_loss_sample`.

    The reporting-only ``augmented_reward`` is retained for comparison with
    historical logs.  The optimizer must consume ``generated_token_rmi`` via
    :func:`apply_rmi_advantage_bonus`; mutating ``rollout.reward`` here would
    incorrectly apply raw RMI before beta estimation.

    The operation is deliberately non-idempotent so a resumed pipeline cannot
    silently overwrite uncertainty provenance.
    """

    if "ug_ttt/base_task_reward" in rollout.result_payload:
        raise RuntimeError("UG-TTT uncertainty bonus was already applied to this rollout")
    prompt_len = len(rollout.prompt_token_ids)
    completion_len = len(rollout.completion_token_ids)
    if completion_len <= 0:
        raise ValueError("UG-TTT uncertainty requires a non-empty completion")
    if len(rollout.completion_mask) != completion_len:
        raise ValueError("completion_mask must align with completion_token_ids")
    next_token_mask = ([0.0] * prompt_len + list(rollout.completion_mask))[1:]
    selected = select_trainable_member_logprobs(member_logprobs, mask=next_token_mask)

    import torch

    from core.uncertainty import generated_token_rmi, member_disagreement_metrics

    score_tensor = torch.tensor(selected, dtype=torch.float32)
    rmi = float(generated_token_rmi(score_tensor, top_fraction=top_fraction).detach().cpu())
    base_reward = float(rollout.reward)
    augmented_reward = compose_exploration_reward(
        task_reward=base_reward,
        uncertainty=rmi,
        rmi_coef=rmi_coef,
    )
    disagreement = member_disagreement_metrics(score_tensor)
    metrics = {
        "ug_ttt/base_task_reward": base_reward,
        "ug_ttt/generated_token_rmi": rmi,
        "ug_ttt/rmi_coef": float(rmi_coef),
        "ug_ttt/augmented_reward": augmented_reward,
        "ug_ttt/scored_members": float(len(selected)),
        "ug_ttt/scored_completion_tokens": float(len(selected[0])),
        **{f"ug_ttt/{key}": float(value) for key, value in disagreement.items()},
    }
    rollout.result_payload.update(metrics)
    return metrics
