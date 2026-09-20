"""Framework-neutral epistemic uncertainty primitives for UG-TTT migration.

These functions intentionally accept tensors rather than mLoRA objects.  This
keeps the NanoDiscover migration independent of the historical mLoRA runtime:
the future ensemble scorer only needs to produce either per-member generated-
token log probabilities with shape ``(K, T)`` or full-vocabulary member log
probabilities with shape ``(K, T, V)``.
"""
from __future__ import annotations

import math


def top_fraction_mean(values, top_fraction: float = 0.07):
    """Return the mean of the largest ``top_fraction`` values."""

    if not 0.0 < float(top_fraction) <= 1.0:
        raise ValueError("top_fraction must be in (0, 1]")
    if values.numel() == 0:
        raise ValueError("uncertainty values must be non-empty")
    count = max(1, int(values.numel() * float(top_fraction)))
    if count >= values.numel():
        return values.mean()
    return values.topk(count).values.mean()


def generated_token_rmi(member_logprobs, top_fraction: float | None = None):
    """Compute the generated-token Jensen gap from ``(K, T)`` logprobs."""

    if member_logprobs.ndim != 2 or member_logprobs.shape[0] < 1 or member_logprobs.shape[1] < 1:
        raise ValueError("member_logprobs must have shape (K, T) with K,T >= 1")
    member_count = int(member_logprobs.shape[0])
    log_mixture = member_logprobs.logsumexp(dim=0) - math.log(member_count)
    per_token = log_mixture - member_logprobs.mean(dim=0)
    return top_fraction_mean(per_token, top_fraction) if top_fraction is not None else per_token.mean()


def full_vocabulary_true_mi(member_logprobs, top_fraction: float | None = 0.07):
    """Compute Bayesian predictive MI from full ``(K, T, V)`` logprobs.

    For each token position this returns

    ``H[mean_k p_k] - mean_k H[p_k]``.

    The implementation renormalizes the supplied log probabilities along the
    vocabulary dimension, making the contract robust to unnormalized logits
    that were converted with an arbitrary additive offset.
    """

    if member_logprobs.ndim != 3:
        raise ValueError("member_logprobs must have shape (K, T, V)")
    if min(member_logprobs.shape) < 1:
        raise ValueError("member_logprobs dimensions must be non-empty")
    normalized = member_logprobs.log_softmax(dim=-1)
    member_count = int(normalized.shape[0])
    log_mixture = normalized.logsumexp(dim=0) - math.log(member_count)
    mixture_probs = log_mixture.exp()
    mixture_entropy = -(mixture_probs * log_mixture).sum(dim=-1)
    member_probs = normalized.exp()
    mean_member_entropy = -(member_probs * normalized).sum(dim=-1).mean(dim=0)
    per_token_mi = (mixture_entropy - mean_member_entropy).clamp_min(0.0)
    aggregate = top_fraction_mean(per_token_mi, top_fraction) if top_fraction is not None else per_token_mi.mean()
    return aggregate, per_token_mi


def member_disagreement_metrics(member_logprobs) -> dict[str, float]:
    """Return auditable non-degeneracy metrics for a ``(K, T)`` score matrix."""

    if member_logprobs.ndim != 2:
        raise ValueError("member_logprobs must have shape (K, T)")
    per_member_mean = member_logprobs.mean(dim=1)
    per_token_variance = member_logprobs.var(dim=0, unbiased=False)
    return {
        "member_logprob_spread": float(per_member_mean.std(unbiased=False).detach().cpu()),
        "member_logprob_range": float((per_member_mean.max() - per_member_mean.min()).detach().cpu()),
        "max_token_disagreement": float(per_token_variance.max().detach().cpu()),
        "mean_token_disagreement": float(per_token_variance.mean().detach().cpu()),
    }
