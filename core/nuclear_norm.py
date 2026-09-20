"""Tensor-level nuclear-norm diversity primitive for NanoDiscover UG-TTT.

The historical implementation extracts mLoRA internals directly.  This module
instead accepts a mapping from layer name to a list of ordinary PEFT LoRA-A
tensors, so no Tinker or mLoRA runtime dependency is reintroduced.
"""
from __future__ import annotations

import math


def nuclear_norm_diversity_loss(layer_member_lora_a, *, use_fro_norm: bool = False):
    """Return ``(loss, mean_nuclear_norm, mean_frobenius_norm)``.

    ``layer_member_lora_a`` maps a stable layer name to one LoRA-A tensor per
    ensemble member.  All layers must contain the same positive member count;
    malformed or partial cohorts fail closed rather than silently disappearing
    from the regularizer.
    """

    import torch

    if not layer_member_lora_a:
        raise ValueError("at least one LoRA-A layer is required")
    member_counts = {len(items) for items in layer_member_lora_a.values()}
    if len(member_counts) != 1 or next(iter(member_counts)) < 2:
        raise ValueError("every layer must contain the same K >= 2 ensemble members")

    losses = []
    nuclear_values = []
    frobenius_values = []
    for layer_name, tensors in layer_member_lora_a.items():
        if not tensors:
            raise ValueError(f"layer {layer_name} has no member tensors")
        shapes = {tuple(tensor.shape) for tensor in tensors}
        if len(shapes) != 1:
            raise ValueError(f"layer {layer_name} has inconsistent LoRA-A shapes: {sorted(shapes)}")
        stacked = torch.cat(tensors, dim=0).float()
        nuclear = torch.linalg.matrix_norm(stacked, ord="nuc")
        frobenius = torch.linalg.matrix_norm(stacked, ord="fro")
        if use_fro_norm:
            loss = -nuclear / (frobenius.detach() + 1e-8) * math.sqrt(max(stacked.shape))
        else:
            loss = -nuclear
        losses.append(loss)
        nuclear_values.append(nuclear.detach())
        frobenius_values.append(frobenius.detach())

    total = torch.stack(losses).mean()
    mean_nuclear = float(torch.stack(nuclear_values).mean().cpu())
    mean_frobenius = float(torch.stack(frobenius_values).mean().cpu())
    return total, mean_nuclear, mean_frobenius
