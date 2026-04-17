"""
Importance functions for TQMSH quantization.

Two approaches:
1. Activation Hessian diagonal: 2*E[x²] per input channel — GPTQ-aligned, fast
2. Fisher diagonal: E[(dL/dw)²] — gradient-based, 1 backward pass per batch
"""

import torch
import torch.nn as nn
from typing import Dict
from tqdm import tqdm


@torch.no_grad()
def compute_activation_hessian(
    model: nn.Module,
    calibration_loader,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    """
    Compute activation-based Hessian diagonal: 2 * E[x²] per input feature.

    For a linear layer y = Wx, the block-diagonal Hessian of the squared output
    error w.r.t. W is 2 * E[x x^T]. Its diagonal is 2 * E[x_i²].

    This is the importance metric used by GPTQ and is the most reliable
    signal for weight sensitivity in transformer layers.

    Returns:
        Dict mapping "{module_name}.weight" -> importance Tensor of shape
        matching the weight (out_features, in_features), where each row
        shares the same per-input-channel sensitivity.
    """
    model.eval()
    accum: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    handles = []

    def make_hook(name: str):
        def hook(module, inp, _out):
            x = inp[0].detach().float()
            # x may be [batch, seq, in] or [batch, in]
            if x.dim() == 3:
                x = x.reshape(-1, x.shape[-1])
            sq = (x ** 2).sum(0)  # [in_features]
            if name not in accum:
                accum[name] = torch.zeros_like(sq)
                counts[name] = 0
            accum[name] += sq
            counts[name] += x.shape[0]
        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(make_hook(name)))

    for batch in tqdm(calibration_loader, desc="Activation Hessian"):
        input_ids = batch["input_ids"].to(device)
        attn = batch.get("attention_mask")
        if attn is not None:
            attn = attn.to(device)
        model(input_ids=input_ids, attention_mask=attn)

    for h in handles:
        h.remove()

    importance: Dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name in accum:
            diag = 2.0 * accum[name] / max(counts[name], 1)  # [in_features]
            # Broadcast to [out_features, in_features]
            importance[f"{name}.weight"] = diag.unsqueeze(0).expand(
                module.weight.shape
            ).clone()

    return importance


def compute_fisher_diagonal(
    model: nn.Module,
    calibration_loader,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    """
    Compute Fisher information diagonal: E[(dL/dw)²].

    Captures both the curvature and the gradient signal, but requires
    backward passes. Complements the activation Hessian.

    Returns:
        Dict mapping parameter name -> importance Tensor (same shape as weight).
    """
    model.eval()
    fisher: Dict[str, torch.Tensor] = {}
    n_batches = 0

    for name, p in model.named_parameters():
        if "weight" in name and p.requires_grad:
            fisher[name] = torch.zeros_like(p.data)

    for batch in tqdm(calibration_loader, desc="Fisher diagonal"):
        input_ids = batch["input_ids"].to(device)
        attn = batch.get("attention_mask")
        if attn is not None:
            attn = attn.to(device)

        model.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attn, labels=input_ids)
        outputs.loss.backward()

        for name, p in model.named_parameters():
            if name in fisher and p.grad is not None:
                fisher[name] += p.grad.detach() ** 2

        n_batches += 1

    for name in fisher:
        fisher[name] /= max(n_batches, 1)

    return fisher


def combine_importance(
    activation_hessian: Dict[str, torch.Tensor],
    fisher: Dict[str, torch.Tensor],
    alpha: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """
    Combine activation Hessian and Fisher diagonal into a single score.

    Combined score = alpha * norm(activation_hessian) + (1-alpha) * norm(fisher)

    Args:
        alpha: weight for activation Hessian (0 = Fisher only, 1 = activation only)
    """
    combined: Dict[str, torch.Tensor] = {}
    all_keys = set(activation_hessian) | set(fisher)

    for key in all_keys:
        if key in activation_hessian and key in fisher:
            ah = activation_hessian[key].float()
            fi = fisher[key].float()
            # Normalize each to [0, 1] before combining
            ah_norm = ah / (ah.max().clamp(min=1e-8))
            fi_norm = fi / (fi.max().clamp(min=1e-8))
            combined[key] = alpha * ah_norm + (1.0 - alpha) * fi_norm
        elif key in activation_hessian:
            ah = activation_hessian[key].float()
            combined[key] = ah / ah.max().clamp(min=1e-8)
        else:
            fi = fisher[key].float()
            combined[key] = fi / fi.max().clamp(min=1e-8)

    return combined
