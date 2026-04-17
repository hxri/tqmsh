"""
AWQ baseline — Activation-Aware Weight Quantization.

Reference: Lin et al., "AWQ: Activation-aware Weight Quantization for LLM
Compression and Acceleration", MLSys 2024.

Key idea: scale the weights by the inverse of the per-channel activation
magnitude before RTN quantization. This reduces the effective quantization
error on important (high-activation) channels.

    scale_c = activation_stat_c ^ alpha
    Q = round(W / scale_c) * scale_c

where activation_stat_c = mean absolute activation for input channel c.

We do NOT implement the inter-layer scale absorption (which requires modifying
the adjacent LayerNorm/Linear). Instead we apply the scaling locally and store
the rescaled weights — this is sufficient for perplexity comparison.
"""

import logging
from typing import Dict

import torch
import torch.nn as nn
from tqdm import tqdm

from .rtn import quantize_weight_rtn

logger = logging.getLogger(__name__)


def _collect_activation_stats(
    model: nn.Module,
    calibration_loader,
    device: str,
) -> Dict[str, torch.Tensor]:
    """
    Collect per-input-channel mean absolute activation for each linear layer.

    Returns dict mapping layer name -> [in_features] tensor.
    """
    stats: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    handles = []

    def make_hook(name: str):
        @torch.no_grad()
        def hook(_module, inp, _out):
            x = inp[0].detach().float()
            if x.dim() == 3:
                x = x.reshape(-1, x.shape[-1])
            act_mean = x.abs().mean(0)  # [in_features]
            if name not in stats:
                stats[name] = torch.zeros_like(act_mean)
                counts[name] = 0
            stats[name] += act_mean
            counts[name] += 1
        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(make_hook(name)))

    model.eval()
    with torch.no_grad():
        for batch in tqdm(calibration_loader, desc="AWQ: collecting activations"):
            input_ids = batch["input_ids"].to(device)
            attn = batch.get("attention_mask")
            if attn is not None:
                attn = attn.to(device)
            model(input_ids=input_ids, attention_mask=attn)

    for h in handles:
        h.remove()

    return {name: stats[name] / max(counts[name], 1) for name in stats}


def _quantize_weight_awq(
    W: torch.Tensor,
    activation_stats: torch.Tensor,
    bits: int = 4,
    alpha: float = 0.5,
    sym: bool = True,
) -> torch.Tensor:
    """
    AWQ quantization for a single weight matrix.

    Args:
        W:                [out_features, in_features]
        activation_stats: [in_features] per-channel activation magnitude
        bits:             target bit-width
        alpha:            scaling exponent (0 = no scaling, 1 = full activation scaling)
        sym:              symmetric quantization

    Returns:
        Quantized weight tensor.
    """
    W_float = W.float()

    # Scale: per-input-channel, broadcast to [1, in_features]
    act_clamped = activation_stats.float().clamp(min=1e-8)
    scale = act_clamped.pow(alpha).unsqueeze(0)  # [1, in_features]

    # Scale the weights (important channels get smaller weights -> finer quantization)
    W_scaled = W_float / scale

    # RTN quantize the scaled weights
    Q_scaled = quantize_weight_rtn(W_scaled, bits=bits, sym=sym).float()

    # Rescale back (so the model output is approximately correct)
    Q = Q_scaled * scale

    return Q.to(W.dtype)


def awq_quantize(
    model: nn.Module,
    calibration_loader,
    bits: int = 4,
    alpha: float = 0.5,
    sym: bool = True,
    device: str = "cuda",
) -> nn.Module:
    """
    Apply AWQ quantization to all linear layers.

    Args:
        model:             PyTorch / HuggingFace model
        calibration_loader: DataLoader yielding {"input_ids": ..., "attention_mask": ...}
        bits:              target bit-width
        alpha:             activation scaling exponent (default 0.5)
        sym:               symmetric quantization
        device:            compute device

    Returns:
        The same model with quantized weights.
    """
    activation_stats = _collect_activation_stats(model, calibration_loader, device)

    for name, module in tqdm(model.named_modules(), desc="AWQ: quantizing layers"):
        if not isinstance(module, nn.Linear):
            continue
        if name not in activation_stats:
            logger.warning("AWQ: no activation stats for %s, falling back to RTN", name)
            module.weight.data = quantize_weight_rtn(module.weight.data, bits, sym)
            continue

        W = module.weight.data
        act = activation_stats[name].to(W.device)
        Q = _quantize_weight_awq(W, act, bits=bits, alpha=alpha, sym=sym)
        module.weight.data = Q.to(module.weight.dtype)

    return model
