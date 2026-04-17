"""
Round-to-Nearest (RTN) baseline — simplest possible quantization.

Per output-channel symmetric quantization:
    scale_c = max(|W[c, :]|) / (2^(bits-1) - 1)
    Q[c, :] = round(W[c, :] / scale_c) * scale_c

No calibration data required.
"""

import torch
import torch.nn as nn


def quantize_weight_rtn(W: torch.Tensor, bits: int = 4, sym: bool = True) -> torch.Tensor:
    """
    Quantize a single weight matrix with per-output-channel RTN.

    Args:
        W:    weight tensor [out_features, in_features]
        bits: target bit-width
        sym:  symmetric (signed) quantization

    Returns:
        Quantized weight tensor, same shape and dtype as W.
    """
    W_float = W.float()
    n_levels = 2 ** (bits - 1) - 1 if sym else 2 ** bits - 1

    if sym:
        # Per-channel max absolute value
        scale = W_float.abs().max(dim=1, keepdim=True).values.clamp(min=1e-8)
        scale = scale / n_levels
        Q = torch.clamp(torch.round(W_float / scale), -n_levels, n_levels) * scale
    else:
        w_min = W_float.min(dim=1, keepdim=True).values
        w_max = W_float.max(dim=1, keepdim=True).values
        scale = (w_max - w_min).clamp(min=1e-8) / (2 ** bits - 1)
        Q = torch.clamp(torch.round((W_float - w_min) / scale), 0, 2 ** bits - 1)
        Q = Q * scale + w_min

    return Q.to(W.dtype)


def rtn_quantize(model: nn.Module, bits: int = 4, sym: bool = True) -> nn.Module:
    """
    Apply RTN quantization to all linear layers in-place.

    Args:
        model: HuggingFace / PyTorch model
        bits:  target bit-width (e.g., 4, 3, 2)
        sym:   symmetric quantization

    Returns:
        The same model with quantized weights.
    """
    n_quantized = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            module.weight.data = quantize_weight_rtn(module.weight.data, bits, sym)
            n_quantized += 1

    return model
