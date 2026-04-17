"""
GPTQ baseline — second-order, Hessian-weighted quantization.

Reference: Frantar et al., "GPTQ: Accurate Post-Training Quantization for
Generative Pre-trained Transformers", ICLR 2023.

Algorithm per linear layer:
  1. Collect input activations X on calibration data
  2. Hessian H = 2 * X^T X  (block-diagonal approximation)
  3. Dampen: H += λ * diag(H).mean() * I
  4. Cholesky decomposition of H for stability
  5. Quantize columns left-to-right in blocks of size `block_size`:
       q = quant(w)
       error = (w - q) / H_inv[c, c]
       W[c+1:] -= error * H_inv[c, c+1:]
"""

import logging
from typing import Dict, Optional

import torch
import torch.nn as nn
from tqdm import tqdm

logger = logging.getLogger(__name__)


def _collect_hessians(
    model: nn.Module,
    calibration_loader,
    device: str,
) -> Dict[str, torch.Tensor]:
    """
    Collect per-layer Hessians H = 2 * E[X^T X] from calibration data.

    Returns dict mapping layer name -> H tensor [in_features, in_features].
    """
    hessians: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    handles = []

    def make_hook(name: str):
        @torch.no_grad()
        def hook(_module, inp, _out):
            x = inp[0].detach().float()
            if x.dim() == 3:
                x = x.reshape(-1, x.shape[-1])  # [tokens, in]
            n = x.shape[0]
            if name not in hessians:
                in_f = x.shape[1]
                hessians[name] = torch.zeros(in_f, in_f, device=device)
                counts[name] = 0
            hessians[name] += 2.0 * (x.T @ x)
            counts[name] += n
        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(make_hook(name)))

    model.eval()
    with torch.no_grad():
        for batch in tqdm(calibration_loader, desc="GPTQ: collecting Hessians"):
            input_ids = batch["input_ids"].to(device)
            attn = batch.get("attention_mask")
            if attn is not None:
                attn = attn.to(device)
            model(input_ids=input_ids, attention_mask=attn)

    for h in handles:
        h.remove()

    # Normalize by number of tokens
    for name in hessians:
        hessians[name] /= max(counts[name], 1)

    return hessians


def _quantize_weight_gptq(
    W: torch.Tensor,
    H: torch.Tensor,
    bits: int = 4,
    block_size: int = 128,
    damp_percent: float = 0.01,
    sym: bool = True,
) -> torch.Tensor:
    """
    GPTQ column-wise quantization for one linear layer.

    Args:
        W:          [out_features, in_features] float weight matrix
        H:          [in_features, in_features] Hessian
        bits:       target bit-width
        block_size: number of columns processed together
        damp_percent: dampening factor as fraction of mean diagonal

    Returns:
        Quantized weight tensor.
    """
    W = W.float().clone()
    n_out, n_in = W.shape
    n_levels = 2 ** (bits - 1) - 1 if sym else 2 ** bits - 1

    # Dampening
    diag_mean = H.diag().mean()
    H = H + damp_percent * diag_mean * torch.eye(n_in, device=H.device)

    # Cholesky for stable inversion
    try:
        H_inv = torch.linalg.inv(H)
    except torch.linalg.LinAlgError:
        logger.warning("GPTQ: Hessian inversion failed, falling back to pseudo-inverse")
        H_inv = torch.linalg.pinv(H)

    Q = torch.zeros_like(W)

    for col_start in range(0, n_in, block_size):
        col_end = min(col_start + block_size, n_in)

        for c in range(col_start, col_end):
            w_col = W[:, c]  # [out]
            h_cc = H_inv[c, c].clamp(min=1e-8)

            # Per-column scale (symmetric)
            if sym:
                scale = w_col.abs().max().clamp(min=1e-8) / n_levels
                q_col = torch.clamp(torch.round(w_col / scale), -n_levels, n_levels) * scale
            else:
                w_min = w_col.min()
                w_max = w_col.max()
                scale = (w_max - w_min).clamp(min=1e-8) / (2 ** bits - 1)
                q_col = (torch.clamp(torch.round((w_col - w_min) / scale), 0, 2 ** bits - 1)
                         * scale + w_min)

            Q[:, c] = q_col

            # Propagate error to remaining columns in this block
            err = (w_col - q_col) / h_cc
            W[:, c:col_end] -= err.unsqueeze(1) * H_inv[c, c:col_end].unsqueeze(0)

    return Q.to(W.dtype if W.dtype != torch.float32 else torch.float32)


def gptq_quantize(
    model: nn.Module,
    calibration_loader,
    bits: int = 4,
    block_size: int = 128,
    damp_percent: float = 0.01,
    sym: bool = True,
    device: str = "cuda",
) -> nn.Module:
    """
    Apply GPTQ quantization to all linear layers.

    Args:
        model:             PyTorch / HuggingFace model
        calibration_loader: DataLoader yielding {"input_ids": ..., "attention_mask": ...}
        bits:              target bit-width
        block_size:        GPTQ column block size (default 128, original paper uses 128)
        damp_percent:      Hessian dampening fraction
        sym:               symmetric quantization
        device:            compute device

    Returns:
        The same model with quantized weights.
    """
    hessians = _collect_hessians(model, calibration_loader, device)

    for name, module in tqdm(model.named_modules(), desc="GPTQ: quantizing layers"):
        if not isinstance(module, nn.Linear):
            continue
        if name not in hessians:
            logger.warning("GPTQ: no Hessian for layer %s, skipping", name)
            continue

        W = module.weight.data.float()
        H = hessians[name].to(W.device)

        Q = _quantize_weight_gptq(W, H, bits=bits, block_size=block_size,
                                   damp_percent=damp_percent, sym=sym)
        module.weight.data = Q.to(module.weight.dtype)

    return model
