"""
Layer-wise information flow for cross-layer importance refinement.

The idea: quantizing layer ℓ introduces error that propagates forward.
If layer ℓ+1 is highly sensitive to the output of layer ℓ, then we should
be more conservative with layer ℓ's quantization (raise its basin importance
scores to push more bits there).

Implementation:
  - Forward pass through model with calibration data
  - For each layer, capture input activations
  - Estimate: how much does layer ℓ+1's output change per unit change in
    layer ℓ's output? → sensitivity score
  - Multiply this back onto layer ℓ's basin importance scores

This is a proxy for the full cross-layer Hessian and avoids expensive
second-order computation.
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from tqdm import tqdm


def compute_layer_output_norms(
    model: nn.Module,
    calibration_loader,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Capture the mean L2 norm of each linear layer's output activations.

    Layers with high output norm have high downstream influence and should
    receive tighter quantization.
    """
    model.eval()
    norms: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    handles = []

    def make_hook(name: str):
        @torch.no_grad()
        def hook(_module, _inp, out):
            y = out.detach().float()
            if y.dim() == 3:
                y = y.reshape(-1, y.shape[-1])
            n = float(torch.norm(y, dim=-1).mean().item())
            norms[name] = norms.get(name, 0.0) + n
            counts[name] = counts.get(name, 0) + 1
        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        for batch in tqdm(calibration_loader, desc="Output norms"):
            input_ids = batch["input_ids"].to(device)
            attn = batch.get("attention_mask")
            if attn is not None:
                attn = attn.to(device)
            model(input_ids=input_ids, attention_mask=attn)

    for h in handles:
        h.remove()

    return {name: norms[name] / max(counts[name], 1) for name in norms}


def compute_gradient_flow_sensitivity(
    model: nn.Module,
    calibration_loader,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Compute gradient-based sensitivity: ||dL/d(layer_output)||.

    Layers where the loss gradient w.r.t. the layer output is large are
    high sensitivity — errors there hurt the model more.

    Returns dict mapping layer name -> mean gradient norm on calibration data.
    """
    model.eval()
    grad_norms: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    handles = []
    stored_outputs: Dict[str, torch.Tensor] = {}

    def make_fwd_hook(name: str):
        def hook(_module, _inp, out):
            stored_outputs[name] = out
        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(make_fwd_hook(name)))

    batch = next(iter(calibration_loader))
    input_ids = batch["input_ids"].to(device)
    attn = batch.get("attention_mask")
    if attn is not None:
        attn = attn.to(device)

    model.zero_grad()
    outputs = model(input_ids=input_ids, attention_mask=attn, labels=input_ids)
    outputs.loss.backward()

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name in stored_outputs:
            out = stored_outputs[name]
            if out.grad is not None:
                grad_norms[name] = float(out.grad.norm().item())
            elif module.weight.grad is not None:
                # Use weight gradient norm as proxy
                grad_norms[name] = float(module.weight.grad.norm().item())
            else:
                grad_norms[name] = 0.0

    for h in handles:
        h.remove()

    return grad_norms


def build_flow_weights(
    model: nn.Module,
    calibration_loader,
    device: str = "cuda",
    gradient_weight: float = 0.5,
) -> Dict[str, float]:
    """
    Combine output norm and gradient sensitivity into a single per-layer
    flow weight in [0, 1].

    flow_weight(ℓ) = alpha * norm_norm(ℓ) + (1-alpha) * grad_norm_norm(ℓ)

    High flow weight → multiply basin importance scores by (1 + flow_weight)
    to push more bits into this layer.

    Args:
        gradient_weight: weight for gradient sensitivity (0 = output norms only)
    """
    output_norms = compute_layer_output_norms(model, calibration_loader, device)
    grad_norms = compute_gradient_flow_sensitivity(model, calibration_loader, device)

    all_layers = sorted(set(output_norms) | set(grad_norms))

    if not all_layers:
        return {}

    # Normalize each dict to [0, 1]
    def normalize(d: Dict[str, float]) -> Dict[str, float]:
        if not d:
            return {}
        max_v = max(d.values()) + 1e-12
        return {k: v / max_v for k, v in d.items()}

    norm_norms = normalize(output_norms)
    norm_grads = normalize(grad_norms)

    alpha = 1.0 - gradient_weight
    flow: Dict[str, float] = {}
    for layer in all_layers:
        nn_v = norm_norms.get(layer, 0.0)
        ng_v = norm_grads.get(layer, 0.0)
        flow[layer] = alpha * nn_v + gradient_weight * ng_v

    # The key used in importance dicts is "{layer_name}.weight"
    # Expand so quantizer can look up by weight name
    flow_by_weight: Dict[str, float] = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name in flow:
            flow_by_weight[f"{name}.weight"] = flow[name]

    return flow_by_weight
