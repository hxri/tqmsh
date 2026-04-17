"""
Standard quantization evaluation metrics.

All metrics follow conventions from the quantization literature:
  - Perplexity on WikiText-2 (lower is better)
  - Weight MSE: per-layer distortion (lower is better)
  - Output cosine similarity: logit agreement with original (higher is better)
  - KL divergence: KL(p_original || p_quantized) (lower is better)
  - Effective bits per parameter (lower = more compressed)
"""

import json
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------

def compute_perplexity(
    model: nn.Module,
    tokenizer,
    dataset_name: str = "wikitext2",
    max_length: int = 2048,
    stride: int = 512,
    n_samples: Optional[int] = None,
    device: str = "cuda",
) -> float:
    """
    Compute perplexity on a text dataset using a sliding window.

    The standard WikiText-2 evaluation uses a stride of 512 tokens over
    the full test split.

    Args:
        model:        language model
        tokenizer:    HuggingFace tokenizer
        dataset_name: "wikitext2" or "c4" or "ptb"
        max_length:   context window (should match model max length)
        stride:       sliding window stride
        n_samples:    limit number of sequences (None = full test split)
        device:       compute device

    Returns:
        Perplexity (exp of mean NLL).
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("pip install datasets")

    model.eval()

    # Load dataset
    if dataset_name == "wikitext2":
        data = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(data["text"])
    elif dataset_name == "c4":
        data = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        samples = list(data.take(n_samples or 200))
        text = " ".join(s["text"] for s in samples)
    elif dataset_name == "ptb":
        data = load_dataset("ptb_text_only", "penn_treebank", split="test")
        text = "\n".join(data["sentence"])
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids.to(device)
    seq_len = input_ids.size(1)

    nlls: List[float] = []
    prev_end = 0

    for begin in tqdm(range(0, seq_len, stride), desc=f"PPL ({dataset_name})"):
        end = min(begin + max_length, seq_len)
        target_len = end - prev_end

        with torch.no_grad():
            outputs = model(input_ids[:, begin:end])
            logits = outputs.logits  # [1, seq, vocab]

        # Shift: predict token t from context [0..t-1]
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, begin + 1: end].contiguous()

        # Only compute loss on the "new" tokens (not the overlap)
        start_offset = max_length - target_len
        shift_logits = shift_logits[:, start_offset:, :]
        shift_labels = shift_labels[:, start_offset:]

        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="mean",
        )
        nlls.append(loss.item())

        prev_end = end
        if end == seq_len:
            break

    ppl = math.exp(sum(nlls) / len(nlls))
    return ppl


# ---------------------------------------------------------------------------
# Weight distortion
# ---------------------------------------------------------------------------

def compute_weight_mse(
    original_model: nn.Module,
    quantized_model: nn.Module,
) -> Dict[str, float]:
    """
    Compute per-layer weight MSE between original and quantized models.

    Returns dict mapping layer name -> MSE (lower is better).
    """
    results: Dict[str, float] = {}
    orig_params = dict(original_model.named_parameters())

    for name, param in quantized_model.named_parameters():
        if name in orig_params:
            orig = orig_params[name].float()
            quant = param.float()
            mse = F.mse_loss(quant, orig).item()
            results[name] = mse

    return results


def compute_weight_snr(
    original_model: nn.Module,
    quantized_model: nn.Module,
) -> Dict[str, float]:
    """
    Signal-to-noise ratio (dB) per layer: SNR = 10 * log10(var(W) / MSE).
    Higher is better.
    """
    mse_dict = compute_weight_mse(original_model, quantized_model)
    snr: Dict[str, float] = {}
    orig_params = dict(original_model.named_parameters())

    for name, mse in mse_dict.items():
        if name in orig_params:
            signal_power = orig_params[name].float().var().item()
            if mse > 0:
                snr[name] = 10 * math.log10(max(signal_power / mse, 1e-12))
            else:
                snr[name] = float("inf")

    return snr


# ---------------------------------------------------------------------------
# Output-level metrics
# ---------------------------------------------------------------------------

def compute_output_cosine_similarity(
    original_model: nn.Module,
    quantized_model: nn.Module,
    tokenizer,
    prompts: Optional[List[str]] = None,
    n_samples: int = 256,
    max_length: int = 128,
    device: str = "cuda",
) -> float:
    """
    Mean cosine similarity between original and quantized model logits.

    Uses the last-token logit vector for each prompt.

    Args:
        prompts:   list of text prompts; if None, draws from WikiText-2
        n_samples: number of prompts to evaluate

    Returns:
        Mean cosine similarity in [0, 1] (higher = more similar).
    """
    if prompts is None:
        prompts = _get_wikitext_prompts(n_samples, tokenizer, max_length)

    original_model.eval()
    quantized_model.eval()

    sims: List[float] = []
    with torch.no_grad():
        for prompt in tqdm(prompts[:n_samples], desc="Cosine similarity"):
            inputs = tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=max_length
            ).to(device)

            out_orig = original_model(**inputs).logits[:, -1, :]   # [1, vocab]
            out_quant = quantized_model(**inputs).logits[:, -1, :]

            sim = F.cosine_similarity(out_orig.float(), out_quant.float(), dim=-1)
            sims.append(sim.mean().item())

    return float(sum(sims) / max(len(sims), 1))


def compute_kl_divergence(
    original_model: nn.Module,
    quantized_model: nn.Module,
    tokenizer,
    prompts: Optional[List[str]] = None,
    n_samples: int = 256,
    max_length: int = 128,
    temperature: float = 1.0,
    device: str = "cuda",
) -> float:
    """
    Mean KL divergence KL(p_original || p_quantized) over prompts.

    Measures how much the output probability distribution has shifted.
    Lower is better.

    Args:
        temperature: softmax temperature (higher = softer distributions)
    """
    if prompts is None:
        prompts = _get_wikitext_prompts(n_samples, tokenizer, max_length)

    original_model.eval()
    quantized_model.eval()

    kls: List[float] = []
    with torch.no_grad():
        for prompt in tqdm(prompts[:n_samples], desc="KL divergence"):
            inputs = tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=max_length
            ).to(device)

            logits_orig = original_model(**inputs).logits[:, -1, :].float()
            logits_quant = quantized_model(**inputs).logits[:, -1, :].float()

            p = F.softmax(logits_orig / temperature, dim=-1)
            q = F.softmax(logits_quant / temperature, dim=-1).clamp(min=1e-12)

            kl = (p * (p.log() - q.log())).sum(dim=-1).mean().item()
            kls.append(kl)

    return float(sum(kls) / max(len(kls), 1))


# ---------------------------------------------------------------------------
# Compression statistics
# ---------------------------------------------------------------------------

def compute_effective_bits(
    model: nn.Module,
    precision_assignments: Optional[Dict[str, Dict[int, int]]] = None,
    default_bits: int = 4,
) -> float:
    """
    Compute effective bits per parameter.

    If precision_assignments is provided (from TQMSH's mixed-precision),
    compute the weighted average. Otherwise, return default_bits.

    Args:
        model:               the quantized model
        precision_assignments: {layer_name: {basin_id: bits}} from TQMSHQuantizer
        default_bits:        fallback if no assignments given

    Returns:
        Effective bits per parameter (float).
    """
    total_params = sum(
        p.numel() for n, p in model.named_parameters() if "weight" in n
    )
    if total_params == 0:
        return float(default_bits)

    if precision_assignments is None:
        return float(default_bits)

    total_bits = 0
    accounted_params = 0

    for layer_name, basin_bits in precision_assignments.items():
        # Reconstruct per-parameter bit sum from basin sizes
        # (this is approximate — we don't store basin sizes here)
        avg_bits = sum(basin_bits.values()) / max(len(basin_bits), 1)
        # Find the parameter
        for name, param in model.named_parameters():
            if name == layer_name:
                n = param.numel()
                total_bits += avg_bits * n
                accounted_params += n
                break

    # Remaining unaccounted params use default_bits
    remaining = total_params - accounted_params
    total_bits += default_bits * remaining

    return total_bits / max(total_params, 1)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_results_table(results: Dict[str, Dict]) -> None:
    """
    Print a formatted comparison table.

    Args:
        results: {method_name: {metric: value}}
    """
    if not results:
        return

    methods = list(results.keys())
    # Collect all metrics
    all_metrics: List[str] = []
    for m_results in results.values():
        for k in m_results:
            if k not in all_metrics:
                all_metrics.append(k)

    col_w = 18
    header = f"{'Metric':<25}" + "".join(f"{m:>{col_w}}" for m in methods)
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))

    for metric in all_metrics:
        row = f"{metric:<25}"
        for method in methods:
            val = results[method].get(metric, "—")
            if isinstance(val, float):
                row += f"{val:>{col_w}.4f}"
            else:
                row += f"{str(val):>{col_w}}"
        print(row)

    print("=" * len(header) + "\n")


def save_results(results: Dict, path: str) -> None:
    """Save results dict to JSON."""
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_wikitext_prompts(
    n: int,
    tokenizer,
    max_length: int,
) -> List[str]:
    """Sample n non-empty sentences from WikiText-2 validation split."""
    try:
        from datasets import load_dataset
        data = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
        texts = [t.strip() for t in data["text"] if len(t.strip()) > 50]
        return texts[:n]
    except Exception:
        return ["The quick brown fox jumps over the lazy dog."] * n
