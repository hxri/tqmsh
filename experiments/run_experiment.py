"""
Main experiment runner for TQMSH quantization evaluation.

Usage:
    # Smoke test (GPT-2, fast)
    python experiments/run_experiment.py --config experiments/configs/gpt2_int4.yaml

    # Full Llama 1B comparison
    python experiments/run_experiment.py --config experiments/configs/llama_1b_int4.yaml

    # Or pass CLI overrides:
    python experiments/run_experiment.py \
        --model meta-llama/Llama-3.2-1B \
        --methods rtn gptq awq tqmsh \
        --bits 4 --calib_size 128 --dataset wikitext2 \
        --output results/llama_1b_int4.json
"""

import argparse
import copy
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

# Allow running from the repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from baselines.rtn import rtn_quantize
from baselines.gptq import gptq_quantize
from baselines.awq import awq_quantize
from tqmsh.quantizer import TQMSHQuantizer, TQMSHConfig
from eval.metrics import (
    compute_perplexity,
    compute_weight_mse,
    compute_output_cosine_similarity,
    compute_kl_divergence,
    compute_effective_bits,
    print_results_table,
    save_results,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_experiment")


# ---------------------------------------------------------------------------
# Calibration data
# ---------------------------------------------------------------------------

def build_calibration_loader(
    tokenizer,
    n_samples: int = 128,
    seq_len: int = 512,
    dataset_name: str = "wikitext2",
    device: str = "cuda",
    batch_size: int = 1,
):
    """
    Build a calibration DataLoader from WikiText-2 or C4.

    Returns a list of dicts {"input_ids": ..., "attention_mask": ...}
    (intentionally a simple list, not a torch DataLoader, for flexibility).
    """
    from datasets import load_dataset

    logger.info("Loading calibration data: %s (%d samples x %d tokens)",
                dataset_name, n_samples, seq_len)

    if dataset_name == "wikitext2":
        data = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        texts = [t for t in data["text"] if len(t.strip()) > 50]
    elif dataset_name == "c4":
        data = load_dataset("allenai/c4", "en", split="train", streaming=True)
        texts = [s["text"] for s in data.take(n_samples * 4)]
    else:
        raise ValueError(f"Unknown calibration dataset: {dataset_name}")

    batches = []
    for text in texts[:n_samples * 4]:
        enc = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=seq_len,
            padding="max_length",
        )
        if enc["input_ids"].shape[1] < 32:
            continue
        batches.append({
            "input_ids": enc["input_ids"].to(device),
            "attention_mask": enc["attention_mask"].to(device),
        })
        if len(batches) >= n_samples:
            break

    logger.info("Calibration loader ready: %d batches", len(batches))
    return batches


# ---------------------------------------------------------------------------
# Per-method runners
# ---------------------------------------------------------------------------

def run_rtn(model_orig, calibration_loader, bits, device, **kwargs):
    model = copy.deepcopy(model_orig).to(device)
    model = rtn_quantize(model, bits=bits)
    return model


def run_gptq(model_orig, calibration_loader, bits, device, **kwargs):
    model = copy.deepcopy(model_orig).to(device)
    model = gptq_quantize(
        model, calibration_loader, bits=bits, device=device,
        damp_percent=kwargs.get("gptq_damp", 0.01),
    )
    return model


def run_awq(model_orig, calibration_loader, bits, device, **kwargs):
    model = copy.deepcopy(model_orig).to(device)
    model = awq_quantize(
        model, calibration_loader, bits=bits, device=device,
        alpha=kwargs.get("awq_alpha", 0.5),
    )
    return model


def run_tqmsh(model_orig, calibration_loader, bits, device, **kwargs):
    model = copy.deepcopy(model_orig).to(device)
    config = TQMSHConfig(
        target_bits=bits,
        basin_method=kwargs.get("tqmsh_basin_method", "watershed"),
        use_homology=kwargs.get("tqmsh_use_homology", True),
        use_info_flow=kwargs.get("tqmsh_use_info_flow", True),
        importance_type=kwargs.get("tqmsh_importance", "activation"),
        mixed_precision=kwargs.get("tqmsh_mixed_precision", True),
    )
    quantizer = TQMSHQuantizer(config)
    quantizer.calibrate(model, calibration_loader, device=device)
    model = quantizer.quantize(model)
    return model, quantizer


METHOD_RUNNERS = {
    "rtn": run_rtn,
    "gptq": run_gptq,
    "awq": run_awq,
    "tqmsh": run_tqmsh,
}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model,
    original_model,
    tokenizer,
    datasets: List[str],
    device: str,
    n_cosine_samples: int = 128,
    max_ppl_length: int = 2048,
    ppl_stride: int = 512,
) -> Dict[str, Any]:
    """Run all evaluation metrics and return a results dict."""
    results: Dict[str, Any] = {}

    # Perplexity on each dataset
    for ds in datasets:
        logger.info("  Computing perplexity on %s...", ds)
        ppl = compute_perplexity(
            model, tokenizer,
            dataset_name=ds,
            max_length=max_ppl_length,
            stride=ppl_stride,
            device=device,
        )
        results[f"ppl_{ds}"] = round(ppl, 3)
        logger.info("    %s PPL: %.3f", ds, ppl)

    # Weight MSE (summary: mean across all layers)
    logger.info("  Computing weight MSE...")
    mse_dict = compute_weight_mse(original_model, model)
    if mse_dict:
        results["weight_mse_mean"] = round(
            sum(mse_dict.values()) / len(mse_dict), 6
        )
        results["weight_mse_max"] = round(max(mse_dict.values()), 6)

    # Output cosine similarity
    logger.info("  Computing output cosine similarity...")
    cos_sim = compute_output_cosine_similarity(
        original_model, model, tokenizer,
        n_samples=n_cosine_samples, device=device,
    )
    results["output_cosine_sim"] = round(cos_sim, 4)

    # KL divergence
    logger.info("  Computing KL divergence...")
    kl = compute_kl_divergence(
        original_model, model, tokenizer,
        n_samples=n_cosine_samples, device=device,
    )
    results["kl_divergence"] = round(kl, 6)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="TQMSH quantization benchmark")
    parser.add_argument("--config", type=str, help="Path to YAML config file")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--methods", nargs="+", default=None,
                        choices=["rtn", "gptq", "awq", "tqmsh"])
    parser.add_argument("--bits", type=int, default=None)
    parser.add_argument("--calib_size", type=int, default=None)
    parser.add_argument("--calib_seq_len", type=int, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--eval_datasets", nargs="+", default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--n_cosine_samples", type=int, default=None)
    return parser.parse_args()


def load_config(args) -> Dict:
    """Load YAML config then override with CLI args."""
    cfg: Dict = {}

    if args.config:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)

    # CLI overrides
    overrides = {
        "model": args.model,
        "methods": args.methods,
        "bits": args.bits,
        "calib_size": args.calib_size,
        "calib_seq_len": args.calib_seq_len,
        "dataset": args.dataset,
        "eval_datasets": args.eval_datasets,
        "output": args.output,
        "device": args.device,
        "n_cosine_samples": args.n_cosine_samples,
    }
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v

    # Defaults
    cfg.setdefault("model", "gpt2")
    cfg.setdefault("methods", ["rtn", "gptq", "awq", "tqmsh"])
    cfg.setdefault("bits", 4)
    cfg.setdefault("calib_size", 128)
    cfg.setdefault("calib_seq_len", 512)
    cfg.setdefault("dataset", "wikitext2")
    cfg.setdefault("eval_datasets", ["wikitext2"])
    cfg.setdefault("output", "results/results.json")
    cfg.setdefault("device", "cuda" if torch.cuda.is_available() else "cpu")
    cfg.setdefault("n_cosine_samples", 128)
    cfg.setdefault("ppl_stride", 512)
    cfg.setdefault("max_ppl_length", 2048)

    return cfg


def main():
    args = parse_args()
    cfg = load_config(args)

    logger.info("=" * 60)
    logger.info("TQMSH Quantization Experiment")
    logger.info("Model:    %s", cfg["model"])
    logger.info("Methods:  %s", cfg["methods"])
    logger.info("Bits:     %d", cfg["bits"])
    logger.info("Device:   %s", cfg["device"])
    logger.info("=" * 60)

    device = cfg["device"]

    # Load model + tokenizer
    logger.info("Loading model %s...", cfg["model"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    original_model = AutoModelForCausalLM.from_pretrained(
        cfg["model"],
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        device_map=device,
    )
    original_model.eval()

    # Calibration loader (shared across all methods)
    calibration_loader = build_calibration_loader(
        tokenizer,
        n_samples=cfg["calib_size"],
        seq_len=cfg["calib_seq_len"],
        dataset_name=cfg["dataset"],
        device=device,
    )

    # Evaluate original model as reference
    logger.info("\n--- Evaluating original (fp16) model ---")
    t0 = time.time()
    orig_results = evaluate_model(
        original_model, original_model, tokenizer,
        datasets=cfg["eval_datasets"],
        device=device,
        n_cosine_samples=cfg["n_cosine_samples"],
        max_ppl_length=cfg["max_ppl_length"],
        ppl_stride=cfg["ppl_stride"],
    )
    orig_results["time_s"] = round(time.time() - t0, 1)
    orig_results["eff_bits"] = 16.0

    all_results = {"original_fp16": orig_results}

    # Run each method
    for method in cfg["methods"]:
        logger.info("\n--- Running method: %s ---", method.upper())
        runner = METHOD_RUNNERS[method]

        t0 = time.time()
        output = runner(
            original_model, calibration_loader,
            bits=cfg["bits"], device=device,
            **cfg.get("method_kwargs", {}).get(method, {}),
        )

        # TQMSH returns (model, quantizer); others return just model
        if isinstance(output, tuple):
            quant_model, quantizer = output
            precision_assignments = {
                k: v.precision_map for k, v in quantizer.layer_data.items()
            }
            eff_bits = compute_effective_bits(quant_model, precision_assignments)
            prec_summary = quantizer.get_precision_summary()
        else:
            quant_model = output
            precision_assignments = None
            eff_bits = float(cfg["bits"])
            prec_summary = {}

        quant_time = time.time() - t0
        logger.info("  Quantization took %.1fs", quant_time)

        logger.info("  Evaluating %s...", method.upper())
        method_results = evaluate_model(
            quant_model, original_model, tokenizer,
            datasets=cfg["eval_datasets"],
            device=device,
            n_cosine_samples=cfg["n_cosine_samples"],
            max_ppl_length=cfg["max_ppl_length"],
            ppl_stride=cfg["ppl_stride"],
        )
        method_results["quant_time_s"] = round(quant_time, 1)
        method_results["eff_bits"] = round(eff_bits, 2)
        if prec_summary:
            method_results["precision_summary"] = prec_summary

        all_results[method] = method_results

        # Free GPU memory
        del quant_model
        torch.cuda.empty_cache() if device != "cpu" else None

    # Print table
    table_results = {
        k: {mk: mv for mk, mv in v.items() if not isinstance(mv, dict)}
        for k, v in all_results.items()
    }
    print_results_table(table_results)

    # Save
    out_path = cfg["output"]
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
    save_results(all_results, out_path)
    logger.info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()
