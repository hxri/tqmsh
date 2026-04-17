# TQMSH — Topological Quantization via Morse-Smale-Homology

A novel LLM quantization method grounded in computational topology. Treats the
per-weight importance landscape as a scalar field, decomposes it into
Morse-Smale basins, enforces precision floors via persistent homology, and
refines allocations using layer-wise information flow.

## Method Overview

```
For each linear layer:
  1. Importance map     — activation Hessian diagonal (2·E[x²])
  2. Critical points    — local maxima, minima, saddles of importance landscape
  3. Basin partition    — watershed on inverted importance (Morse-Smale basins)
  4. Basin scoring      — importance × curvature × size^α
  5. Persistent homology— topological precision floor per basin (Ripser H₀/H₁)
  6. Information flow   — cross-layer sensitivity refines scores
  7. Precision alloc    — greedy mixed-precision within bit budget
  8. Quantize           — per-basin scale, symmetric round-to-nearest
```

Baselines included: **RTN**, **GPTQ**, **AWQ**

---

## Installation

```bash
# Clone / enter the repo
cd tqmsh

# Install dependencies (Python 3.9+)
pip install -r requirements.txt

# Or install as a package (editable)
pip install -e .
```

Key dependencies: `torch`, `transformers`, `datasets`, `scipy`, `scikit-image`,
`scikit-learn`, `ripser`, `persim`

---

## Quick Start — Smoke Test (GPT-2, ~5 min on CPU)

Validates the entire pipeline on GPT-2 (117M) with minimal calibration:

```bash
cd tqmsh
python experiments/run_experiment.py --config experiments/configs/gpt2_int4.yaml
```

Expected output:
```
==================================================
 Metric                  original_fp16    rtn    gptq     awq   tqmsh
--------------------------------------------------
 ppl_wikitext2               XX.XX     XX.XX   XX.XX   XX.XX   XX.XX
 weight_mse_mean             0.0       X.XXX   X.XXX   X.XXX   X.XXX
 output_cosine_sim           1.0000    0.XXXX  0.XXXX  0.XXXX  0.XXXX
 kl_divergence               0.0       X.XXXX  X.XXXX  X.XXXX  X.XXXX
 eff_bits                    16.0      4.0     4.0     4.0     ~4.0
==================================================
```

Results saved to `results/gpt2_int4.json`.

---

## Full Experiment — Llama 3.2 1B (~15-20 min on A100)

```bash
python experiments/run_experiment.py --config experiments/configs/llama_1b_int4.yaml
```

Requires ~12 GB GPU RAM (fp16 base model + calibration overhead).
Results saved to `results/llama_1b_int4.json`.

---

## CLI Reference

All flags can override YAML config values:

```bash
python experiments/run_experiment.py \
    --model meta-llama/Llama-3.2-1B \
    --methods rtn gptq awq tqmsh \
    --bits 4 \
    --calib_size 128 \
    --calib_seq_len 512 \
    --dataset wikitext2 \
    --eval_datasets wikitext2 c4 \
    --output results/my_run.json \
    --device cuda \
    --n_cosine_samples 256
```

| Flag | Default | Description |
|---|---|---|
| `--config` | — | Path to YAML config (optional) |
| `--model` | `gpt2` | HuggingFace model ID or local path |
| `--methods` | all four | Space-separated: `rtn gptq awq tqmsh` |
| `--bits` | `4` | Target quantization bit-width |
| `--calib_size` | `128` | Number of calibration sequences |
| `--calib_seq_len` | `512` | Tokens per calibration sequence |
| `--dataset` | `wikitext2` | Calibration data: `wikitext2` or `c4` |
| `--eval_datasets` | `wikitext2` | Eval datasets (space-separated) |
| `--output` | `results/results.json` | JSON output path |
| `--device` | auto | `cuda` / `cpu` |
| `--n_cosine_samples` | `128` | Prompts for cosine sim + KL eval |

---

## Run Individual Methods

You can also use each method as a standalone library:

### RTN (no calibration)
```python
from baselines.rtn import rtn_quantize
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("gpt2")
rtn_quantize(model, bits=4)
```

### GPTQ
```python
from baselines.gptq import gptq_quantize

gptq_quantize(model, calibration_loader, bits=4, device="cuda")
```

### AWQ
```python
from baselines.awq import awq_quantize

awq_quantize(model, calibration_loader, bits=4, alpha=0.5, device="cuda")
```

### TQMSH
```python
from tqmsh import TQMSHQuantizer
from tqmsh.quantizer import TQMSHConfig

config = TQMSHConfig(
    target_bits=4,
    basin_method="watershed",   # or "kmeans" (faster)
    use_homology=True,
    use_info_flow=True,
    importance_type="activation",  # "activation", "fisher", or "combined"
    mixed_precision=True,
)
quantizer = TQMSHQuantizer(config)
quantizer.calibrate(model, calibration_loader, device="cuda")
quantizer.quantize(model)

# Inspect per-layer precision allocations
summary = quantizer.get_precision_summary()
for layer, stats in summary.items():
    print(f"{layer}: {stats['mean_bits']:.1f} avg bits, "
          f"{stats['n_basins']} basins, "
          f"flow_weight={stats['flow_weight']:.3f}")
```

---

## Run Unit Tests

```bash
# From the tqmsh/ root
pip install pytest
pytest tests/ -v
```

Individual test files:

```bash
pytest tests/test_importance.py -v   # importance functions
pytest tests/test_basins.py -v       # critical points + basin partitioning
pytest tests/test_quantizer.py -v    # full quantizer + all baselines
```

Expected: all tests pass in ~60-90 seconds on CPU.

---

## Ablation Experiments

The YAML configs expose all knobs. Run ablations via CLI overrides:

```bash
# Ablation 1: TQMSH without homology
python experiments/run_experiment.py \
    --config experiments/configs/gpt2_int4.yaml \
    --methods tqmsh \
    --output results/ablation_no_homology.json
# (edit config to set tqmsh_use_homology: false)

# Ablation 2: kmeans basins vs watershed
# Edit llama_1b_int4.yaml: tqmsh_basin_method: kmeans

# Ablation 3: uniform bits (no mixed precision)
# Edit config: tqmsh_mixed_precision: false

# Ablation 4: 3-bit
python experiments/run_experiment.py \
    --config experiments/configs/llama_1b_int4.yaml \
    --bits 3 \
    --output results/llama_1b_int3.json

# Ablation 5: combined importance (Fisher + activation)
# Edit config: tqmsh_importance: combined
```

---

## Evaluation Metrics

| Metric | Direction | Description |
|---|---|---|
| `ppl_wikitext2` | ↓ lower is better | Perplexity, WikiText-2 test, stride=512 |
| `ppl_c4` | ↓ | Perplexity on C4 validation |
| `weight_mse_mean` | ↓ | Mean squared error of weights vs fp16 |
| `weight_mse_max` | ↓ | Worst-layer weight MSE |
| `output_cosine_sim` | ↑ higher is better | Cosine similarity of last-token logits |
| `kl_divergence` | ↓ | KL(p_original ‖ p_quantized) |
| `eff_bits` | — | Effective bits per parameter |
| `quant_time_s` | — | Wall-clock quantization time |

---

## Project Structure

```
tqmsh/
├── tqmsh/
│   ├── importance.py        # Activation Hessian + Fisher diagonal
│   ├── critical_points.py   # Morse critical point detection + curvature
│   ├── basins.py            # Watershed / k-means basin partitioning
│   ├── homology.py          # Persistent homology via Ripser
│   ├── information_flow.py  # Layer-wise cross-layer sensitivity
│   └── quantizer.py         # TQMSHQuantizer — main API
├── baselines/
│   ├── rtn.py               # Round-to-nearest
│   ├── gptq.py              # GPTQ (Frantar et al., ICLR 2023)
│   └── awq.py               # AWQ (Lin et al., MLSys 2024)
├── eval/
│   └── metrics.py           # Perplexity, MSE, cosine sim, KL div
├── experiments/
│   ├── run_experiment.py    # Main experiment runner
│   └── configs/
│       ├── gpt2_int4.yaml   # Smoke-test config
│       └── llama_1b_int4.yaml
├── tests/
│   ├── test_importance.py
│   ├── test_basins.py
│   └── test_quantizer.py
├── requirements.txt
└── setup.py
```

---

## Expected Results (Hypothesis)

TQMSH is expected to outperform RTN and be competitive with GPTQ/AWQ on
perplexity at 4-bit, with the following mechanisms providing the gain:

1. **Watershed basins** group weights by topological structure, not just
   magnitude — capturing correlated weight relationships GPTQ misses
2. **Persistent homology** floors prevent topologically critical basins from
   being under-allocated, avoiding outlier weight collapse
3. **Curvature weighting** gives extra bits to sharp peaks in the importance
   landscape where small quantization errors cause large output changes
4. **Information flow** redistributes bits toward layers with high downstream
   sensitivity — similar to layer-wise sensitivity in GPTQ but without
   the full Hessian inversion

These are testable claims — the ablation configs above isolate each component.
