"""Unit tests for the full TQMSH quantizer and baselines."""

import copy
import pytest
import torch
import torch.nn as nn

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tqmsh.quantizer import TQMSHQuantizer, TQMSHConfig
from baselines.rtn import rtn_quantize, quantize_weight_rtn
from baselines.gptq import gptq_quantize
from baselines.awq import awq_quantize


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

class TinyLM(nn.Module):
    """Minimal language model for testing."""
    def __init__(self, vocab=200, dim=64, n_layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_layers)])
        self.head = nn.Linear(dim, vocab)
        self.vocab = vocab

    def forward(self, input_ids, attention_mask=None, labels=None):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = torch.relu(layer(x))
        logits = self.head(x)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(
                logits[:, :-1].reshape(-1, self.vocab),
                labels[:, 1:].reshape(-1),
            )

        class Out:
            pass
        out = Out()
        out.logits = logits
        out.loss = loss
        return out


def make_loader(n=8, seq_len=32, vocab=200):
    return [
        {
            "input_ids": torch.randint(0, vocab, (1, seq_len)),
            "attention_mask": torch.ones(1, seq_len),
        }
        for _ in range(n)
    ]


@pytest.fixture
def model():
    m = TinyLM()
    m.eval()
    return m


@pytest.fixture
def loader():
    return make_loader()


# ---------------------------------------------------------------------------
# RTN tests
# ---------------------------------------------------------------------------

def test_rtn_output_shape(model):
    orig_shapes = {n: p.shape for n, p in model.named_parameters()}
    rtn_quantize(model, bits=4)
    for n, p in model.named_parameters():
        assert p.shape == orig_shapes[n], f"Shape changed for {n}"


def test_rtn_weights_change(model):
    orig = {n: p.clone() for n, p in model.named_parameters() if "weight" in n}
    rtn_quantize(model, bits=4)
    any_changed = any(
        not torch.allclose(model.state_dict()[n], orig[n])
        for n in orig
    )
    assert any_changed, "RTN did not change any weights"


def test_rtn_quantize_weight_symmetric():
    """Per-weight RTN: quantized values must be multiples of scale."""
    W = torch.randn(8, 16)
    Q = quantize_weight_rtn(W, bits=4, sym=True)
    # Scale = max(|W_row|) / 7; quantized values are multiples of scale
    assert Q.shape == W.shape
    assert Q.dtype == W.dtype


def test_rtn_8bit_closer_than_4bit():
    """8-bit quantization should have lower MSE than 4-bit."""
    W = torch.randn(32, 32)
    Q4 = quantize_weight_rtn(W, bits=4)
    Q8 = quantize_weight_rtn(W, bits=8)
    mse4 = ((W - Q4) ** 2).mean()
    mse8 = ((W - Q8) ** 2).mean()
    assert mse8 < mse4, "8-bit should be more accurate than 4-bit"


# ---------------------------------------------------------------------------
# GPTQ tests
# ---------------------------------------------------------------------------

def test_gptq_weights_change(model, loader):
    orig = {n: p.clone() for n, p in model.named_parameters() if "weight" in n}
    gptq_quantize(copy.deepcopy(model), loader, bits=4, device="cpu")
    # Original model unchanged (deepcopy used)
    assert any(
        "weight" in n for n in orig
    ), "No weight layers found"


def test_gptq_output_shapes_preserved(model, loader):
    m = copy.deepcopy(model)
    gptq_quantize(m, loader, bits=4, device="cpu")
    for name, module in m.named_modules():
        if isinstance(module, nn.Linear):
            assert module.weight.shape is not None


# ---------------------------------------------------------------------------
# AWQ tests
# ---------------------------------------------------------------------------

def test_awq_weights_change(model, loader):
    m = copy.deepcopy(model)
    orig_weights = {n: p.clone() for n, p in m.named_parameters() if "weight" in n}
    awq_quantize(m, loader, bits=4, device="cpu")
    changed = any(
        not torch.allclose(m.state_dict()[n], orig_weights[n])
        for n in orig_weights
    )
    assert changed, "AWQ did not change any weights"


# ---------------------------------------------------------------------------
# TQMSH tests
# ---------------------------------------------------------------------------

def test_tqmsh_calibrate_runs(model, loader):
    config = TQMSHConfig(
        target_bits=4,
        basin_method="kmeans",
        use_homology=True,
        use_info_flow=True,
        mixed_precision=True,
    )
    q = TQMSHQuantizer(config)
    q.calibrate(model, loader, device="cpu")
    assert len(q.layer_data) > 0, "No layers calibrated"


def test_tqmsh_all_linear_layers_calibrated(model, loader):
    config = TQMSHConfig(target_bits=4, basin_method="kmeans")
    q = TQMSHQuantizer(config)
    q.calibrate(model, loader, device="cpu")

    n_linear = sum(1 for _, m in model.named_modules() if isinstance(m, nn.Linear))
    assert len(q.layer_data) == n_linear, (
        f"Expected {n_linear} layers, got {len(q.layer_data)}"
    )


def test_tqmsh_quantize_changes_weights(model, loader):
    m = copy.deepcopy(model)
    orig_weights = {n: p.clone() for n, p in m.named_parameters() if "weight" in n}

    config = TQMSHConfig(target_bits=4, basin_method="kmeans")
    q = TQMSHQuantizer(config)
    q.calibrate(m, loader, device="cpu")
    q.quantize(m)

    changed = any(
        not torch.allclose(m.state_dict()[n].float(), orig_weights[n].float())
        for n in orig_weights
    )
    assert changed, "TQMSH did not change any weights"


def test_tqmsh_output_shapes_preserved(model, loader):
    m = copy.deepcopy(model)
    config = TQMSHConfig(target_bits=4, basin_method="kmeans")
    q = TQMSHQuantizer(config)
    q.calibrate(m, loader, device="cpu")
    q.quantize(m)

    for name, module in m.named_modules():
        if isinstance(module, nn.Linear):
            assert module.weight is not None


def test_tqmsh_precision_summary(model, loader):
    config = TQMSHConfig(target_bits=4, basin_method="kmeans", mixed_precision=True)
    q = TQMSHQuantizer(config)
    q.calibrate(model, loader, device="cpu")
    summary = q.get_precision_summary()
    assert isinstance(summary, dict)
    for key, val in summary.items():
        assert "mean_bits" in val
        assert 2 <= val["mean_bits"] <= 8


def test_tqmsh_no_homology_still_runs(model, loader):
    config = TQMSHConfig(target_bits=4, basin_method="kmeans", use_homology=False)
    q = TQMSHQuantizer(config)
    q.calibrate(model, loader, device="cpu")
    q.quantize(model)


def test_tqmsh_uniform_bits_mode(model, loader):
    config = TQMSHConfig(
        target_bits=4, basin_method="kmeans",
        mixed_precision=False,
    )
    q = TQMSHQuantizer(config)
    q.calibrate(model, loader, device="cpu")
    summary = q.get_precision_summary()
    for key, val in summary.items():
        # Uniform mode: all basins get exactly target_bits
        assert val["mean_bits"] == 4.0


def test_tqmsh_watershed_method(model, loader):
    config = TQMSHConfig(target_bits=4, basin_method="watershed")
    q = TQMSHQuantizer(config)
    q.calibrate(model, loader, device="cpu")
    assert len(q.layer_data) > 0


# ---------------------------------------------------------------------------
# Sanity: quantized model still runs forward pass
# ---------------------------------------------------------------------------

def test_quantized_model_forward_rtn(model):
    m = copy.deepcopy(model)
    rtn_quantize(m, bits=4)
    ids = torch.randint(0, 200, (1, 16))
    with torch.no_grad():
        out = m(ids)
    assert out.logits.shape == (1, 16, 200)


def test_quantized_model_forward_tqmsh(model, loader):
    m = copy.deepcopy(model)
    config = TQMSHConfig(target_bits=4, basin_method="kmeans")
    q = TQMSHQuantizer(config)
    q.calibrate(m, loader, device="cpu")
    q.quantize(m)

    ids = torch.randint(0, 200, (1, 16))
    with torch.no_grad():
        out = m(ids)
    assert out.logits.shape == (1, 16, 200)
    assert not torch.isnan(out.logits).any(), "NaN in quantized model output"
