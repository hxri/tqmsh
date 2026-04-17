"""Unit tests for tqmsh/importance.py"""

import pytest
import torch
import torch.nn as nn

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tqmsh.importance import (
    compute_activation_hessian,
    compute_fisher_diagonal,
    combine_importance,
)


class TinyModel(nn.Module):
    def __init__(self, vocab=100, dim=32, n_layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_layers)])
        self.head = nn.Linear(dim, vocab)

    def forward(self, input_ids, attention_mask=None, labels=None):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = torch.relu(layer(x))
        logits = self.head(x)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
            )

        class Out:
            pass
        out = Out()
        out.logits = logits
        out.loss = loss
        return out


def make_loader(n=4, seq_len=16, vocab=100):
    batches = []
    for _ in range(n):
        ids = torch.randint(0, vocab, (1, seq_len))
        batches.append({"input_ids": ids, "attention_mask": torch.ones_like(ids)})
    return batches


@pytest.fixture
def model():
    m = TinyModel()
    m.eval()
    return m


@pytest.fixture
def loader():
    return make_loader()


def test_activation_hessian_keys(model, loader):
    imp = compute_activation_hessian(model, loader, device="cpu")
    # Should have one entry per linear layer weight
    assert any("weight" in k for k in imp)


def test_activation_hessian_shape(model, loader):
    imp = compute_activation_hessian(model, loader, device="cpu")
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            key = f"{name}.weight"
            assert key in imp, f"Missing key: {key}"
            assert imp[key].shape == module.weight.shape, (
                f"{key}: expected {module.weight.shape}, got {imp[key].shape}"
            )


def test_activation_hessian_nonnegative(model, loader):
    imp = compute_activation_hessian(model, loader, device="cpu")
    for key, val in imp.items():
        assert (val >= 0).all(), f"{key} has negative importance values"


def test_fisher_diagonal_shape(model, loader):
    imp = compute_fisher_diagonal(model, loader, device="cpu")
    for name, param in model.named_parameters():
        if "weight" in name:
            assert name in imp, f"Missing key: {name}"
            assert imp[name].shape == param.shape


def test_combine_importance(model, loader):
    ah = compute_activation_hessian(model, loader, device="cpu")
    fi = compute_fisher_diagonal(model, loader, device="cpu")
    combined = combine_importance(ah, fi, alpha=0.5)
    assert set(combined.keys()) == set(ah.keys()) | set(fi.keys())
    for key, val in combined.items():
        assert (val >= 0).all()
        assert (val <= 1.0 + 1e-6).all(), f"{key} combined score > 1"
