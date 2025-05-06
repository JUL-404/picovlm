"""Smoke tests that don't need real weights — we use tiny random modules."""
import pytest
import torch
import torch.nn as nn

from picovlm.projector import build_projector, MLPProjector


def test_mlp_projector_shape():
    proj = build_projector("mlp2x_gelu", 768, 2048)
    x = torch.randn(2, 10, 768)
    y = proj(x)
    assert y.shape == (2, 10, 2048)


def test_linear_projector_shape():
    proj = build_projector("linear", 768, 2048)
    x = torch.randn(4, 196, 768)
    y = proj(x)
    assert y.shape == (4, 196, 2048)


def test_unknown_projector_raises():
    with pytest.raises(ValueError):
        build_projector("wat", 768, 2048)
