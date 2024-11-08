"""Projector that maps vision features into the LLM embedding space."""
import torch
import torch.nn as nn


class MLPProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, depth: int = 2):
        super().__init__()
        layers = []
        dims = [in_dim] + [out_dim] * depth
        for i in range(depth):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < depth - 1:
                layers.append(nn.GELU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_projector(kind: str, in_dim: int, out_dim: int) -> nn.Module:
    if kind == "linear":
        return nn.Linear(in_dim, out_dim)
    if kind == "mlp2x_gelu":
        return MLPProjector(in_dim, out_dim, depth=2)
    raise ValueError(f"unknown projector type: {kind}")
