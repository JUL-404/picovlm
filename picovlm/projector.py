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


class PooledMLPProjector(nn.Module):
    """Pool 2x2 neighbouring patches before projecting.

    Cuts the visual token count by 4x which speeds up long-context VLMs a lot,
    at a mostly negligible quality cost. Assumes square patch grid.
    """

    def __init__(self, in_dim: int, out_dim: int, pool: int = 2):
        super().__init__()
        self.pool = pool
        self.mlp = MLPProjector(in_dim * pool * pool, out_dim, depth=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        side = int(n ** 0.5)
        if side * side != n:
            raise ValueError(f"cannot 2d-pool {n} tokens (not a square)")
        x = x.view(b, side, side, d)
        # 2x2 pool: rearrange then flatten window
        p = self.pool
        x = x.view(b, side // p, p, side // p, p, d)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(b, (side // p) ** 2, d * p * p)
        return self.mlp(x)


def build_projector(kind: str, in_dim: int, out_dim: int) -> nn.Module:
    if kind == "linear":
        return nn.Linear(in_dim, out_dim)
    if kind == "mlp2x_gelu":
        return MLPProjector(in_dim, out_dim, depth=2)
    if kind == "pooled_mlp2x":
        return PooledMLPProjector(in_dim, out_dim, pool=2)
    raise ValueError(f"unknown projector type: {kind}")
