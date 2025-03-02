"""Minimal LoRA — just enough to fine-tune the LLM inside PicoVLM.

We deliberately don't pull in peft here; for a small project it's more
useful to read what a LoRA adapter actually does than to wrap another lib.
"""
from __future__ import annotations

from typing import Iterable, List

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        in_f, out_f = base.in_features, base.out_features
        self.A = nn.Linear(in_f, r, bias=False)
        self.B = nn.Linear(r, out_f, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.B(self.A(self.dropout(x))) * self.scale


def _iter_named_linears(root: nn.Module, target_names: Iterable[str]):
    for name, mod in root.named_modules():
        if isinstance(mod, nn.Linear) and any(n in name for n in target_names):
            yield name, mod


def inject_lora(
    model: nn.Module,
    target_modules: List[str] = ("q_proj", "v_proj"),
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
) -> int:
    """Wrap matching nn.Linear modules with LoRALinear. Returns the count."""
    replaced = 0
    for full_name, lin in list(_iter_named_linears(model, target_modules)):
        parent_name, _, child = full_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, LoRALinear(lin, r=r, alpha=alpha, dropout=dropout))
        replaced += 1
    return replaced


def trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
