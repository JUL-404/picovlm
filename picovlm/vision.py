"""Vision encoder wrapper.

We just wrap HuggingFace SigLIP. Kept the interface narrow on purpose — only
thing that matters is: image tensors in, patch embeddings out.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class VisionEncoder(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        # SigLIP returns pooled output we don't want; we use patch tokens.
        self.hidden_size = self.backbone.config.hidden_size

    @torch.no_grad()
    def encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.backbone(pixel_values=pixel_values, output_hidden_states=False)
        # last_hidden_state: (B, N_patches, D)
        return out.last_hidden_state

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.encode(pixel_values)
