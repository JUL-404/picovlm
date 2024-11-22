"""PicoVLM: SigLIP vision encoder + small LLM decoder, glued with a projector.

Nothing clever here yet. Forward pass goes:
    image -> SigLIP patches -> projector -> insert where <image> token is
    -> concat with text embeddings -> LLM -> loss
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from .config import PicoVLMConfig
from .vision import VisionEncoder
from .projector import build_projector


class PicoVLM(nn.Module):
    def __init__(self, config: PicoVLMConfig):
        super().__init__()
        self.config = config
        self.vision = VisionEncoder(config.vision_model_name)
        self.llm = AutoModelForCausalLM.from_pretrained(config.llm_model_name)
        self.projector = build_projector(
            config.projector_type,
            self.vision.hidden_size,
            self.llm.config.hidden_size,
        )

    def _embed_inputs(self, input_ids, pixel_values):
        text_embeds = self.llm.get_input_embeddings()(input_ids)
        if pixel_values is None:
            return text_embeds

        vis = self.vision(pixel_values)
        vis = self.projector(vis)

        # very naive: replace each <image> token with the mean of patch embeds.
        # TODO: splice full patch sequence when we handle multi-token expansion
        img_token = self.config.image_token_id
        if img_token is None:
            return text_embeds

        # Expand: each <image> token is replaced by N visual tokens.
        # Assumes the tokenizer inserted exactly one <image> per image.
        out = []
        for b in range(input_ids.size(0)):
            ids = input_ids[b]
            emb = text_embeds[b]
            img_pos = (ids == img_token).nonzero(as_tuple=True)[0]
            if img_pos.numel() == 0:
                out.append(emb)
                continue
            # single-image path (good enough for now)
            pos = int(img_pos[0].item())
            merged = torch.cat(
                [emb[:pos], vis[b].to(emb.dtype), emb[pos + 1:]], dim=0
            )
            out.append(merged)

        # pad to max len in batch
        max_len = max(e.size(0) for e in out)
        padded = text_embeds.new_zeros(input_ids.size(0), max_len, text_embeds.size(-1))
        for b, e in enumerate(out):
            padded[b, : e.size(0)] = e
        return padded

    def forward(self, input_ids, pixel_values=None, labels=None, attention_mask=None):
        inputs_embeds = self._embed_inputs(input_ids, pixel_values)
        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
        )
