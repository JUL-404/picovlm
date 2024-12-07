"""Simple greedy / sampling generation that handles image inputs."""
from __future__ import annotations

import torch


@torch.no_grad()
def generate(
    model,
    input_ids: torch.Tensor,
    pixel_values: torch.Tensor = None,
    attention_mask: torch.Tensor = None,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    eos_token_id: int = None,
):
    """Greedy when temperature == 0, else multinomial sampling."""
    model.eval()
    generated = input_ids
    for _ in range(max_new_tokens):
        out = model(
            input_ids=generated,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
        )
        logits = out.logits[:, -1, :]
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
        else:
            next_tok = logits.argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, next_tok], dim=-1)
        if attention_mask is not None:
            attention_mask = torch.cat(
                [attention_mask, attention_mask.new_ones(attention_mask.size(0), 1)],
                dim=-1,
            )
        if eos_token_id is not None and (next_tok == eos_token_id).all():
            break
        # after first step the image is already spliced in; drop it
        pixel_values = None
    return generated
