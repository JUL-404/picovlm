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
    top_p: float = 1.0,
    eos_token_id: int = None,
):
    """Greedy when temperature == 0, else temperature + top-p sampling.

    Uses the underlying LLM's built-in KV cache on the 2nd step onward — the
    first step has to run the full image-spliced sequence, after that we only
    feed one token at a time.
    """
    model.eval()
    # first step: full pass with image
    out = model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        attention_mask=attention_mask,
    )
    logits = out.logits[:, -1, :]
    next_tok = _sample(logits, temperature, top_p)
    generated = torch.cat([input_ids, next_tok], dim=-1)
    past = getattr(out, "past_key_values", None)

    for _ in range(max_new_tokens - 1):
        if eos_token_id is not None and (next_tok == eos_token_id).all():
            break
        # subsequent steps: feed only the last token, rely on KV cache
        llm_out = model.llm(input_ids=next_tok, past_key_values=past, use_cache=True)
        past = llm_out.past_key_values
        next_tok = _sample(llm_out.logits[:, -1, :], temperature, top_p)
        generated = torch.cat([generated, next_tok], dim=-1)
    return generated


def _sample(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum = probs.cumsum(dim=-1)
        mask = cum > top_p
        # shift so we always keep at least one
        mask[..., 1:] = mask[..., :-1].clone()
        mask[..., 0] = False
        sorted_logits[mask] = float("-inf")
        logits = torch.zeros_like(logits).scatter(-1, sorted_idx, sorted_logits)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
