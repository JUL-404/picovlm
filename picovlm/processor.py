"""Image + text preprocessing."""
from __future__ import annotations

from typing import List, Optional

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer


_CHAT_TEMPLATE = (
    "{% for msg in messages %}"
    "{% if msg['role'] == 'user' %}USER: {{ msg['content'] }}\n"
    "{% elif msg['role'] == 'assistant' %}ASSISTANT: {{ msg['content'] }}{{ eos_token }}\n"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}ASSISTANT: {% endif %}"
)


class PicoProcessor:
    def __init__(self, image_model_name: str, llm_name: str, image_token: str = "<image>"):
        self.image_proc = AutoImageProcessor.from_pretrained(image_model_name)
        self.tok = AutoTokenizer.from_pretrained(llm_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if image_token not in self.tok.get_vocab():
            self.tok.add_special_tokens({"additional_special_tokens": [image_token]})
        self.image_token = image_token
        self.image_token_id = self.tok.convert_tokens_to_ids(image_token)
        if not getattr(self.tok, "chat_template", None):
            self.tok.chat_template = _CHAT_TEMPLATE

    def apply_chat_template(self, messages, add_generation_prompt: bool = True) -> str:
        return self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )

    def __call__(
        self,
        text: List[str],
        images: Optional[List[Image.Image]] = None,
        max_length: int = 1024,
    ):
        tok = self.tok(
            text,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        out = {"input_ids": tok.input_ids, "attention_mask": tok.attention_mask}
        if images is not None:
            pixel_values = self.image_proc(images=images, return_tensors="pt")["pixel_values"]
            out["pixel_values"] = pixel_values
        return out
