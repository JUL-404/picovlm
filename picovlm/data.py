"""Dataset utilities for image-text pairs.

We support LLaVA-style JSONL where each line looks like:
    {"image": "coco/000000123.jpg", "conversations": [
         {"from": "human", "value": "<image>\ndescribe this."},
         {"from": "gpt",   "value": "a photo of a cat."}
    ]}
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List

import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass
class ConvSample:
    image_path: str
    prompt: str
    answer: str


def _format_conv(conv: list) -> tuple[str, str]:
    prompt_parts = []
    answer = ""
    for turn in conv:
        if turn["from"] == "human":
            prompt_parts.append(turn["value"])
        else:
            answer = turn["value"]
    return "\n".join(prompt_parts), answer


class LlavaJsonlDataset(Dataset):
    def __init__(self, jsonl_path: str, image_root: str, processor, max_length: int = 1024):
        self.image_root = image_root
        self.processor = processor
        self.max_length = max_length
        with open(jsonl_path) as f:
            self.items: List[ConvSample] = []
            for line in f:
                row = json.loads(line)
                prompt, answer = _format_conv(row["conversations"])
                self.items.append(ConvSample(row["image"], prompt, answer))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        s = self.items[i]
        img = Image.open(os.path.join(self.image_root, s.image_path)).convert("RGB")
        full = f"{s.prompt} {s.answer}{self.processor.tok.eos_token}"
        batch = self.processor([full], [img], max_length=self.max_length)
        # labels: mask out prompt tokens (set to -100) — keep only answer
        prompt_ids = self.processor.tok(s.prompt, return_tensors="pt").input_ids[0]
        labels = batch["input_ids"][0].clone()
        labels[: len(prompt_ids)] = -100
        batch["labels"] = labels.unsqueeze(0)
        return {k: v[0] for k, v in batch.items()}
