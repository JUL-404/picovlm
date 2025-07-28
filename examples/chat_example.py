"""End-to-end: load a pretrained checkpoint and chat about a local image.

Usage:
    python examples/chat_example.py path/to/image.jpg
"""
import sys
from pathlib import Path

import torch
from PIL import Image

from picovlm.config import get_preset
from picovlm.generation import generate
from picovlm.model import PicoVLM
from picovlm.processor import PicoProcessor


def main():
    if len(sys.argv) < 2:
        print("usage: chat_example.py <image_path>")
        sys.exit(1)

    image_path = Path(sys.argv[1])
    cfg = get_preset("pico-siglip-tinyllama")
    processor = PicoProcessor(cfg.vision_model_name, cfg.llm_model_name)
    cfg.image_token_id = processor.image_token_id

    model = PicoVLM(cfg).eval()
    # In a real use you'd load your trained ckpt here:
    # model.load_state_dict(torch.load("checkpoints/sft/lora.pt"), strict=False)

    img = Image.open(image_path).convert("RGB")

    messages = [{"role": "user", "content": "<image>\nWhat is in this picture?"}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    batch = processor([text], [img])

    out = generate(
        model,
        input_ids=batch["input_ids"],
        pixel_values=batch["pixel_values"],
        attention_mask=batch["attention_mask"],
        max_new_tokens=80,
        temperature=0.7,
        top_p=0.9,
        eos_token_id=processor.tok.eos_token_id,
    )
    print(processor.tok.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
