"""Quick demo: load a checkpoint, ask about a local image."""
import argparse

import torch
from PIL import Image

from picovlm.config import PicoVLMConfig
from picovlm.generation import generate
from picovlm.model import PicoVLM
from picovlm.processor import PicoProcessor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--image", type=str, required=True)
    p.add_argument("--prompt", type=str, default="<image>\nDescribe the image in one sentence.")
    p.add_argument("--max-new-tokens", type=int, default=64)
    args = p.parse_args()

    cfg = PicoVLMConfig()
    processor = PicoProcessor(cfg.vision_model_name, cfg.llm_model_name)
    cfg.image_token_id = processor.image_token_id

    model = PicoVLM(cfg)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"), strict=False)
    model = model.cuda().eval()

    img = Image.open(args.image).convert("RGB")
    batch = processor([args.prompt], [img])
    batch = {k: v.cuda() for k, v in batch.items()}

    out = generate(
        model,
        input_ids=batch["input_ids"],
        pixel_values=batch["pixel_values"],
        attention_mask=batch["attention_mask"],
        max_new_tokens=args.max_new_tokens,
        eos_token_id=processor.tok.eos_token_id,
    )
    print(processor.tok.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
