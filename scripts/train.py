"""Bare-bones pretraining loop for PicoVLM.

Nothing fancy: AdamW, cosine schedule, gradient accumulation. Designed to fit
on a single 24GB card with bf16.
"""
import argparse
import os

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from picovlm.config import PicoVLMConfig
from picovlm.data import LlavaJsonlDataset
from picovlm.model import PicoVLM
from picovlm.processor import PicoProcessor


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    return p.parse_args()


def collate(batch):
    # naive pad collate; input_ids and labels padded to max_len
    pad_id = 0
    max_len = max(x["input_ids"].size(0) for x in batch)
    out = {"input_ids": [], "attention_mask": [], "labels": [], "pixel_values": []}
    for x in batch:
        l = x["input_ids"].size(0)
        pad = max_len - l
        out["input_ids"].append(torch.nn.functional.pad(x["input_ids"], (0, pad), value=pad_id))
        out["attention_mask"].append(torch.nn.functional.pad(x["attention_mask"], (0, pad), value=0))
        out["labels"].append(torch.nn.functional.pad(x["labels"], (0, pad), value=-100))
        out["pixel_values"].append(x["pixel_values"])
    return {k: torch.stack(v) for k, v in out.items()}


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    mcfg = PicoVLMConfig(**cfg.get("model", {}))
    processor = PicoProcessor(mcfg.vision_model_name, mcfg.llm_model_name)
    mcfg.image_token_id = processor.image_token_id

    model = PicoVLM(mcfg).cuda()
    if cfg["train"].get("freeze_vision", True):
        for p in model.vision.parameters():
            p.requires_grad_(False)
    if cfg["train"].get("freeze_llm", True):
        for p in model.llm.parameters():
            p.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in trainable):,}")

    opt = torch.optim.AdamW(trainable, lr=cfg["train"]["lr"])
    sched = get_cosine_schedule_with_warmup(
        opt,
        num_warmup_steps=cfg["train"]["warmup"],
        num_training_steps=cfg["train"]["steps"],
    )

    ds = LlavaJsonlDataset(
        cfg["data"]["path"],
        cfg["data"]["image_root"],
        processor,
        max_length=cfg["data"]["max_length"],
    )
    dl = DataLoader(
        ds, batch_size=cfg["train"]["batch_size"], shuffle=True, collate_fn=collate
    )

    out_dir = cfg["train"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    step = 0
    accum = cfg["train"]["grad_accum"]
    for batch in dl:
        batch = {k: v.cuda() for k, v in batch.items()}
        out = model(**batch)
        (out.loss / accum).backward()
        if (step + 1) % accum == 0:
            opt.step()
            sched.step()
            opt.zero_grad()
            print(f"step {step} loss {out.loss.item():.4f}")
        if (step + 1) % cfg["train"]["save_every"] == 0:
            torch.save(model.state_dict(), os.path.join(out_dir, f"step{step+1}.pt"))
        step += 1
        if step >= cfg["train"]["steps"]:
            break


if __name__ == "__main__":
    main()
