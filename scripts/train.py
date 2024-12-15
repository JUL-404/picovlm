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
from picovlm.model import PicoVLM


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    mcfg = PicoVLMConfig(**cfg.get("model", {}))
    model = PicoVLM(mcfg).cuda()

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    sched = get_cosine_schedule_with_warmup(
        opt,
        num_warmup_steps=cfg["train"]["warmup"],
        num_training_steps=cfg["train"]["steps"],
    )

    # TODO: plug in a real dataset
    dummy = torch.zeros(1, dtype=torch.long)
    for step in range(cfg["train"]["steps"]):
        opt.zero_grad()
        # placeholder: expects the user to provide a DataLoader
        raise NotImplementedError("wire up the dataloader")


if __name__ == "__main__":
    main()
