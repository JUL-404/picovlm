"""Stage-2: SFT with LoRA on the LLM's attention projections."""
import argparse
import os

import torch
import yaml
from torch.utils.data import DataLoader

from picovlm.config import PicoVLMConfig
from picovlm.data import LlavaJsonlDataset
from picovlm.lora import inject_lora, trainable_params
from picovlm.model import PicoVLM
from picovlm.processor import PicoProcessor
from picovlm.utils import setup_logger
from scripts.train import collate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--pretrain-ckpt", type=str, default=None,
                   help="checkpoint from stage-1 projector pretraining")
    args = p.parse_args()

    log = setup_logger()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    mcfg = PicoVLMConfig(**cfg.get("model", {}))
    processor = PicoProcessor(mcfg.vision_model_name, mcfg.llm_model_name)
    mcfg.image_token_id = processor.image_token_id

    model = PicoVLM(mcfg)
    if args.pretrain_ckpt:
        state = torch.load(args.pretrain_ckpt, map_location="cpu")
        model.load_state_dict(state, strict=False)

    # freeze everything, then inject LoRA into attention projections
    for p_ in model.parameters():
        p_.requires_grad_(False)
    n_replaced = inject_lora(
        model.llm,
        target_modules=cfg["lora"]["target_modules"],
        r=cfg["lora"]["r"],
        alpha=cfg["lora"]["alpha"],
        dropout=cfg["lora"].get("dropout", 0.0),
    )
    # keep projector trainable during SFT too — cheap and helps
    for p_ in model.projector.parameters():
        p_.requires_grad_(True)

    model = model.cuda()
    log.info(f"lora replaced {n_replaced} linear layers; trainable params {trainable_params(model):,}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg["train"]["lr"], weight_decay=cfg["train"].get("wd", 0.0))

    ds = LlavaJsonlDataset(cfg["data"]["path"], cfg["data"]["image_root"], processor,
                           max_length=cfg["data"]["max_length"])
    dl = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=True, collate_fn=collate)

    out_dir = cfg["train"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    step = 0
    accum = cfg["train"].get("grad_accum", 1)
    for batch in dl:
        batch = {k: v.cuda() for k, v in batch.items()}
        loss = model(**batch).loss
        (loss / accum).backward()
        if (step + 1) % accum == 0:
            opt.step()
            opt.zero_grad()
            log.info(f"step {step} loss {loss.item():.4f}")
        step += 1
        if step >= cfg["train"]["steps"]:
            break

    torch.save({k: v for k, v in model.state_dict().items() if "lora" in k.lower() or "A" in k or "B" in k},
               os.path.join(out_dir, "lora.pt"))


if __name__ == "__main__":
    main()
