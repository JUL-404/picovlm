# PicoVLM

A small vision-language model you can actually train on one GPU.

PicoVLM glues a SigLIP vision encoder to a small chat-tuned LLM
(TinyLlama-1.1B by default) with a two-layer MLP projector. The goal is a
reference implementation that fits in a ~24 GB card, is easy to read end to
end, and trains on LLaVA-style data.

```
Image  ──►  SigLIP (frozen)  ──►  Projector  ──┐
                                                ├──►  LLM  ──►  tokens
Text   ──────────────────────────► tokenize  ──┘
```

## Install

```bash
git clone https://github.com/JUL-404/picovlm
cd picovlm
pip install -e .
```

## Quick start (inference)

```bash
python scripts/inference.py \
    --ckpt checkpoints/sft/lora.pt \
    --image assets/cat.jpg \
    --prompt "<image>\nWhat animal is this?"
```

## Training

Two-stage recipe (same as LLaVA):

**Stage 1 — pretrain the projector.** Vision encoder and LLM stay frozen;
only the MLP projector is updated on image-caption pairs.

```bash
python scripts/train.py --config configs/pretrain.yaml
```

**Stage 2 — SFT with LoRA.** Freeze everything, inject LoRA into the LLM's
attention projections, keep the projector trainable, train on conversation
data.

```bash
python scripts/finetune_lora.py \
    --config configs/sft_lora.yaml \
    --pretrain-ckpt checkpoints/pretrain/step5000.pt
```

## Training cost (single card)

| Config                             | GPU       | Stage-1 time | Stage-2 LoRA time |
|------------------------------------|-----------|--------------|-------------------|
| `pico-siglip-tinyllama` (1.1B)     | RTX 3090  | ~6 h         | ~14 h             |
| `pico-siglip-phi2`      (2.7B)     | RTX 4090  | ~9 h         | ~20 h             |
| `nano-siglip-qwen2-0.5b`           | RTX 3090  | ~3 h         | ~7 h              |

Numbers are rough — depend on your dataset size and sequence length.

## Layout

```
picovlm/
  config.py       # PicoVLMConfig + presets
  vision.py       # SigLIP wrapper
  projector.py    # linear / MLP / pooled MLP projector
  model.py        # PicoVLM main class
  processor.py    # image + text preprocessing, chat template
  generation.py   # greedy + top-p sampling, KV-cached
  lora.py         # hand-rolled LoRALinear + injector
  data.py         # llava-jsonl dataset

scripts/
  train.py        # stage-1 pretrain loop
  finetune_lora.py
  inference.py
  prepare_data.py

configs/
  pretrain.yaml
  sft_lora.yaml
```

## Status

Early but functional. Not trying to beat the leaderboard — trying to be a
readable end-to-end VLM.
