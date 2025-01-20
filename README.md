# PicoVLM

A small vision-language model you can actually train on one GPU.

PicoVLM glues a SigLIP vision encoder to a small chat-tuned LLM
(TinyLlama-1.1B by default) with a two-layer MLP projector. The goal is a
reference implementation that fits in a ~24 GB card, is easy to read end to
end, and trains on LLaVA-style data.

## Install

```bash
git clone https://github.com/JUL-404/picovlm
cd picovlm
pip install -e .
```

## Quick start (inference)

```bash
python scripts/inference.py \
    --ckpt checkpoints/pretrain/step5000.pt \
    --image assets/cat.jpg \
    --prompt "<image>\nWhat animal is this?"
```

## Pretraining

```bash
python scripts/train.py --config configs/pretrain.yaml
```

The default pretrain config freezes both the vision encoder and the LLM and
trains only the projector — same recipe as the LLaVA stage-1.

## Layout

```
picovlm/
  config.py       # PicoVLMConfig dataclass
  vision.py       # SigLIP wrapper
  projector.py    # MLP / linear projector
  model.py        # PicoVLM main class
  processor.py    # image + text preprocessing
  generation.py   # greedy / sampling
  data.py         # llava-jsonl dataset

scripts/
  train.py        # pretraining loop
  inference.py    # single-image chat demo

configs/
  pretrain.yaml
```

## Status

Very early. Works on a 3090 / 4090, but the numbers are not great yet — this
is a learning exercise more than a leaderboard run.
