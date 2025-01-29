"""Small helpers used across the package."""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Iterable

import torch


def setup_logger(name: str = "picovlm", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
    logger.addHandler(h)
    return logger


@contextmanager
def no_autocast():
    prev = torch.is_autocast_enabled()
    torch.set_autocast_enabled(False)
    try:
        yield
    finally:
        torch.set_autocast_enabled(prev)


def count_parameters(module: torch.nn.Module, trainable_only: bool = True) -> int:
    params: Iterable[torch.nn.Parameter] = module.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def dtype_from_str(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]
