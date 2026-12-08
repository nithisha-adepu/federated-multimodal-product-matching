"""
Reproducibility helpers shared by every script.

- set_seed: one call seeds Python, NumPy and PyTorch, so the same config
  gives the same split, training and results.
- use_utf8_output: Windows consoles default to cp1252, which cannot print
  the box-drawing characters the scripts use ('─'). Switching stdout to
  UTF-8 stops that crash without changing what is printed.
See docs/pipeline.md.
"""

import random
import sys

import numpy as np
import torch

DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed Python's random, NumPy and PyTorch with the same number."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_from_config(config: dict) -> int:
    """The `seed` value from config.yaml, or DEFAULT_SEED if it is not set."""
    return config.get("seed", DEFAULT_SEED)


def use_utf8_output() -> None:
    """Print UTF-8 to the console, whatever the system default is."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
