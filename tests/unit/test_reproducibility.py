"""Unit tests for utils/reproducibility.py."""

import io
import sys

import numpy as np
import torch

from utils.reproducibility import DEFAULT_SEED, seed_from_config, set_seed, use_utf8_output


def draw():
    return np.random.rand(), torch.rand(1).item()


def test_same_seed_gives_the_same_numbers():
    set_seed(5)
    first = draw()
    set_seed(5)
    assert draw() == first


def test_different_seeds_give_different_numbers():
    set_seed(5)
    first = draw()
    set_seed(6)
    assert draw() != first


def test_seed_comes_from_config_with_a_default():
    assert seed_from_config({"seed": 7}) == 7
    assert seed_from_config({}) == DEFAULT_SEED


def test_utf8_output_can_print_box_drawing_characters(monkeypatch):
    cp1252_stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", cp1252_stdout)

    use_utf8_output()
    print("─" * 10)   # raises UnicodeEncodeError under cp1252
    assert sys.stdout.encoding == "utf-8"
