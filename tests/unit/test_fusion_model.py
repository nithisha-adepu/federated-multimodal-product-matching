"""Unit tests for models/fusion_model.py options (changes 6, 7 and 8)."""

import pytest
import torch

from features.pair_features import NUM_PAIR_FEATURES
from models.fusion_model import MultimodalFusionModel, create_fusion_model

BATCH = 6


def inputs(batch=BATCH):
    torch.manual_seed(0)
    a = (torch.randn(batch, 6), torch.randn(batch, 5), torch.randn(batch, 5))
    b = (torch.randn(batch, 6), torch.randn(batch, 5), torch.randn(batch, 5))
    return a, b


def model(**options):
    torch.manual_seed(0)
    return MultimodalFusionModel(text_dim=6, image_dim=5, graph_dim=5, common_dim=8, **options)


# ─── Config ───────────────────────────────────────────────────────────────────

def test_old_config_builds_the_old_model(tiny_config):
    built = create_fusion_model(tiny_config)
    assert built.fusion_method == "fixed"
    assert built.use_image is True
    assert built.modality_dropout == 0.0
    assert built.num_pair_features == 0


def test_new_options_are_read_from_config(tiny_config):
    tiny_config["models"]["pair_features"] = True
    tiny_config["fusion"].update(method="gated", use_image=False, modality_dropout=0.1)
    built = create_fusion_model(tiny_config)

    assert built.fusion_method == "gated"
    assert built.use_image is False
    assert built.modality_dropout == 0.1
    assert built.num_pair_features == NUM_PAIR_FEATURES


def test_unknown_fusion_method_is_rejected():
    with pytest.raises(ValueError, match="fusion_method"):
        model(fusion_method="average")


# ─── Image switch ─────────────────────────────────────────────────────────────

def test_without_image_the_image_input_is_ignored():
    m = model(use_image=False).eval()
    (ta, ia, ga), (tb, ib, gb) = inputs()

    first = m(ta, ia, ga, tb, ib, gb)
    second = m(ta, ia * 100, ga, tb, -ib, gb)
    assert torch.allclose(first, second)
    assert m.modality_names == ["text", "graph"]


# ─── Pair features ────────────────────────────────────────────────────────────

def test_pair_features_change_the_prediction():
    m = model(num_pair_features=NUM_PAIR_FEATURES).eval()
    a, b = inputs()
    zeros = torch.zeros(BATCH, NUM_PAIR_FEATURES)
    ones = torch.ones(BATCH, NUM_PAIR_FEATURES)

    assert not torch.allclose(m(*a, *b, pair_features=zeros), m(*a, *b, pair_features=ones))


def test_model_with_pair_features_requires_them():
    m = model(num_pair_features=NUM_PAIR_FEATURES)
    a, b = inputs()
    with pytest.raises(ValueError, match="pair_features"):
        m(*a, *b)


def test_model_without_pair_features_ignores_them():
    m = model().eval()
    a, b = inputs()
    assert torch.allclose(m(*a, *b), m(*a, *b, pair_features=torch.ones(BATCH, 3)))


# ─── Fusion weights (fixed and gated) ─────────────────────────────────────────

@pytest.mark.parametrize("method", ["fixed", "gated"])
def test_weights_add_up_to_one_per_product(method):
    m = model(fusion_method=method)
    (ta, ia, ga), _ = inputs()
    projections = m.project(ta, ia, ga)
    weights = m.modality_weights(projections, torch.ones(BATCH, 3))

    assert weights.shape == (BATCH, 3)
    assert torch.allclose(weights.sum(dim=1), torch.ones(BATCH))


def test_fixed_weights_are_the_config_weights():
    m = model(fusion_method="fixed", text_weight=0.5, image_weight=0.3, graph_weight=0.2)
    (ta, ia, ga), _ = inputs()
    weights = m.modality_weights(m.project(ta, ia, ga), torch.ones(BATCH, 3))
    assert torch.allclose(weights[0], torch.tensor([0.5, 0.3, 0.2]))


def test_gated_weights_differ_between_products():
    m = model(fusion_method="gated")
    (ta, ia, ga), _ = inputs()
    weights = m.modality_weights(m.project(ta, ia, ga), torch.ones(BATCH, 3))
    assert not torch.allclose(weights[0], weights[1])


@pytest.mark.parametrize("method", ["fixed", "gated"])
def test_hidden_modality_gets_zero_weight(method):
    m = model(fusion_method=method)
    (ta, ia, ga), _ = inputs()
    keep = torch.ones(BATCH, 3)
    keep[:, 1] = 0   # hide image

    weights = m.modality_weights(m.project(ta, ia, ga), keep)
    assert torch.all(weights[:, 1] == 0)
    assert torch.allclose(weights.sum(dim=1), torch.ones(BATCH))


# ─── Modality dropout ─────────────────────────────────────────────────────────

def test_keep_mask_always_keeps_at_least_one_modality():
    m = model(modality_dropout=0.9)
    torch.manual_seed(1)
    keep = m.random_keep_mask(1000)
    assert torch.all(keep.sum(dim=1) >= 1)
    assert 0 < keep.mean() < 1


def test_dropout_only_happens_while_training():
    m = model(modality_dropout=0.5)
    a, b = inputs()

    m.eval()
    assert torch.allclose(m(*a, *b), m(*a, *b))

    m.train()
    m.matching_head.eval()   # switch off ordinary dropout so only modality dropout varies
    torch.manual_seed(0)
    first = m(*a, *b)
    torch.manual_seed(1)
    second = m(*a, *b)
    assert not torch.allclose(first, second)
