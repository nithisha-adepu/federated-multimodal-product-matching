"""Unit tests for matching/model_scorer.py (the dashboard's trained-model scoring)."""

import copy
import json
import os

import numpy as np
import pytest
import torch

from features.pair_features import pair_features
from matching.model_scorer import load_model_scorer, read_tuned_threshold
from models.fusion_model import create_fusion_model


@pytest.fixture
def config(tiny_config, tmp_path):
    config = copy.deepcopy(tiny_config)
    config["models"]["pair_features"] = True
    config["artifacts"] = {"models_dir": str(tmp_path / "models"), "results_dir": str(tmp_path / "results")}
    return config


def save_model(config):
    torch.manual_seed(0)
    model = create_fusion_model(config)
    os.makedirs(config["artifacts"]["models_dir"], exist_ok=True)
    torch.save(model.state_dict(), os.path.join(config["artifacts"]["models_dir"], "global_fusion_model.pt"))
    return model


def test_missing_model_gives_a_reason_instead_of_a_scorer(config, tiny_products, tiny_pairs, tiny_embeddings):
    scorer, reason = load_model_scorer(config, tiny_products, tiny_pairs, tiny_embeddings)
    assert scorer is None
    assert "train.py" in reason


def test_model_from_another_config_gives_a_reason(config, tiny_products, tiny_pairs, tiny_embeddings):
    old_config = copy.deepcopy(config)
    old_config["models"]["pair_features"] = False
    save_model(old_config)

    scorer, reason = load_model_scorer(config, tiny_products, tiny_pairs, tiny_embeddings)
    assert scorer is None
    assert "different config" in reason


def test_scorer_matches_the_model_called_directly(config, tiny_products, tiny_pairs, tiny_embeddings):
    model = save_model(config)
    scorer, reason = load_model_scorer(config, tiny_products, tiny_pairs, tiny_embeddings)
    assert reason == ""

    a, b = 0, 4
    model.eval()
    with torch.no_grad():
        logit = model(
            torch.tensor(scorer.text[[a]]), torch.tensor(scorer.image[[a]]), torch.tensor(scorer.graph[[a]]),
            torch.tensor(scorer.text[[b]]), torch.tensor(scorer.image[[b]]), torch.tensor(scorer.graph[[b]]),
            pair_features=torch.tensor(pair_features(tiny_products, np.array([a]), np.array([b]))),
        )
    assert scorer.probability(a, b) == pytest.approx(torch.sigmoid(logit).item(), abs=1e-6)


def test_graph_features_fit_the_model(config, tiny_products, tiny_pairs, tiny_embeddings):
    save_model(config)
    scorer, _ = load_model_scorer(config, tiny_products, tiny_pairs, tiny_embeddings)
    assert scorer.graph.shape == (len(tiny_products), config["models"]["graph_encoder"]["feature_dim"])


def test_many_pairs_at_once(config, tiny_products, tiny_pairs, tiny_embeddings):
    save_model(config)
    scorer, _ = load_model_scorer(config, tiny_products, tiny_pairs, tiny_embeddings)
    probabilities = scorer.probabilities([0, 1, 2], [4, 5, 6])
    assert probabilities.shape == (3,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_threshold_comes_from_evaluate_results_or_defaults_to_0_5(tmp_path):
    assert read_tuned_threshold(str(tmp_path)) == 0.5
    (tmp_path / "neural_metrics.json").write_text(json.dumps({"threshold": 0.24}))
    assert read_tuned_threshold(str(tmp_path)) == 0.24
