"""Unit tests for evaluation/threshold.py and threshold tuning on clients."""

import numpy as np
import pytest

from evaluation.federated_eval import evaluate_on_clients, tune_then_test, tune_threshold_on_clients
from evaluation.metrics import compute_metrics
from evaluation.threshold import CANDIDATE_THRESHOLDS, DEFAULT_THRESHOLD, best_f1_threshold
from federated.client_data import build_all_client_data
from models.fusion_model import create_fusion_model
from preprocessing.ownership import add_ownership


# ─── best_f1_threshold ────────────────────────────────────────────────────────

def test_cutoff_separates_cleanly_separable_scores():
    labels = np.array([0, 0, 0, 1, 1])
    probabilities = np.array([0.10, 0.20, 0.25, 0.30, 0.40])

    threshold = best_f1_threshold(labels, probabilities)

    assert 0.25 < threshold <= 0.30
    predictions = probabilities >= threshold
    assert list(predictions) == [False, False, False, True, True]


def test_low_scores_get_a_low_cutoff_instead_of_0_5():
    # Every probability is under 0.5, so a fixed 0.5 cutoff finds no matches at all
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.05, 0.10, 0.20, 0.30])

    assert best_f1_threshold(labels, probabilities) < 0.5


def test_chosen_cutoff_is_at_least_as_good_as_0_5():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=200)
    probabilities = np.clip(0.3 * labels + rng.random(200) * 0.6, 0, 1)

    chosen = best_f1_threshold(labels, probabilities)
    f1_chosen = compute_metrics(labels, probabilities >= chosen)["f1"]
    f1_half = compute_metrics(labels, probabilities >= 0.5)["f1"]
    assert f1_chosen >= f1_half


def test_ties_prefer_the_cutoff_closest_to_0_5():
    # Any cutoff from 0.21 to 0.79 splits these perfectly
    labels = np.array([0, 1])
    probabilities = np.array([0.2, 0.8])
    assert best_f1_threshold(labels, probabilities) == 0.5


def test_one_class_only_falls_back_to_default():
    assert best_f1_threshold(np.ones(4), np.full(4, 0.9)) == DEFAULT_THRESHOLD
    assert best_f1_threshold(np.zeros(4), np.full(4, 0.1)) == DEFAULT_THRESHOLD


def test_result_is_always_one_of_the_candidates():
    rng = np.random.default_rng(1)
    threshold = best_f1_threshold(rng.integers(0, 2, 50), rng.random(50))
    assert threshold in CANDIDATE_THRESHOLDS


# ─── PR-AUC ───────────────────────────────────────────────────────────────────

def test_pr_auc_is_1_for_perfect_ranking_and_0_without_probabilities():
    labels = np.array([0, 0, 1, 1])
    assert compute_metrics(labels, labels, np.array([0.1, 0.2, 0.8, 0.9]))["pr_auc"] == 1.0
    assert compute_metrics(labels, labels)["pr_auc"] == 0.0


# ─── Tuning on clients ────────────────────────────────────────────────────────

@pytest.fixture
def clients(tiny_products, tiny_pairs, tiny_embeddings):
    products, pairs = add_ownership(tiny_products, tiny_pairs, num_stores=2)
    return build_all_client_data(products, pairs, tiny_embeddings)


@pytest.fixture
def model(tiny_config):
    import torch
    torch.manual_seed(0)
    return create_fusion_model(tiny_config)


def test_tuned_cutoff_is_a_candidate(model, clients):
    assert tune_threshold_on_clients(model, clients) in CANDIDATE_THRESHOLDS


def test_tune_then_test_reports_the_cutoff_it_used(model, clients):
    result = tune_then_test(model, clients)
    expected = evaluate_on_clients(
        model, clients, split="test", threshold=tune_threshold_on_clients(model, clients)
    )

    assert result["threshold"] == expected["threshold"]
    assert result["f1"] == pytest.approx(expected["f1"])
    assert "pr_auc" in result
