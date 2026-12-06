"""Unit tests for evaluation/federated_eval.py."""

import numpy as np
import pytest
import torch

from evaluation.federated_eval import evaluate_on_clients, predict_probabilities
from evaluation.metrics import compute_metrics
from federated.client_data import PairSet, build_all_client_data
from models.fusion_model import create_fusion_model
from preprocessing.ownership import add_ownership


@pytest.fixture
def clients(tiny_products, tiny_pairs, tiny_embeddings):
    products, pairs = add_ownership(tiny_products, tiny_pairs, num_stores=2)
    return build_all_client_data(products, pairs, tiny_embeddings)


@pytest.fixture
def model(tiny_config):
    torch.manual_seed(0)
    return create_fusion_model(tiny_config)


def test_one_probability_per_pair_between_0_and_1(model, clients):
    client = clients[0]
    train = client.pairs["train"]
    probabilities = predict_probabilities(
        model, client.text, client.image, client.graph, train.left, train.right
    )
    assert probabilities.shape == (len(train),)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_empty_pair_list_gives_empty_result(model, clients):
    client = clients[0]
    empty = np.array([], dtype=np.int64)
    probabilities = predict_probabilities(model, client.text, client.image, client.graph, empty, empty)
    assert len(probabilities) == 0


def test_overall_metrics_equal_one_evaluation_over_all_pairs(model, clients):
    result = evaluate_on_clients(model, clients, split="train")

    labels, probabilities = [], []
    for client in clients:
        train = client.pairs["train"]
        labels.append(train.labels)
        probabilities.append(predict_probabilities(
            model, client.text, client.image, client.graph, train.left, train.right
        ))
    labels = np.concatenate(labels)
    probabilities = np.concatenate(probabilities)
    expected = compute_metrics(labels, (probabilities >= 0.5).astype(int), probabilities)

    for name, value in expected.items():
        assert result[name] == pytest.approx(value)


def test_per_client_results_cover_every_client_and_every_pair(model, clients):
    result = evaluate_on_clients(model, clients, split="train")

    assert set(result["per_client"]) == {"store_1", "store_2"}
    per_client_pairs = sum(metrics["n_pairs"] for metrics in result["per_client"].values())
    assert per_client_pairs == result["n_pairs"]


def _remove_pairs(client, split):
    empty = np.array([], dtype=np.int64)
    client.pairs[split] = PairSet(empty, empty, np.array([], dtype=np.float32))


def test_clients_without_pairs_in_a_split_are_skipped(model, clients):
    _remove_pairs(clients[0], "test")
    result = evaluate_on_clients(model, clients, split="test")
    assert list(result["per_client"]) == ["store_2"]


def test_split_with_no_pairs_anywhere_raises(model, clients):
    for client in clients:
        _remove_pairs(client, "valid")
    with pytest.raises(ValueError, match="No client has any 'valid' pairs"):
        evaluate_on_clients(model, clients, split="valid")
