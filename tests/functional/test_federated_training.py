"""
Functional test: a full federated run on the tiny dataset.

ownership → isolated clients → FedAvg training with per-client validation
→ history saved to JSON → model reloaded and evaluated on test pairs.
"""

import copy
import json

import pytest
import torch

from evaluation.federated_eval import evaluate_on_clients
from federated.client import FederatedClient
from federated.server import FederatedServer
from federated.setup import build_federated_clients


def with_version_2_model(config):
    """Config with every fusion option from changes 6-8 switched on."""
    config = copy.deepcopy(config)
    config["models"]["pair_features"] = True
    config["fusion"].update(method="gated", use_image=False, modality_dropout=0.1)
    return config


@pytest.mark.parametrize("model_options", ["old model", "version 2 model"])
def test_federated_training_end_to_end(model_options, tiny_config, tiny_products, tiny_pairs, tiny_embeddings, tmp_path):
    torch.manual_seed(0)
    if model_options == "version 2 model":
        tiny_config = with_version_2_model(tiny_config)

    products, pairs, client_data = build_federated_clients(
        tiny_config, tiny_products, tiny_pairs, tiny_embeddings, verbose=False
    )
    assert len(client_data) == tiny_config["federated"]["num_clients"]

    server = FederatedServer(tiny_config)
    for data in client_data:
        server.register_client(FederatedClient.from_client_data(data, learning_rate=0.01, batch_size=4))

    weights_before = {k: v.clone() for k, v in server.global_model.state_dict().items()}

    history = server.run_federated_training(
        validation_fn=lambda model, round_num: evaluate_on_clients(model, client_data, split="valid")
    )

    # One history entry per round, each with overall and per-client metrics
    assert len(history["rounds"]) == tiny_config["federated"]["num_rounds"]
    last_round = history["rounds"][-1]
    assert "f1" in last_round["metrics"]
    assert set(last_round["client_losses"]) == {"store_1", "store_2"}

    # FedAvg actually changed the global model
    weights_after = server.global_model.state_dict()
    changed = any(not torch.equal(weights_before[k], weights_after[k]) for k in weights_after)
    assert changed

    # History and model can be saved and reloaded
    history_path = tmp_path / "history.json"
    model_path = tmp_path / "model.pt"
    server.save_history(str(history_path))
    server.save_model(str(model_path))
    assert json.loads(history_path.read_text())["rounds"][0]["round"] == 1

    reloaded = FederatedServer(tiny_config)
    reloaded.load_model(str(model_path))
    test_result = evaluate_on_clients(reloaded.global_model, client_data, split="test")
    assert test_result["n_pairs"] == int((pairs["split"] == "test").sum())
