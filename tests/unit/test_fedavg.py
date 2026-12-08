"""Unit tests for federated/fedavg.py: the averaging arithmetic."""

import pytest
import torch

from federated.fedavg import federated_average


def state(value):
    return {"w": torch.tensor([value, 2 * value]), "b": torch.tensor(value)}


def test_equal_weights_give_the_plain_mean():
    average = federated_average([state(1.0), state(3.0)])
    assert torch.allclose(average["w"], torch.tensor([2.0, 4.0]))
    assert torch.allclose(average["b"], torch.tensor(2.0))


def test_weights_count_in_proportion_to_pair_counts():
    # 300 pairs at 1.0 and 100 pairs at 5.0 → (300·1 + 100·5) / 400 = 2.0
    average = federated_average([state(1.0), state(5.0)], client_weights=[300, 100])
    assert torch.allclose(average["b"], torch.tensor(2.0))


def test_weights_do_not_need_to_add_up_to_one():
    small = federated_average([state(1.0), state(5.0)], client_weights=[3, 1])
    large = federated_average([state(1.0), state(5.0)], client_weights=[300, 100])
    assert torch.allclose(small["w"], large["w"])


def test_single_client_is_returned_unchanged():
    average = federated_average([state(7.0)], client_weights=[42])
    assert torch.allclose(average["w"], state(7.0)["w"])


def test_every_parameter_is_averaged():
    average = federated_average([state(1.0), state(3.0)])
    assert set(average) == {"w", "b"}


def test_no_clients_raises():
    with pytest.raises(ValueError, match="No client"):
        federated_average([])


def test_inputs_are_not_modified():
    clients = [state(1.0), state(3.0)]
    federated_average(clients)
    assert torch.equal(clients[0]["w"], torch.tensor([1.0, 2.0]))
