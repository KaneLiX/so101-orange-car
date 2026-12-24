import numpy as np
import torch

from orange_car.augment import GripVariation, holding_weight


def fake():
    """Close on the car (stops at 18 %), hold with a light squeeze, release to 36 %, close at home."""
    command = np.r_[np.linspace(75, 4, 40), np.full(100, 4.0), np.linspace(4, 36, 15), np.full(30, 36.0), np.linspace(36, 5, 40)]
    reading = np.r_[np.maximum(np.linspace(80, 9, 40), 18), np.full(100, 18.0), np.linspace(18, 36, 15), np.full(30, 36.0), np.linspace(38, 6, 40)]
    state, action = np.zeros((len(command), 6), np.float32), np.zeros((len(command), 6), np.float32)
    state[:, 5], action[:, 5] = reading, command
    return state, action


def test_weight_covers_holding_and_release():
    state, action = fake()
    w = holding_weight(state, action, np.zeros(len(state), int))
    assert w[:30].max() == 0 and w[42:180].min() == 1 and w[-10:].max() == 0
    both = holding_weight(np.vstack([state, state]), np.vstack([action, action]), np.repeat([0, 1], len(state)))
    assert np.allclose(both, np.r_[w, w])


def test_widen_shifts_reading_and_command_together():
    state, action = fake()
    ds = GripVariation.__new__(GripVariation)
    ds._hold = holding_weight(state, action, np.zeros(len(state), int))
    ds._last = np.full(len(state), len(state) - 1)
    item = {"observation.state": torch.tensor(state[100]), "action": torch.tensor(action[100:200])}
    ds.widen(item, 100, 10.0)
    assert item["observation.state"][5] == 28
    assert item["action"][0, 5] == 14 and item["action"][75, 5] == 46  # also opens wider at the release
    assert (item["action"][:, :5] == 0).all()
