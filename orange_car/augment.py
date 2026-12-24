"""Training-time variation of how wide the gripper is open while it holds the car.

Nearly all demonstrations hold the car at its narrow waist (gripper about 18 %). On the robot the policy also grips it at
the wheels (about 30 %), had never seen that, and froze above the paper. So for half of the samples the gripper reading and
the gripper command are raised together while holding and releasing, as if a wider part had been gripped. (The released
gripper stood at 36 %, so 'holding at 35 %' looked exactly like 'already released'.)
"""

from __future__ import annotations

import numpy as np
import torch
from lerobot.datasets import LeRobotDataset

WIDEST = 17.0  # % gripper opening added at most: 18 -> 35


def holding_weight(state: np.ndarray, action: np.ndarray, episode: np.ndarray) -> np.ndarray:
    """1 from the moment the gripper has stopped on the car until it closes again after the release; then fades out."""
    lag = state[:, 5] - action[:, 5]  # squeezing something: the command is far below the reading, which stands still
    still = np.abs(np.r_[0, np.diff(state[:, 5])]) < 0.8
    weight = np.zeros(len(state))
    for ep in np.unique(episode):
        idx = np.flatnonzero(episode == ep)
        held = idx[(lag[idx] > 5) & still[idx] & (state[idx, 5] < 45)]
        if not len(held):
            continue
        runs = np.split(held, np.flatnonzero(np.diff(held) > 8) + 1)
        run = max(runs, key=len)
        end = run[-1]
        # The release opens by a fixed amount from the held width, so it is wider too.
        while end < idx[-1] and action[end + 1, 5] >= action[end, 5] - 0.2:
            end += 1
        weight[run[0] : end + 1] = 1
        fade = np.arange(end + 1, min(end + 21, idx[-1] + 1))
        weight[fade] = 1 - (fade - end) / 21
    return weight


class GripVariation(LeRobotDataset):
    """A LeRobotDataset whose samples get a random grip width. Made by changing the class of a loaded dataset."""

    @classmethod
    def wrap(cls, ds: LeRobotDataset) -> "GripVariation":
        table = ds.hf_dataset.with_format("numpy")
        state, action = (np.stack(list(table[k])) for k in ("observation.state", "action"))
        episode = np.asarray(table["episode_index"])
        ds._hold = holding_weight(state, action, episode)
        ds._last = np.array([np.flatnonzero(episode == e)[-1] for e in range(episode.max() + 1)] if len(episode) else [])[episode]
        ds.__class__ = cls
        return ds

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        if not isinstance(idx, slice) and torch.rand(()) < 0.5:
            self.widen(item, int(idx), float(torch.rand(())) * WIDEST)
        return item

    def widen(self, item: dict, idx: int, extra: float) -> None:
        action = item["action"] = item["action"].clone()
        frames = np.minimum(idx + np.arange(len(action)), self._last[idx])
        action[:, 5] += extra * torch.from_numpy(self._hold[frames]).to(action.dtype)
        item["observation.state"] = item["observation.state"].clone()
        item["observation.state"][5] += extra * float(self._hold[idx])
