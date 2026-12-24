"""The evaluation loop on the simulated arm, with recorded or misbehaving 'policies'."""

import numpy as np
import pytest
from test_expert import setup

from orange_car.evaluate import Aborted, Limits, let_go, put_back, trial
from orange_car.expert import ARM, HOME
from orange_car.perception import detect_car, detect_paper, inside_fraction

LOW, HIGH = [-29, -63, -15, 31, -51, 3], [32, 60, 94, 68, 27, 75]


class Replay:
    def __init__(self, actions):
        self.actions, self.i = actions, 0

    def reset(self):
        self.i = 0

    def __call__(self, obs):
        self.i += 1
        return np.array(self.actions[min(self.i, len(self.actions)) - 1], float)


def on_paper(robot, cfg):
    img = robot.get_observation()["front"]
    return inside_fraction(detect_car(img, cfg["perception"]), detect_paper(img, cfg["perception"]))


def make(cfg, scene, **kw):
    robot, ex = setup(cfg, scene, **kw)
    # the simulated scene is laid out differently, so its joint range and stand position do not apply
    limits = Limits(robot.geo, cfg["eval"]["limits"] | {"min_y_m": -1.0}, [-180] * 5 + [0], [180] * 5 + [100])
    return robot, ex, limits


def test_good_policy_succeeds_and_car_is_put_back(cfg, scene):
    robot, ex, limits = make(cfg, scene)
    actions = []
    start = robot.car.copy()
    ex.on_frame = lambda obs, a: actions.append([a[f"{j}.pos"] for j in [*ARM, "gripper"]])
    ex.demonstrate()
    ex.on_frame = None
    robot.car = start
    assert on_paper(robot, cfg) < 0.1
    assert trial(ex, Replay(actions + [actions[-1]] * 60), limits, 40) == "finished"
    assert on_paper(robot, cfg) > 0.8
    let_go(ex)
    put_back(ex, np.random.default_rng(0))
    assert on_paper(robot, cfg) < 0.05


def test_car_still_in_hand_is_put_down(cfg, scene):
    robot, ex, limits = make(cfg, scene)
    actions = []
    ex.on_frame = lambda obs, a: actions.append([a[f"{j}.pos"] for j in [*ARM, "gripper"]])
    xy, axis, *_ = ex.look()
    ex.pick(xy, axis)
    ex.on_frame = None
    assert robot.held is not None and ex.holding()
    car = robot.car.copy()
    let_go(ex)
    assert np.linalg.norm(robot.car - car) < 0.03 and not ex.holding()
    assert robot.held is None and robot.min_z > 0.003
    assert np.abs(ex.arm() - HOME).max() < 6


def test_limits(cfg, scene):
    robot, ex, _ = make(cfg, scene)
    limits = Limits(robot.geo, cfg["eval"]["limits"], LOW, HIGH)
    state = np.array([*HOME, 5.0])
    out = limits(state + [40, 0, 0, 0, 0, 90], state)
    assert np.allclose(out - state, [4, 0, 0, 0, 0, 15])  # slowed down
    with pytest.raises(Aborted, match="number"):
        limits(np.full(6, np.nan), state)


def test_policy_pushing_into_the_table_is_stopped(cfg, scene):
    robot, ex, limits = make(cfg, scene)
    with pytest.raises(Aborted, match="below the table"):
        trial(ex, Replay([[*robot.geo.ik(0.2, 0.0, -0.04, 75), 5]]), limits, 10)
    assert robot.min_z > -0.02


def test_blocked_policy_is_stopped(cfg, scene):
    robot, ex, limits = make(cfg, scene, blocked=True)
    with pytest.raises(Aborted, match="blocked"):
        trial(ex, Replay([[60, -61, 93, 58, 2, 5]]), limits, 10)


def test_time_limit(cfg, scene):
    robot, ex, limits = make(cfg, scene)
    assert trial(ex, Replay([[*HOME, 5]]), limits, 3) == "time limit"


def test_car_left_in_the_hand_at_home_is_put_down(cfg, scene):
    robot, ex, _ = make(cfg, scene)
    xy, axis, *_ = ex.look()
    ex.pick(xy, axis)
    ex.joints_to(HOME)
    put_back(ex, np.random.default_rng(0))
    assert robot.held is None and on_paper(robot, cfg) < 0.05
