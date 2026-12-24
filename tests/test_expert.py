"""Run the scripted expert against a simulated arm with lag and sag; the 'camera' shows the real photo
with the car pasted where the simulation says it is."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import move_car

from orange_car.evaluate import put_back
from orange_car.expert import ARM, HOME, Disturbance, Expert, Stop
from orange_car.geometry import Geometry
from orange_car.perception import detect_car, detect_paper, inside_fraction

GEO = Path(__file__).parent / "assets" / "geometry.json"  # fixed copy: configs/ changes with every calibration


class Clock:
    t = 0.0

    def perf_counter(self):
        return self.t

    def sleep(self, s):
        self.t += s


class SimRobot:
    def __init__(self, geo, scene, uv, blocked=False, slippery=False):
        self.geo, self.scene, self.blocked, self.slippery = geo, scene, blocked, slippery
        self.q, self.grip = HOME.copy(), 5.0
        self.car = geo.to_table(uv, 0.02)[:2]
        self.held, self.min_z, self.max_step, self.last, self.image = None, 1.0, 0.0, None, None

    reach = 0.03  # m from the car's centre at which closing the gripper grasps it
    table = -1.0  # height of a solid table, in the expert's (possibly wrong) coordinates

    def tool(self):
        return self.geo.point(self.q)

    def get_observation(self):
        uv = self.geo.project(np.array([*self.car, 0.02]))
        key = tuple(np.round(uv - [571 - 532, 280 - 205]).astype(int))
        if self.image is None or self.image[0] != key:
            self.image = (key, move_car(self.scene, *key))
        return {f"{j}.pos": float(v) for j, v in zip(ARM, self.q)} | {"gripper.pos": self.grip, "front": self.image[1]}

    def send_action(self, a):
        cmd = np.array([a[f"{j}.pos"] for j in ARM])
        if self.last is not None:
            self.max_step = max(self.max_step, np.abs(cmd - self.last).max())
        self.last = cmd
        if not self.blocked:
            q = self.q + 0.35 * (cmd - np.array([0, -2, -3, -1, 0]) - self.q)  # lag + sag
            if self.geo.point(q)[2] > self.table or self.geo.point(q)[2] > self.tool()[2]:
                self.q = q
        tool = self.tool()
        self.min_z = min(self.min_z, tool[2])
        near = np.linalg.norm(tool[:2] - self.car) < self.reach and tool[2] < 0.022
        stop = 30.0 if (near or self.held is not None) and not self.slippery else 0.0
        self.grip = max(stop, self.grip + 0.2 * (a["gripper.pos"] - self.grip))  # real grippers lag
        if self.held is None and near and self.grip <= stop + 0.1 and stop == 30.0 and a["gripper.pos"] < 24:
            self.held = self.car - tool[:2]
        elif self.held is not None and self.grip > 36:
            self.held = None
        if self.held is not None:
            self.car = tool[:2] + self.held


def setup(cfg, scene, uv=(470, 260), **kw):
    robot = SimRobot(Geometry.load(GEO), scene, uv, **kw)
    return robot, Expert(robot, robot.geo, cfg, clock=Clock())


def test_demonstrate_and_reset(cfg, scene):
    robot, ex = setup(cfg, scene)
    rng = np.random.default_rng(1)
    for _ in range(3):
        ex.demonstrate()
        img = robot.get_observation()["front"]
        assert inside_fraction(detect_car(img, cfg["perception"]), detect_paper(img, cfg["perception"])) > 0.8
        ex.reset_scene(rng)
        img = robot.get_observation()["front"]
        assert inside_fraction(detect_car(img, cfg["perception"]), detect_paper(img, cfg["perception"])) < 0.05
    assert robot.min_z > 0.003  # never pushes into the table
    assert robot.max_step < 4.5  # deg per 1/30 s: no jumps


def test_varied_demonstrations_still_succeed(cfg, scene):
    robot, ex = setup(cfg, scene)
    robot.reach = 0.04  # the car is 88 mm long: gripping it 20 mm off-centre works
    rng, inside = np.random.default_rng(3), []
    recorded = []
    for n in range(8):
        view = ex.look()
        if n % 2:
            ex.wander(rng)
        ex.disturb = Disturbance(ex.geo, rng)
        ex.on_frame = lambda obs, a: recorded.append(np.abs([a[f"{j}.pos"] - q for j, q in zip(ARM, robot.last)]).max())
        ex.demonstrate(view, rng.uniform(-0.02, 0.02))
        ex.disturb = ex.on_frame = None
        img = robot.get_observation()["front"]
        inside.append(inside_fraction(detect_car(img, cfg["perception"]), detect_paper(img, cfg["perception"])))
        put_back(ex, rng)  # retries, as on the robot: the simulated car does not turn, so it may touch the paper
    assert min(inside) > 0.8, inside
    assert max(recorded) > 2  # the recorded action differs from the disturbed one that was sent
    assert robot.min_z > 0.003 and robot.max_step < 5.5


@pytest.mark.parametrize("height", [-0.012, 0.0, 0.01])
def test_probe_finds_the_table(cfg, scene, height):
    robot, ex = setup(cfg, scene)
    robot.table = height
    contact = ex.probe(0.25, 0.0)
    assert abs(robot.geo.plane(contact)[1] - height) < 0.002


def test_blocked_arm_stops(cfg, scene):
    _, ex = setup(cfg, scene, blocked=True)
    with pytest.raises(Stop, match="blocked"):
        ex.demonstrate()


def test_user_stop(cfg, scene):
    _, ex = setup(cfg, scene)
    ex.stop = lambda: True
    with pytest.raises(Stop, match="user"):
        ex.demonstrate()


def test_geometry_refine_recovers_small_error():
    true = Geometry.load(GEO)
    q = np.array([true.ik(x, y, z, 75) for x in (0.16, 0.2, 0.24) for y in (0.0, 0.04, 0.08) for z in (0.03, 0.06)])
    off = Geometry(true.p.copy())
    off.p[7:9] += np.radians(1.0)
    from orange_car.geometry import refine

    fitted, err = refine(off, q, true.project(true.fixed_tip(q)))
    assert err.max() < 1.0


def test_recovers_from_moved_camera():
    from orange_car.geometry import refine, shift_camera

    old = Geometry.load(GEO)
    new = Geometry(old.p + np.array([0.06, -0.04, 0.05, 0.05, -0.04, 0.02] + [0] * 8))
    q = np.array([HOME] + [new.ik(x, y, z, 75) for x in (0.15, 0.19, 0.23) for y in (0.02, 0.06) for z in (0.06, 0.1)])
    uv = new.project(new.fixed_tip(q)) + np.random.default_rng(0).normal(0, 1, (len(q), 2))
    fitted, err = refine(shift_camera(old, q[0], uv[0]), q, uv, camera=1.0)
    spots = np.array([[0.18, 0.05, 0.02], [0.22, -0.05, 0.02], [0.24, 0.08, 0.02]])
    found = np.array([fitted.to_table(new.project(s), 0.02) for s in spots])
    assert np.abs(found - spots)[:, :2].max() < 0.006  # table positions right to within 6 mm


def test_hanging_car_is_noticed():
    from orange_car.expert import held_level

    def look(name):
        return cv2.cvtColor(cv2.imread(str(Path(__file__).parent / "assets" / name)), cv2.COLOR_BGR2RGB)

    assert held_level(look("held_1_before.jpg"), look("held_1_after.jpg"))
    assert not held_level(look("held_2_before.jpg"), look("held_2_after.jpg"))


def test_recording_spreads_the_start_positions():
    """Best-of-many choice: no start position close to an earlier one, unlike purely random ones."""
    expert = Expert.__new__(Expert)
    expert.random_target = lambda paper, rng, other=None, off=20: (rng.uniform((0.15, -0.1), (0.26, 0.14)), rng.uniform(-35, 35))
    nearest = lambda pts: min(np.linalg.norm(a - b) for i, a in enumerate(pts) for b in pts[:i])  # noqa: E731
    even, chance = [], []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        expert.spread = []
        even.append(nearest([expert.table_target(None, rng)[0] for _ in range(20)]))
        assert len(expert.spread) == 20
        expert.spread = None
        chance.append(nearest([expert.table_target(None, rng)[0] for _ in range(20)]))
    assert np.median(even) > 2 * np.median(chance)


def test_small_camera_slides_are_followed(monkeypatch):
    expert, done = Expert.__new__(Expert), []
    expert.relocate = lambda: done.append(1) or {"mm": 4.0}
    assert [expert.follow_camera(s) for s in (None, 1.0, 5.0, 13.0, float("inf"))] == [False, False, True, False, False]
    assert len(done) == 1
