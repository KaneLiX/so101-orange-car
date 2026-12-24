"""The paper may lie anywhere: a simulated table whose sheet is a separate object that the held car can drag along."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from test_expert import Clock, SimRobot

from orange_car.expert import ARM, Expert
from orange_car.geometry import Geometry
from orange_car.perception import detect_car, detect_paper, inside_fraction

ASSETS = Path(__file__).parent / "assets"
CAR_IN_PATCH = 41.0  # deg, direction of the car in the cut-out photo
SHEET = np.array([[-0.09, -0.065], [0.09, -0.065], [0.09, 0.065], [-0.09, 0.065]])  # half a page (m)


class Table(SimRobot):
    """`follow`: share of the hand's way that the sheet follows while the held car is pressed on it."""

    def __init__(self, car, sheet, turn=0.0, follow=0.9):
        photo = cv2.cvtColor(cv2.imread(str(ASSETS / "overhead_daylight.png")), cv2.COLOR_BGR2RGB)
        self.wood = cv2.resize(photo[250:470, 485:635], (640, 480))
        self.patch = photo[235:355, 210:345]  # the car, lying on the paper
        lab = cv2.cvtColor(self.patch, cv2.COLOR_RGB2LAB)
        keep = ((lab[..., 1] > 150) | (lab[..., 0] < 100)).astype(np.uint8)
        self.keep = cv2.morphologyEx(keep, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        geo = Geometry.load(ASSETS / "geometry_daylight.json")
        super().__init__(geo, photo, (320, 100))
        self.car, self.sheet, self.turn = np.array(car, float), np.array(sheet, float), np.radians(turn)
        self.follow, self.before, self.shown = follow, None, None
        self.axis, self.jaw = 0.0, None  # direction of the car on the table (rad); it turns with the hand

    def corners(self):
        c, s = np.cos(self.turn), np.sin(self.turn)
        return SHEET @ np.array([[c, s], [-s, c]]) + self.sheet

    def on_sheet(self, xy):
        return cv2.pointPolygonTest(self.corners().astype(np.float32), tuple(float(v) for v in xy), False) >= 0

    def send_action(self, a):
        super().send_action(a)
        jaw = None
        if self.held is not None:
            u = self.geo.point(self.q, 0.01) - self.geo.point(self.q)
            jaw = np.arctan2(u[1], u[0])
            if self.jaw is not None:
                self.axis += jaw - self.jaw
        self.jaw = jaw
        tool = self.tool()[:2] if self.held is not None and self.tool()[2] < 0.0105 and self.on_sheet(self.car) else None
        if tool is not None and self.before is not None:
            self.sheet += self.follow * (tool - self.before)
        self.before = tool

    def get_observation(self):
        key = (*np.round(self.car, 3), *np.round(self.sheet, 3), round(self.axis, 2))
        if self.shown is None or self.shown[0] != key:
            img = self.wood.copy()
            quad = np.array([self.geo.project(np.array([*p, 0.0])) for p in self.corners()])
            cv2.fillConvexPoly(img, quad.round().astype(np.int32), (190, 200, 205))
            ahead = np.array([np.cos(self.axis), np.sin(self.axis)]) * 0.02
            u, v = self.geo.project(np.array([*self.car, 0.02]))
            du, dv = self.geo.project(np.array([*(self.car + ahead), 0.02])) - [u, v]
            h, w = self.keep.shape
            turn = cv2.getRotationMatrix2D((w / 2, h / 2), CAR_IN_PATCH - np.degrees(np.arctan2(dv, du)), 1.0)
            turn[:, 2] += [u - w / 2, v - h / 2]
            keep = cv2.warpAffine(self.keep.astype(np.uint8), turn, (640, 480), flags=cv2.INTER_NEAREST) > 0
            img[keep] = cv2.warpAffine(self.patch, turn, (640, 480))[keep]
            self.shown = (key, img)
        return {f"{j}.pos": float(v) for j, v in zip(ARM, self.q)} | {"gripper.pos": self.grip, "front": self.shown[1]}


def inside(robot, cfg):
    img = robot.get_observation()["front"]
    return inside_fraction(detect_car(img, cfg["perception"]), detect_paper(img, cfg["perception"]))


@pytest.mark.parametrize("sheet, turn, car", [((0.24, -0.04), 0, (0.18, 0.09)), ((0.20, 0.09), 25, (0.19, -0.06)),
                                              ((0.24, 0.03), -30, (0.17, -0.07))])
def test_places_the_car_wherever_the_paper_lies(cfg_now, sheet, turn, car):
    robot = Table(car, sheet, turn)
    Expert(robot, robot.geo, cfg_now, clock=Clock()).demonstrate()
    assert inside(robot, cfg_now) > 0.8


@pytest.mark.parametrize("follow", [0.9, 0.4, 0.0])
def test_reset_drags_the_paper_to_new_places(cfg_now, follow):
    robot = Table((0.18, 0.09), (0.24, -0.04), follow=follow)
    ex, rng, places = Expert(robot, robot.geo, cfg_now, clock=Clock()), np.random.default_rng(4), []
    for _ in range(5):
        ex.demonstrate()
        assert inside(robot, cfg_now) > 0.8
        ex.reset_scene(rng, move_paper=True)  # raises if the car is not beside the paper afterwards
        assert inside(robot, cfg_now) < 0.02
        places.append(robot.sheet.copy())
    if follow == 0.9:
        assert np.ptp(places, axis=0).max() > 0.05
    assert robot.min_z > -0.002 and robot.max_step < 5.5


@pytest.mark.parametrize("px, expected", [(0, "unchanged"), (20, "adapted"), (None, "calibrated again")])
def test_calibration_follows_the_camera(cfg_now, tmp_path, monkeypatch, px, expected):
    """Unmoved: keep the calibration. Slid a little: adapt it. Somewhere else: measure it again, without asking anybody."""
    photo = cv2.imread(str(ASSETS / "overhead_daylight.png"))
    monkeypatch.setattr("orange_car.expert.VIEW", tmp_path / "view.png")
    monkeypatch.setattr(Geometry, "save", lambda self, *a, **k: None)
    cv2.imwrite(str(tmp_path / "view.png"), photo)
    robot = Table((0.18, 0.09), (0.24, -0.04))
    ex, asked = Expert(robot, robot.geo, cfg_now, clock=Clock()), []
    now = photo if px is not None else cv2.rotate(photo, cv2.ROTATE_180)
    ex.obs["front"] = cv2.cvtColor(np.roll(now, px or 0, 1), cv2.COLOR_BGR2RGB)
    monkeypatch.setattr(ex, "recalibrate", lambda folder: asked.append(folder))
    monkeypatch.setattr(ex, "align", lambda folder: 1.0)
    before = ex.geo.p.copy()
    assert expected in ex.find_camera(tmp_path)
    assert bool(asked) == (px is None)
    if px == 20:
        assert 0.005 < np.linalg.norm(ex.geo.p[3:5] - before[3:5]) < 0.04
