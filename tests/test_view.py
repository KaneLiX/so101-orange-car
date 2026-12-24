from pathlib import Path

import cv2
import numpy as np
import pytest

from orange_car.config import load
from orange_car.expert import ALIGN_SPOTS
from orange_car.geometry import Geometry, align_camera, move_camera
from orange_car.view import camera_shift

ASSETS = Path(__file__).parent / "assets"


def image(name):
    return cv2.cvtColor(cv2.imread(str(ASSETS / name)), cv2.COLOR_BGR2RGB)


def test_same_view_with_another_white_balance():
    shift, marks = camera_shift(image("overhead_daylight.png"), image("overhead_daylight2.png"), load())
    assert shift < 2 and marks > 30


@pytest.mark.parametrize("px", [5, 15, 30])
def test_moved_camera_is_measured(px):
    shift, _ = camera_shift(np.roll(image("overhead_daylight.png"), px, 0), image("overhead_daylight2.png"), load())
    assert abs(shift - px) < 2


def test_moved_too_far_is_not_mistaken_for_unmoved():
    turn = cv2.getRotationMatrix2D((320, 900), 11, 1)
    img = cv2.warpAffine(image("overhead_daylight.png"), turn, (640, 480))
    assert camera_shift(img, image("overhead_daylight2.png"), load())[0] is None


def test_align_camera_finds_slide_and_finger_offset(cfg_now):
    """A few noisy fingertips, two of them wrong, seen with a turned wrist: the camera's place must also be right on the paper."""
    rng, old = np.random.default_rng(0), Geometry.load(ASSETS / "geometry_daylight.json")
    turn = np.radians(1.0)
    true = move_camera(old, np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]), np.array([0.009, -0.009]))
    true.p[11] += 0.006
    q = []
    for x, y, z, roll in ALIGN_SPOTS:
        q.append(old.ik(x, y, z, 60 if np.hypot(x, y) > 0.26 else 70))
        q[-1][4] = roll
    q = np.array(q)
    uv = true.project(true.fixed_tip(q)) + rng.normal(0, 1.0, (len(q), 2))
    uv[3] += [40, 5]
    uv[8] += [-5, 30]
    geo, err, kept = align_camera(old, q, uv)
    assert not {3, 8} & set(kept.tolist()) and np.median(err) < 2.5
    for spot in ([0.28, -0.13, 0], [0.2, 0.0, 0]):
        assert np.linalg.norm(geo.project(np.array(spot)) - true.project(np.array(spot))) < 5
    assert abs(geo.p[11] - true.p[11]) < 0.0025
