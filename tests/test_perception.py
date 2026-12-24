import cv2
import numpy as np
import pytest
from conftest import ASSETS, move_car

from orange_car.perception import detect_car, detect_paper, inside_fraction


def test_real_scene(cfg, scene):
    car, paper = detect_car(scene, cfg["perception"]), detect_paper(scene, cfg["perception"])
    assert abs(car.center[0] - 571) < 15 and abs(car.center[1] - 280) < 15
    x = paper.hull.reshape(-1, 2)[:, 0]
    assert x.max() < 350  # must not leak onto the glossy table
    assert inside_fraction(car, paper) == 0


def test_car_on_paper(cfg, scene):
    img = move_car(scene, 180, 240)
    car, paper = detect_car(img, cfg["perception"]), detect_paper(img, cfg["perception"])
    assert inside_fraction(car, paper) > 0.95


def test_car_half_on_paper(cfg, scene):
    img = move_car(scene, 305, 240)
    f = inside_fraction(detect_car(img, cfg["perception"]), detect_paper(img, cfg["perception"]))
    assert 0.1 < f < 0.8


def test_dimmer_and_brighter_light(cfg, scene):
    for gain in (0.85, 1.1):
        img = np.clip(move_car(scene, 180, 240) * gain, 0, 255).astype(np.uint8)
        car, paper = detect_car(img, cfg["perception"]), detect_paper(img, cfg["perception"])
        assert car and paper and inside_fraction(car, paper) > 0.9, gain


def test_no_car(cfg, scene):
    img = scene.copy()
    img[200:355, 525:615] = scene[200:355, 430:520]
    assert detect_car(img, cfg["perception"]) is None


def test_side_view_with_glare_next_to_the_paper(cfg_now):
    img = cv2.cvtColor(cv2.imread(str(ASSETS / "overhead_side.png")), cv2.COLOR_BGR2RGB)
    paper, car = detect_paper(img, cfg_now["perception"]), detect_car(img, cfg_now["perception"])
    p = paper.hull.reshape(-1, 2)
    assert abs(p[:, 1].min() - 238) < 8 and p[:, 0].max() < 482 and p[:, 0].min() > 175
    assert abs(car.center[0] - 336) < 10 and inside_fraction(car, paper) == 0


def test_whole_car_is_found_on_the_paper(cfg_now):
    img = cv2.cvtColor(cv2.imread(str(ASSETS / "overhead_side_placed.png")), cv2.COLOR_BGR2RGB)
    a, b, c, _ = detect_car(img, cfg_now["perception"]).box
    assert max(np.linalg.norm(a - b), np.linalg.norm(b - c)) > 115  # not just the front half


@pytest.mark.parametrize("name", ["overhead_daylight.png", "overhead_daylight2.png", "overhead_daylight3.png"])  # different white balance
def test_daylight_without_lamp(cfg_now, name):
    img = cv2.cvtColor(cv2.imread(str(ASSETS / name)), cv2.COLOR_BGR2RGB)
    paper, car = detect_paper(img, cfg_now["perception"]), detect_car(img, cfg_now["perception"])
    p = paper.hull.reshape(-1, 2)
    assert abs(p[:, 1].min() - 237) < 8 and abs(p[:, 0].min() - 178) < 8 and p[:, 0].max() < 482
    assert abs(car.center[0] - 283) < 14 and inside_fraction(car, paper) > 0.95


def test_white_gripper_holding_the_car_is_not_paper(cfg_now):
    """The car hangs beside the sheet between white fingers: the outline must not reach around it."""
    img = cv2.cvtColor(cv2.imread(str(ASSETS / "overhead_held_beside.png")), cv2.COLOR_BGR2RGB)
    paper, car = detect_paper(img, cfg_now["perception"]), detect_car(img, cfg_now["perception"])
    assert paper.hull.reshape(-1, 2)[:, 1].min() > 230 and inside_fraction(car, paper) < 0.05
