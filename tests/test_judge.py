import numpy as np
import pytest

from orange_car.judge import judge, wilson
from orange_car.perception import Car, Paper

CFG = {"min_inside": 0.8, "still_px": 4.0, "min_retreat_deg": 10.0}
PAPER = Paper(np.array([[[0, 0]], [[200, 0]], [[200, 200]], [[0, 200]]], np.int32), 40000.0, False)


def car(x, y):
    mask = np.zeros((240, 400), np.uint8)
    mask[y - 10 : y + 10, x - 10 : x + 10] = 255
    return Car((x, y), 400, mask, np.zeros((4, 2)))


def verdict(path, arm):
    cars = [None if p is None else car(*p) for p in path]
    return judge(cars, [PAPER] * len(path), np.array([[a] for a in arm], float), np.arange(len(path)) / 5, CFG)


CARRY = [(300, 100), (300, 100), (200, 100), (100, 100)]


@pytest.mark.parametrize(
    "path, arm, reason",
    [
        (CARRY + [(100, 100)] * 4, [0, 10, 20, 30, 30, 40, 50, 60], "placed"),
        (CARRY + [None, None, (101, 100)], [0, 10, 20, 30, 35, 50, 60], "placed"),  # hidden by the arm
        (CARRY + [(100, 100)] * 4, [0, 10, 20, 30, 30, 30, 31, 31], "not_released"),  # still held above it
        ([(300, 100)] * 6, [0, 10, 20, 30, 20, 0], "not_moved"),
        (CARRY[:2] + [(260, 180)] * 4, [0, 10, 20, 30, 50, 70], "off_paper"),
        (CARRY + [None] * 4, [0, 10, 20, 30, 40, 50, 60, 70], "car_not_visible"),
        ([None] * 5, [0] * 5, "car_not_visible"),
        ([(100, 100)] * 5, [0, 0, 0, 0, 0], "started_on_paper"),
        ([(100, 100), (100, 100), (150, 100), (150, 100)], [0, 10, 20, 40], "started_on_paper"),
    ],
)
def test_reasons(path, arm, reason):
    v = verdict(path, arm)
    assert (v.reason, v.success) == (reason, reason == "placed")


def test_retreating_arm_hides_half_the_car():
    half = car(100, 100)
    half.mask[:, :100] = 0
    half.area, half.center = 200, (105, 100)  # the visible part's centre is off by more than still_px
    cars = [car(*p) for p in CARRY] + [half, half, car(100, 100), car(100, 100)]
    v = judge(cars, [PAPER] * 8, np.array([[a] for a in (0, 10, 20, 30, 30, 40, 44, 45)], float), np.arange(8) / 5, CFG)
    assert v.reason == "placed"


def test_time_of_placement():
    assert verdict(CARRY + [(100, 100)] * 4, [0, 10, 20, 30, 30, 40, 50, 60]).placed_at_s == pytest.approx(0.6)


def test_wilson():
    lo, hi = wilson(16, 20)
    assert lo == pytest.approx(0.584, abs=2e-3) and hi == pytest.approx(0.919, abs=2e-3)
    assert wilson(0, 0) == (0.0, 1.0)
