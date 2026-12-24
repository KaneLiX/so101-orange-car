from pathlib import Path

import cv2
import numpy as np
import pytest

from orange_car.config import load

ASSETS = Path(__file__).parent / "assets"


@pytest.fixture(scope="session")
def cfg_now():
    """Settings of the present setup (matches overhead_side.png)."""
    return load()


@pytest.fixture(scope="session")
def cfg(cfg_now):
    """The same settings with the paper limit for the older photo, overhead_real.jpg, in which the lamp overexposed part of
    the sheet (there it looks like the lamp's reflection on the wood)."""
    fixed = {k: v for k, v in cfg_now["expert"].items() if k != "camera_y"}  # there the camera stood somewhere else
    return cfg_now | {"perception": cfg_now["perception"] | {"paper_below_table_a": 5}, "expert": fixed}


@pytest.fixture(scope="session")
def scene():
    """Real overhead photo: car on the table at the right, paper at the left."""
    return cv2.cvtColor(cv2.imread(str(ASSETS / "overhead_real.jpg")), cv2.COLOR_BGR2RGB)


def move_car(scene: np.ndarray, x: int, y: int) -> np.ndarray:
    """Cut the real car out of the photo and paste it with its top-left corner at (x, y)."""
    x0, y0, w, h = 532, 205, 78, 145
    out, patch = scene.copy(), scene[y0 : y0 + h, x0 : x0 + w].copy()
    out[y0 : y0 + h, x0 : x0 + w] = scene[y0 : y0 + h, x0 - w - 10 : x0 - 10]  # table texture
    # copy everything but the table (car = orange or dark/grey parts)
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(int)
    keep = ((lab[..., 1] >= 144) | (lab[..., 0] < 75) | (lab[..., 2] < 126)).astype(np.uint8)
    keep = cv2.morphologyEx(keep, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    out[y : y + h, x : x + w][keep] = patch[keep]
    return out
