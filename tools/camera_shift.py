"""How far has the overhead camera moved over the table? Aligns the wood grain of two overhead images.

Usage: python tools/camera_shift.py [image] (default: a fresh one), compared with docs/images/setup_reference.jpg
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orange_car.config import load  # noqa: E402
from orange_car.geometry import Geometry  # noqa: E402
from orange_car.perception import detect_car, detect_paper  # noqa: E402


def read(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def table_mask(img, cfg):
    mask = np.full(img.shape[:2], 255, np.uint8)
    mask[:28] = 0
    mask[:200, :310] = 0  # arm
    paper, car = detect_paper(img, cfg["perception"]), detect_car(img, cfg["perception"])
    if paper:
        cv2.fillConvexPoly(mask, paper.hull, 0)
    if car:
        cv2.fillConvexPoly(mask, car.box.astype(np.int32), 0)
    return cv2.erode(mask, np.ones((25, 25), np.uint8))


def measure(now, ref, cfg, geo):
    """Motion of the camera in the table plane: (x m, y m, yaw deg, matches). `geo` belongs to `ref`."""
    sift = cv2.SIFT_create(4000, contrastThreshold=0.01)
    grey = [cv2.createCLAHE(3.0, (8, 8)).apply(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY)) for i in (now, ref)]
    (ka, da), (kb, db) = (sift.detectAndCompute(g, table_mask(i, cfg)) for g, i in zip(grey, (now, ref)))
    good = [a for a, b in cv2.BFMatcher().knnMatch(da, db, k=2) if a.distance < 0.8 * b.distance]
    # In table coordinates (as the unmoved camera would read them) the motion is rigid.
    a = np.array([geo.to_table(ka[m.queryIdx].pt)[:2] for m in good])
    b = np.array([geo.to_table(kb[m.trainIdx].pt)[:2] for m in good])
    best, rng = None, np.random.default_rng(0)
    for _ in range(4000):
        i, j = rng.choice(len(a), 2, replace=False)
        da_, db_ = a[j] - a[i], b[j] - b[i]
        if np.hypot(*da_) < 0.05 or abs(np.hypot(*da_) - np.hypot(*db_)) > 0.003:
            continue
        w = np.arctan2(db_[1], db_[0]) - np.arctan2(da_[1], da_[0])
        R = np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])
        ok = np.linalg.norm(a @ R.T + (b[i] - R @ a[i]) - b, axis=1) < 0.0025
        if best is None or ok.sum() > best.sum():
            best = ok
    ca, cb = a[best].mean(0), b[best].mean(0)
    U, _, Vt = np.linalg.svd((a[best] - ca).T @ (b[best] - cb))
    R = Vt.T @ np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, cb - R @ ca, int(best.sum()), len(a)


def describe(R, t, geo, at=(0.22, -0.12)):
    """Displacement of the paper at `at` (m), where the car is put down."""
    d = R @ np.array(at) + t - np.array(at)
    return 1000 * d, float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


if __name__ == "__main__":
    from orange_car import cameras

    cfg, geo = load(), Geometry.load()
    if len(sys.argv) > 1:
        now = read(sys.argv[1])
    else:
        now = cameras.grab(cameras.resolve(cfg)["front"], 640, 480)
    R, t, n, total = measure(now, read(ROOT / "docs" / "images" / "setup_reference.jpg"), cfg, geo)
    d, yaw = describe(R, t, geo)
    print(f"paper moved by x {d[0]:+.0f} mm, y {d[1]:+.0f} mm, turned {yaw:+.1f} deg ({n} of {total} wood-grain matches agree)")
