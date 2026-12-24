"""Pull the paper, and with it the camera stand and whatever lies on it, towards the arm in small strokes.

The closed fingertips press lightly on the sheet; after every stroke the wood grain tells how the camera has moved and the
calibration follows. Usage: python tools/tow_paper.py --strokes 1 --step 0.015 [--start X Y] [--angle DEG]
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from orange_car import cameras  # noqa: E402
from orange_car.auto import connect  # noqa: E402
from orange_car.cli import OUT, save_rgb  # noqa: E402
from orange_car.config import load  # noqa: E402
from orange_car.expert import CLOSED, HOVER_Z, Expert, Stop  # noqa: E402
from orange_car.geometry import Geometry  # noqa: E402
from orange_car.perception import detect_car, detect_paper  # noqa: E402

PITCH = 60.0


def stroke(ex: Expert, start, end, depth: float) -> None:
    ik = lambda xy, z: ex.geo.ik(*xy, z, PITCH)  # noqa: E731
    n = max(20, int(np.linalg.norm(end - start) / 0.015 * ex.fps))
    down = [ik(start, z) for z in np.linspace(0.012, depth, 30)]
    slide = [ik(start + (end - start) * i / n, depth) for i in range(1, n + 1)]
    up = [ik(end, z) for z in np.linspace(depth, HOVER_Z, 45)]
    ex.joints_to(ik(start, HOVER_Z), CLOSED, deg_s=40)
    ex.settle(0.6)
    ex.path([ik(start, z) for z in np.linspace(HOVER_Z, 0.012, 45)])
    ex.settle(0.6)
    bias = ex.bias.copy()
    for q in down + slide + up:
        ex.tick(q, CLOSED)
        ex.bias = bias.copy()  # do not learn to press harder
    ex.home()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--strokes", type=int, default=1)
    p.add_argument("--step", type=float, default=0.015)
    p.add_argument("--start", type=float, nargs=2, default=(0.245, -0.115))
    p.add_argument("--angle", type=float, default=180.0, help="direction of the pull (deg, world frame; 180 = towards the base)")
    p.add_argument("--depth", type=float, default=-0.006)
    a = p.parse_args()
    cfg = load()
    robot = connect(cfg, cameras.resolve(cfg))
    ex = None
    try:
        ex = Expert(robot, Geometry.load(), cfg)
        ex.home()
        start = np.array(a.start)
        end = start + a.step * np.array([np.cos(np.radians(a.angle)), np.sin(np.radians(a.angle))])
        for n in range(a.strokes):
            paper = detect_paper(ex.obs["front"], cfg["perception"])
            u, v = ex.geo.project(np.array([*start, 0.0]))
            if paper is None or cv2.pointPolygonTest(np.asarray(paper.hull, np.float32), (float(u), float(v)), True) < 12:
                raise Stop("the finger would not land on the paper")
            stroke(ex, start, end, a.depth)
            slide = ex.relocate()
            if slide is None:
                raise Stop("cannot tell how the camera has moved")
            car = detect_car(ex.obs["front"], cfg["perception"])
            xy = ex.geo.to_table(car.center, 0.02)[:2] if car else np.array([np.nan, np.nan])
            print(f"stroke {n + 1}: camera and paper moved {slide['mm']:.0f} mm, {slide['deg']:+.1f} deg (fit {slide['residual_mm']:.1f} mm); "
                  f"car at {xy.round(3)}, {1000 * np.hypot(*xy):.0f} mm from the base", flush=True)
            save_rgb(OUT / "tow.jpg", ex.obs["front"])
    except Exception as e:
        print(f"STOPPED: {type(e).__name__}: {e}", flush=True)
        if ex is not None:
            save_rgb(OUT / "tow.jpg", ex.obs["front"])
            ex.rescue()
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
