"""Slide the paper (and the camera stand standing on it) back to where docs/images/setup_reference.jpg shows it.

The closed fingertips press lightly on the sheet and push in small strokes; after each stroke the wood grain tells how far
it still is. Stops when a stroke makes things worse. Usage: python tools/push_paper_back.py [--strokes 6] [--dry]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from camera_shift import describe, measure, read  # noqa: E402

from orange_car.cli import OUT, save_rgb  # noqa: E402
from orange_car.config import load  # noqa: E402
from orange_car.expert import CLOSED, HOVER_Z, Expert, Stop  # noqa: E402
from orange_car.geometry import Geometry, move_camera  # noqa: E402

CONTACT = np.array([0.200, -0.097])  # where the finger presses, in the sheet's proper place (left part, away from the stand)
PITCH = 65.0


def stroke(ex: Expert, start, end, depth: float) -> None:
    """Press at start, slide to end, lift. The bias is frozen so that the arm does not learn to press harder."""
    ex.joints_to(ex.geo.ik(*start, HOVER_Z, PITCH), CLOSED, deg_s=40)
    ex.settle(0.6)
    ex.line_to((*start, 0.012), None, m_s=0.04, pitch=PITCH)
    ex.settle(0.6)
    bias = ex.bias.copy()
    down = [ex.geo.ik(*start, z, PITCH) for z in np.linspace(0.012, depth, 30)]
    n = max(20, int(np.linalg.norm(end - start) / 0.015 * ex.fps))
    slide = [ex.geo.ik(*(start + (end - start) * i / n), depth, PITCH) for i in range(1, n + 1)]
    up = [ex.geo.ik(*end, z, PITCH) for z in np.linspace(depth, HOVER_Z, 45)]
    for i, q in enumerate(down + slide + up):
        ex.tick(q, CLOSED)
        ex.bias = bias.copy()
        if i == len(down) + len(slide) // 2:
            save_rgb(OUT / "push_mid.jpg", ex.obs["front"])
    ex.home()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--strokes", type=int, default=1)
    p.add_argument("--step", type=float, default=0.015, help="longest stroke (m)")
    p.add_argument("--depth", type=float, default=-0.006)
    p.add_argument("--dry", action="store_true", help="only measure and print the first stroke")
    args = p.parse_args()
    from lerobot.utils.keyboard_input import init_keyboard_listener

    from orange_car import cameras
    from orange_car.auto import connect

    cfg, home_geo = load(), Geometry.load(OUT / "geometry_before_bump.json")
    ref = read(ROOT / "docs" / "images" / "setup_reference.jpg")

    def where(img):
        R, t, n, total = measure(img, ref, cfg, home_geo)
        d, yaw = describe(R, t, home_geo)
        print(f"paper is off by x {d[0]:+.0f} mm, y {d[1]:+.0f} mm, {yaw:+.1f} deg ({n}/{total} matches)", flush=True)
        if n < 12:
            raise Stop("cannot measure the position reliably")
        return R, t, float(np.hypot(*d) + 2 * abs(yaw))

    def plan(R, t):
        start = R @ CONTACT + t
        move = CONTACT - start
        return start, start + move * min(1, args.step / np.linalg.norm(move))

    if args.dry:
        R, t, _ = where(cameras.grab(cameras.resolve(cfg)["front"], 640, 480))
        a, b = plan(R, t)
        geo = move_camera(home_geo, R, t)
        for z in (HOVER_Z, args.depth):
            print("stroke", a.round(3), "->", b.round(3), "joints", geo.ik(*a, z, PITCH).round(), geo.ik(*b, z, PITCH).round())
        return
    robot = connect(cfg, cameras.resolve(cfg))
    listener, events = init_keyboard_listener()
    ex = None
    try:
        ex = Expert(robot, home_geo, cfg, stop=lambda: events["stop_recording"])
        ex.home()
        R, t, off = where(ex.obs["front"])
        ex.geo = move_camera(home_geo, R, t)
        xy, axis, car, _ = ex.look()
        if xy[1] < 0.03:
            print(f"moving the car away from {xy.round(3)}", flush=True)
            ex.pick(xy, axis)
            ex.place(np.array([0.2, 0.085]), None)
            ex.home()
        for n in range(args.strokes):
            R, t, off = where(ex.obs["front"])
            save_rgb(OUT / f"push_{n}.jpg", ex.obs["front"])
            if off < 6:
                print("close enough")
                break
            ex.geo = move_camera(home_geo, R, t)
            a, b = plan(R, t)
            print(f"stroke {n + 1}: {a.round(3)} -> {b.round(3)}", flush=True)
            stroke(ex, a, b, args.depth)
            _, _, after = where(ex.obs["front"])
            if after > off + 3:
                raise Stop("that made it worse")
        save_rgb(OUT / "push_end.jpg", ex.obs["front"])
    except Exception as e:
        print(f"STOPPED: {type(e).__name__}: {e}", flush=True)
        save_rgb(OUT / "push_end.jpg", robot.get_observation()["front"])
        if ex is not None:
            ex.rescue()
    finally:
        robot.disconnect()
        if listener is not None:
            listener.stop()


if __name__ == "__main__":
    main()
