"""Draw the expert's plan on the live overhead image. Reads the arm and cameras; moves nothing."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from orange_car.cameras import grab, resolve
from orange_car.cli import OUT, save_rgb
from orange_car.config import load
from orange_car.expert import ARM, HOME, Expert, Stop
from orange_car.geometry import Geometry, shift_camera
from orange_car.perception import detect_car, detect_paper


def main() -> None:
    cfg = load()
    arm = SO101Follower(SO101FollowerConfig(port=cfg["robot"]["port"], id=cfg["robot"]["id"]))
    arm.bus.connect()
    state = arm.bus.sync_read("Present_Position", num_retry=5)
    arm.bus.disconnect(disable_torque=False)
    img = grab(resolve(cfg)["front"])

    class Still:
        def get_observation(self):
            return {f"{j}.pos": v for j, v in state.items()} | {"front": img}

    ex = Expert(Still(), Geometry.load(), cfg)
    print("pose", {j: round(state[j]) for j in ARM}, "largest move to start pose", round(np.abs(ex.arm() - HOME).max()), "deg")
    tip = ex.fingertip(130)
    print("fingertip", tip, "camera offset px", ex.camera_offset(130))
    geo = ex.geo if tip is None else shift_camera(ex.geo, ex.arm(), tip)
    ex.geo = geo
    car, paper = detect_car(img, cfg["perception"]), detect_paper(img, cfg["perception"])
    out = img.copy()
    dot = lambda X, c, r=6: cv2.circle(out, tuple(int(v) for v in geo.project(np.array(X))), r, c, 2)
    if car:
        print("car px", np.round(car.center), "world", geo.to_table(car.center, 0.02).round(3))
        cv2.polylines(out, [car.box.astype(int)], True, (0, 220, 0), 2)
    if paper:
        cv2.polylines(out, [paper.hull], True, (0, 120, 255), 2)
        try:
            t = ex.paper_target(paper)
            print("place at", t.round(3))
            dot((*t, 0.02), (255, 0, 0), 5)
            cv2.polylines(out, [ex.outline(t, np.degrees(np.arctan2(t[1], t[0]))).astype(int)], True, (255, 0, 0), 2)
            rng = np.random.default_rng(0)
            for _ in range(20):
                cv2.polylines(out, [ex.outline(*ex.table_target(paper, rng)).astype(int)], True, (0, 220, 220), 1)
        except Stop as e:
            print("PROBLEM:", e)
    save_rgb(OUT / "plan.jpg", out)


if __name__ == "__main__":
    main()
