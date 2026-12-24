"""`auto`: let the scripted expert collect demonstrations on the real arm (no leader arm needed)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .expert import HOME, Disturbance, Expert, GraspFailed, Recorder, Stop
from .geometry import Geometry


def connect(cfg: dict, index: dict[str, int]):
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.motors.feetech import FeetechMotorsBus
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    from .robot_entry import add_write_retries

    add_write_retries(FeetechMotorsBus)
    c = cfg["cameras"]
    cams = {v: OpenCVCameraConfig(index_or_path=index[v], width=c["width"], height=c["height"], fps=c["fps"], backend=700)
            for v in ("front", "wrist")}
    robot = SO101Follower(SO101FollowerConfig(port=cfg["robot"]["port"], id=cfg["robot"]["id"], cameras=cams))
    # Make "hold the present pose" the pending goal, so nothing jumps when torque comes on.
    robot.bus.connect()
    now = robot.bus.sync_read("Present_Position", normalize=False, num_retry=5)
    robot.bus.sync_write("Goal_Position", now, normalize=False)
    robot.bus.disconnect(disable_torque=False)
    robot.connect(calibrate=False)
    return robot


def open_dataset(cfg: dict, robot, root: Path, have: int):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets import LeRobotDataset
    from lerobot.utils.feature_utils import hw_to_dataset_features

    import av

    av.logging.set_libav_level(av.logging.ERROR)
    encoder = {"streaming_encoding": True, "rgb_encoder": RGBEncoderConfig(vcodec=cfg["dataset"]["vcodec"])}
    features = {**hw_to_dataset_features(robot.action_features, "action"),
                **hw_to_dataset_features(robot.observation_features, "observation")}
    if have:
        return LeRobotDataset.resume(cfg["dataset"]["repo_id"], root=root, **encoder), features
    return LeRobotDataset.create(cfg["dataset"]["repo_id"], cfg["cameras"]["fps"], root=root, robot_type=robot.name,
                                 features=features, **encoder), features


def run(cfg: dict, index: dict[str, int], root: Path, have: int, episodes: int, calibrate: str | None, speed: float, seed: int | None,
        trial: bool = False, vary: bool = False, move_paper: bool = False) -> None:
    from lerobot.utils.keyboard_input import init_keyboard_listener

    from .cli import OUT, save_rgb

    rng = np.random.default_rng(seed)
    robot = connect(cfg, index)
    listener, events = init_keyboard_listener()
    ds, expert = None, None
    try:
        expert = Expert(robot, Geometry.load(), cfg, stop=lambda: events["stop_recording"] or (OUT / "STOP").exists(), speed=speed)
        expert.spread = [] if vary else None
        gap = np.abs(expert.arm() - HOME).max()
        print(f"moving to the start pose (largest joint move {gap:.0f} deg)", flush=True)
        up = expert.q.copy()
        up[3] = min(up[3], 45)  # raise the hand first
        expert.joints_to(up, deg_s=25)
        expert.joints_to(HOME, deg_s=25)
        expert.home()
        if calibrate == "fine":
            expert.align(OUT / "calib")
        elif calibrate:
            expert.recalibrate(OUT / "calib", touch_only=calibrate == "touch")
        print(expert.find_camera(OUT / "calib"), flush=True)
        tip = expert.geo.project(expert.geo.fixed_tip(expert.arm()))
        print(f"joints {expert.arm().round(1)}, fingertip expected at {tip.round()}", flush=True)
        if episodes:
            ds, features = open_dataset(cfg, robot, root, have)
            recorder = Recorder(ds, features, cfg)
        expert.put_down_held(rng)
        saved = failed_in_row = 0
        placed_by_reset = False
        while saved < episodes:
            t0 = time.time()
            hot = robot.bus.sync_read("Present_Temperature", normalize=False, num_retry=5)
            if max(hot.values()) > 60:
                raise Stop(f"motor too warm: {hot}")
            try:
                xy, axis, car, paper = expert.look()
                from .perception import inside_fraction

                try:
                    expert.pitch_for(expert.grasp_point(xy, axis), axis + 90)
                    reachable = True
                except GraspFailed:
                    reachable = False
                if not reachable or (not placed_by_reset and inside_fraction(car, paper) > 0.1):
                    print("putting the car back on the table", flush=True)
                    expert.reset_scene(rng, move_paper)
                    placed_by_reset = True
                scene, shift = expert.look(), 0.0
                if vary:
                    shift = rng.uniform(-0.006, 0.006)
                    if rng.random() < 0.35:
                        expert.wander(rng)
                    expert.disturb = Disturbance(expert.geo, rng)
                expert.settle(0.3)
                expert.on_frame = recorder
                placed_by_reset = False
                expert.demonstrate(scene, shift)
                expert.on_frame = expert.disturb = None
                v = recorder.verdict()
            except GraspFailed as e:
                expert.on_frame = expert.disturb = v = None
                print(f"  attempt failed: {e}", flush=True)
                expert.path([expert.q] * 20, 60)
                expert.home()
            expert.check_empty()
            shift = expert.camera_offset(130)  # the arm is at its start pose again
            if shift is not None and shift > 12:
                v = None  # what was recorded no longer fits the calibration it was made with
                print(f"  the camera was moved during this attempt; {expert.find_camera(OUT / 'calib')}", flush=True)
            else:
                expert.follow_camera(shift)
            n_frames = len(recorder.log)
            save_rgb(OUT / "auto_last.jpg", robot.get_observation()["front"])
            keep = v is not None and v.success
            recorder.finish(keep or (trial and n_frames > 0))
            if keep:
                saved, failed_in_row = saved + 1, 0
                print(f"saved episode {have + saved - 1}  ({saved}/{episodes}, {n_frames / 30:.0f} s, cycle {time.time() - t0:.0f} s, warmest motor {max(hot.values())} C)", flush=True)
            else:
                failed_in_row += 1
                print(f"  discarded: {v.reason if v else 'no grasp'}", flush=True)
                if trial or failed_in_row >= 3:
                    raise Stop(f"{failed_in_row} failed attempt(s) in a row")
    except Stop as e:
        print(f"STOPPED: {e}", flush=True)
        save_rgb(OUT / "auto_stop.jpg", robot.get_observation()["front"])
        if expert is not None:
            try:
                expert.rescue()
            except Stop as again:
                print(f"could not return home ({again}); torque will be released, support the arm", flush=True)
    finally:
        if ds is not None:
            if ds.has_pending_frames():
                ds.save_episode() if trial else ds.clear_episode_buffer()
            ds.finalize()
        robot.disconnect()
        if listener is not None:
            listener.stop()
    print("arm released", flush=True)
