"""`eval`: the trained policy does the task; the scripted expert only puts the car back between trials.

During a trial the policy sees nothing but the two camera images and the joint positions. The geometry
is used for the safety limits (which can only stop a trial, and then it counts as failed) and for resets.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .expert import ARM, HOME, HOVER_Z, Expert, GraspFailed, Recorder, Stop


class Aborted(Exception):
    """A safety limit ended the trial; it counts as a failure."""


class Limits:
    """Keeps policy commands inside the envelope of the demonstrations plus a margin."""

    def __init__(self, geo, cfg: dict, low, high):
        self.geo, self.c = geo, cfg
        self.low, self.high = np.asarray(low) - cfg["joint_margin_deg"], np.asarray(high) + cfg["joint_margin_deg"]
        self.low[5], self.high[5] = max(0, self.low[5]), min(100, self.high[5])
        self.last, self.stuck = None, 0

    def __call__(self, action, state) -> np.ndarray:
        if not np.isfinite(action).all():
            raise Aborted("policy output is not a number")
        c = self.c
        last = np.asarray(state) if self.last is None else self.last
        step = np.array([c["max_step_deg"]] * 5 + [c["max_step_gripper"]])
        out = np.clip(np.clip(action, self.low, self.high), last - step, last + step)
        for q, floor, what in ((state, c["min_height_m"], "hand"), (out, c["min_command_m"], "command")):
            p = self.geo.point(np.asarray(q)[:5])
            if p[2] < floor:
                raise Aborted(f"{what} {-1000 * p[2]:.0f} mm below the table surface")
            if p[1] < c["min_y_m"] + self.geo.stand_shift(c):
                raise Aborted(f"{what} too close to the camera stand")
        lag = np.abs(last - state)[:5].max()
        self.stuck = self.stuck + 1 if lag > 22 else 0
        if self.stuck > 15:
            raise Aborted(f"arm is {lag:.0f} deg behind its command: blocked")
        self.last = out
        return out


def load_policy(path: str, task: str, replan: int = 100):
    """`replan`: look again after this many steps; 1 = every step, blending all overlapping predictions (temporal ensembling).
    Returns (act, low, high): act(observation) -> joint targets; low/high = range of the demonstrated actions."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    config = PreTrainedConfig.from_pretrained(path)
    config.n_action_steps = replan
    config.temporal_ensemble_coeff = 0.01 if replan == 1 else None  # value from the ACT paper
    policy = ACTPolicy.from_pretrained(path, config=config).to("cuda").eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(path))
    stats = next(s for step in post.steps if (s := getattr(step, "stats", None)))["action"]
    low, high = (np.asarray(stats[k], float).ravel() for k in ("min", "max"))

    def act(obs: dict) -> np.ndarray:
        image = lambda v: torch.from_numpy(obs[v].copy()).permute(2, 0, 1).float() / 255  # noqa: E731
        batch = pre({"observation.state": torch.tensor([*(obs[f"{j}.pos"] for j in ARM), obs["gripper.pos"]], dtype=torch.float32),
                     "observation.images.front": image("front"), "observation.images.wrist": image("wrist"), "task": task})
        with torch.inference_mode():
            return post(policy.select_action(batch)).cpu().numpy().ravel().astype(float)

    act.reset = policy.reset
    return act, low, high


def trial(expert: Expert, act, limits: Limits, seconds: float) -> str:
    """One attempt. Ends when the arm is back at its start pose, at the time limit, or at a safety limit."""
    act.reset()
    limits.last, limits.stuck = None, 0
    clock, fps = expert.clock, expert.fps
    left, rest, tick = False, 0, clock.perf_counter()
    for _ in range(int(seconds * fps)):
        if expert.stop():
            raise Stop("stopped by the user")
        obs = expert.obs = expert.robot.get_observation()
        state = np.array([*expert.arm(), obs["gripper.pos"]])
        away = np.abs(state[:5] - HOME).max()
        left = left or away > 25
        rest = rest + 1 if left and away < 6 and state[5] < 10 else 0
        if rest > 0.8 * fps:
            return "finished"
        command = limits(act(obs), state)
        action = {f"{j}.pos": float(v) for j, v in zip([*ARM, "gripper"], command)}
        expert.robot.send_action(action)
        if expert.on_frame:
            expert.on_frame(obs, action)
        tick += 1 / fps
        if (delay := tick - clock.perf_counter()) > 0:
            clock.sleep(delay)
        else:
            tick = clock.perf_counter()
    return "time limit"


def let_go(expert: Expert) -> None:
    """After a trial: if the hand still holds the car, put it down where it is. Then go home."""
    expert.takeover()
    if expert.holding():
        xy, grip = expert.geo.point(expert.q)[:2], expert.grip
        try:
            pitch = expert.pitch_for(xy)
            expert.line_to((*xy, 0.018), None, m_s=0.05, pitch=pitch)
            expert.path([expert.q] * 15, grip + 32)
            expert.line_to((*xy, HOVER_Z), None, pitch=pitch)  # straight up, or the hand drags the car along
        except (GraspFailed, ValueError):
            print("  cannot lower the car here, opening the gripper in place", flush=True)
            expert.path([expert.q] * 15, grip + 32)
    up = expert.q.copy()
    up[1] = max(up[1] - 15, -61)  # lean back first, which lifts the hand
    expert.joints_to(up, deg_s=25)
    expert.home()


def put_back(expert: Expert, rng, tries: int = 5, move_paper: bool = False) -> None:
    """A trial only counts if the car starts completely beside the paper (checked by reset_scene)."""
    expert.put_down_held(rng)
    for n in range(tries):
        try:
            return expert.reset_scene(rng, move_paper)
        except GraspFailed as e:
            print(f"  putting the car back failed ({e})", flush=True)
            expert.path([expert.q] * 20, 60)
            expert.home()
    raise Stop("cannot put the car back: please place it on the table by hand")


def run(cfg: dict, index: dict[str, int], policy: str, root: Path, episodes: int, seed: int | None,
        replan: int = 100, move_paper: bool = False) -> dict[int, str]:
    """Runs the trials and records all of them, failures included. Returns {episode: reason} of aborted trials."""
    from lerobot.utils.keyboard_input import init_keyboard_listener

    from .auto import connect, open_dataset
    from .cli import OUT, save_rgb
    from .geometry import Geometry

    act, low, high = load_policy(policy, cfg["task"], replan)
    rng, aborted = np.random.default_rng(seed), {}
    robot = connect(cfg, index)
    listener, events = init_keyboard_listener()
    ds, expert, done = None, None, 0
    try:
        expert = Expert(robot, Geometry.load(), cfg, stop=lambda: events["stop_recording"] or (OUT / "STOP").exists())
        limits = Limits(expert.geo, cfg["eval"]["limits"], low, high)
        act(expert.obs)  # the first inference is slow: do it before anything moves
        expert.takeover()
        up = expert.q.copy()
        up[3] = min(up[3], 45)
        expert.joints_to(up, deg_s=25)
        expert.joints_to(HOME, deg_s=25)
        expert.home()
        print(expert.find_camera(OUT / "calib"), flush=True)
        limits.geo = expert.geo
        ds, features = open_dataset(cfg, robot, root, 0)
        recorder = Recorder(ds, features, cfg)
        while done < episodes:
            hot = max(robot.bus.sync_read("Present_Temperature", normalize=False, num_retry=5).values())
            if hot > 60:
                raise Stop(f"motor too warm ({hot} C)")
            put_back(expert, rng, move_paper=move_paper)
            expert.settle(0.3)
            expert.on_frame, t0 = recorder, time.time()
            try:
                how = trial(expert, act, limits, cfg["eval"]["episode_time_s"])
            except Aborted as e:
                how = f"safety limit: {e}"
                aborted[done] = "safety_limit"
            finally:
                expert.on_frame = None
            v = recorder.verdict() if recorder.log else None
            recorder.finish(True)
            save_rgb(OUT / "eval" / f"{done:02d}.jpg", expert.obs["front"])
            ok = v is not None and v.success and done not in aborted
            print(f"trial {done + 1}/{episodes}: {'SUCCESS' if ok else 'FAILED'} ({v.reason if v else 'no frames'}; {how}, {time.time() - t0:.0f} s, warmest motor {hot} C)", flush=True)
            done += 1
            let_go(expert)
            shift = expert.camera_offset(130)
            if shift is None or shift > 12:  # only the resets and the safety limits use the calibration, never the policy
                print(f"  {expert.find_camera(OUT / 'calib')}", flush=True)
                limits.geo = expert.geo
            elif expert.follow_camera(shift):
                limits.geo = expert.geo
    except Stop as e:
        print(f"STOPPED after {done} trials: {e}", flush=True)
        save_rgb(OUT / "eval_stop.jpg", robot.get_observation()["front"])
        if expert is not None:
            try:
                expert.rescue()
            except Stop as again:
                print(f"could not return home ({again}); torque will be released, support the arm", flush=True)
    finally:
        if ds is not None:
            if ds.has_pending_frames():
                ds.clear_episode_buffer()  # interrupted by the user: not a trial
            ds.finalize()
            (root / "aborted.json").write_text(json.dumps(aborted), encoding="utf-8")
        robot.disconnect()
        if listener is not None:
            listener.stop()
    print("arm released", flush=True)
    return aborted
