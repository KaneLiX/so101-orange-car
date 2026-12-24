"""Scripted expert: locates the car with the overhead camera, puts it on the paper, records the episode,
then puts the car back at a random place. Replaces manual teleoperation for collecting demonstrations.

The expert needs the overhead geometry and colour thresholds; the policy trained on its data does not.
"""

from __future__ import annotations

import math
import time

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .geometry import Geometry, align_camera, move_camera, robust_refine, shift_camera
from .judge import Verdict, judge
from .perception import bucket_direction, detect_car, detect_paper, detect_papers, inside_fraction
from .view import camera_shift, table_slide

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
VIEW = Path(__file__).parents[1] / "configs" / "geometry_view.png"  # what the camera saw when it was calibrated
HOME = np.array([-5.0, -61.0, 93.0, 58.0, 2.0])  # folded, fingertips about 1 cm above the table
OPEN, CLOSED = 75.0, 3.0
GRASP_Z, HOVER_Z = 0.012, 0.075  # m above the table
CAR_TOP_Z = 0.02  # height at which the overhead camera sees the car's outline
PITCH = 75.0
PITCHES = (PITCH, 70.0, 65.0, 60.0, 55.0, 50.0, 45.0)  # flatter hand = longer reach
FAR_ROLL = 80.0  # deg: how far the wrist turns to reach over a far car (the camera cable limits it)
MAX_TILT = 12.0  # deg: a car gripped steeply and put down with a flat hand would stand on its tail
# Places where the closed fingers may touch the table during calibration (those near the car are skipped).
PROBES = [(0.243, 0.035), (0.24, 0.0), (0.23, 0.075), (0.2, 0.105), (0.17, 0.1), (0.2, -0.04), (0.17, -0.03), (0.2, 0.03)]
# Fingertip spots for self-calibration, high enough to pass over the car (unseen ones are skipped).
SPOTS = [(x, y, z) for z in (0.06, 0.09) for x, y in ((0.17, 0.03), (0.19, 0.0), (0.19, 0.075), (0.21, 0.045), (0.225, 0.0), (0.225, 0.09), (0.245, 0.05), (0.26, 0.015),
                                                 (0.285, 0.0), (0.28, -0.045), (0.25, -0.045), (0.21, -0.045))]
# The quick check after the camera slid: fewer spots, but with the wrist turned as for a grasp (roll in deg).
ALIGN_SPOTS = [(x, y, 0.065, roll) for x, y, roll in ((0.19, 0.0, 0), (0.225, 0.0, -70), (0.26, 0.015, 45), (0.285, 0.0, -75), (0.28, -0.045, 0), (0.25, -0.045, 70),
                                                     (0.21, -0.045, -45), (0.245, 0.0, 0), (0.265, -0.03, -60), (0.23, -0.03, 45), (0.2, -0.02, -75), (0.27, 0.0, 0))]
CAR_SIZE = (0.088, 0.038)  # m, length and width seen from above
REAR_GRIP = 0.005  # m; grip the car this far behind its middle
FINGER_GAP = 0.030  # distance fixed finger <-> car axis while descending
PRESS_Z = 0.006  # hand height while the held car drags the sheet (6 mm lower than it was gripped: light pressure)


class Stop(Exception):
    """Motion was stopped: by the user (Esc) or by a safety check."""


class GraspFailed(Exception):
    pass


class Disturbance:
    """Smooth random joint offsets that push the arm off its path while the recorded action stays the clean one, so the
    demonstrations also show how to come back (the idea of DART, Laskey et al. 2017). Zero close to the table."""

    SIZE = np.array([4.0, 3.5, 3.5, 4.0, 6.0])  # deg

    def __init__(self, geo, rng):
        self.geo, self.rng = geo, rng
        self.goal, self.raw, self.out, self.left = np.zeros(5), np.zeros(5), np.zeros(5), 0

    def __call__(self, q: np.ndarray) -> np.ndarray:
        if self.left <= 0:
            self.goal, self.left = self.rng.uniform(-1, 1, 5) * self.SIZE, int(self.rng.integers(12, 35))
        self.left -= 1
        self.raw = self.raw + 0.1 * (self.goal - self.raw)
        x, y, z = self.geo.point(q)
        offset = self.raw * np.clip((z - 0.03) / 0.04, 0, 1)
        if self.geo.point(q + offset)[2] < z:
            # Never lower than planned: a car hanging from the hand would push the paper, and the camera stand on it.
            offset[1:4] = 0
        if y < -0.07:  # never towards the camera stand
            offset[0] = min(offset[0], 0.0)
        self.out = self.out + 0.3 * (offset - self.out)  # no jumps
        return self.out


def orange_parts(wrist: np.ndarray) -> np.ndarray:
    """Mask of the car's orange parts in an RGB wrist picture."""
    lab = cv2.cvtColor(wrist, cv2.COLOR_RGB2LAB)
    mask = ((lab[..., 1] >= 155) & (lab[..., 2] >= 138)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    return np.isin(labels, [i for i in range(1, n) if stats[i, 4] > 400])


def held_level(before: np.ndarray, after: np.ndarray) -> bool:
    """Did the car stay level when it was lifted? RGB wrist pictures from just before and just after lifting. The camera moves with the
    fingers, so a firmly held car stays where it was in the picture. If it moved, it may be tilted a little, which does no harm; one that
    hangs by its end looks short. Checked with 153 recorded grips, in daylight and in lamp light."""

    ys, xs = np.where(orange_parts(before)[:400])
    if len(ys) > 800:
        (y0, y1), (x0, x1) = np.percentile(ys, (1, 99)).astype(int), np.percentile(xs, (1, 99)).astype(int)
        y0, y1, x0, x1 = max(30, y0), min(420, y1), max(30, x0), min(610, x1)
        b, a = (cv2.GaussianBlur(cv2.cvtColor(p, cv2.COLOR_RGB2GRAY), (5, 5), 0) for p in (before, after))
        if cv2.matchTemplate(a[y0 - 30 : y1 + 30, x0 - 30 : x1 + 30], b[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED).max() > 0.6:
            return True
    seen = orange_parts(after)
    rows = np.where(seen.sum(1) > 6)[0]
    return len(rows) > 0 and bool(rows[0] < 168 and seen.sum() > 17200)


class Expert:
    def __init__(self, robot, geometry: Geometry, cfg: dict, stop=lambda: False, speed: float = 1.0, clock=time):
        self.robot, self.geo, self.cfg, self.stop, self.clock = robot, geometry, cfg, stop, clock
        self.speed = speed
        self.fps = cfg["cameras"]["fps"]
        self.bias = np.zeros(5)
        self.stuck = 0
        self.place_fix = np.zeros(2)  # learned: where the car lands minus where it was aimed (m)
        self.follows = 0.0  # learned: share of the hand's way that the sheet follows when it is dragged
        self.spread = None  # set to [] to spread the car's start positions evenly (see table_target)
        self.disturb = None  # set to a Disturbance while recording varied demonstrations
        self.offset = np.zeros(5)
        self.on_frame = None  # callback(observation, action) while recording
        self.obs = robot.get_observation()
        self.q = self.arm()
        self.grip = self.obs["gripper.pos"]
        self.next_tick = clock.perf_counter()

    # --- low level -------------------------------------------------------------------------------
    @property
    def min_y(self) -> float:
        """The hand stays to the left of this line (m), clear of the camera stand."""
        return self.cfg["expert"]["min_y"] + self.geo.stand_shift(self.cfg["expert"])

    def arm(self) -> np.ndarray:
        return np.array([self.obs[f"{j}.pos"] for j in ARM])

    def tick(self, q: np.ndarray, grip: float) -> None:
        """One 30 Hz control step towards arm target q (deg) and gripper opening grip (%)."""
        if self.stop():
            raise Stop("stopped by the user")
        self.obs = self.robot.get_observation()
        error = self.q + self.offset - self.arm()  # previous target vs. where the arm is now
        # The servos' weak P control sags under gravity: slowly learn an offset that cancels it.
        self.bias = np.clip(self.bias + 0.04 * np.clip(error, -5, 5), -9, 9)
        self.stuck = self.stuck + 1 if np.abs(error).max() > 22 else 0
        if self.stuck > self.fps // 2:
            j = ARM[int(np.abs(error).argmax())]
            raise Stop(f"{j} is {np.abs(error).max():.0f} deg away from its target: blocked or collided")
        command = {f"{j}.pos": float(v) for j, v in zip(ARM, q + self.bias)} | {"gripper.pos": float(grip)}
        self.offset = self.disturb(np.asarray(q, float)) if self.disturb else np.zeros(5)
        self.robot.send_action(command | {f"{j}.pos": command[f"{j}.pos"] + float(o) for j, o in zip(ARM, self.offset)})
        if self.on_frame:
            self.on_frame(self.obs, command)
        self.q, self.grip = np.asarray(q, float), grip
        self.next_tick += 1 / self.fps
        delay = self.next_tick - self.clock.perf_counter()
        if delay > 0:
            self.clock.sleep(delay)
        else:
            self.next_tick = self.clock.perf_counter()

    def path(self, targets, grip: float | None = None) -> None:
        g0, g1 = self.grip, self.grip if grip is None else grip
        for i, q in enumerate(targets):
            self.tick(q, g0 + (g1 - g0) * (i + 1) / len(targets))

    def _profile(self, seconds: float) -> np.ndarray:
        n = max(2, int(math.ceil(seconds / self.speed * self.fps)))
        s = np.arange(1, n + 1) / n
        return s**3 * (10 - 15 * s + 6 * s * s)  # minimum jerk

    def joints_to(self, q: np.ndarray, grip: float | None = None, deg_s: float = 55.0) -> None:
        q0, dq = self.q.copy(), np.asarray(q) - self.q
        seconds = max(0.4, 1.9 * np.abs(dq).max() / deg_s)  # min-jerk peak speed = 1.9 x mean
        self.path([q0 + s * dq for s in self._profile(seconds)], grip)

    def line_to(self, xyz, jaw_deg: float | None, m_s: float = 0.09, grip: float | None = None, pitch: float = PITCH) -> None:
        """Straight tool path from the current tool point; the orientation blends along the way."""
        start = self.geo.point(self.q)
        end = np.asarray(xyz, float)
        q_end = self.geo.ik(*end, pitch, jaw_deg)
        g0 = math.degrees(self.geo.plane(self.q)[2])
        roll0 = self.q[4]
        steps = self._profile(max(0.4, 1.9 * np.linalg.norm(end - start) / m_s))
        targets = []
        for s in steps:
            q = self.geo.ik(*(start + s * (end - start)), g0 + s * (pitch - g0))
            q[4] = roll0 + s * (q_end[4] - roll0)
            targets.append(q)
        self.path(targets, grip)

    def settle(self, seconds: float = 0.8, tolerance: float = 1.2) -> None:
        for i in range(int(seconds * self.fps)):
            self.tick(self.q, self.grip)
            if i > 4 and np.abs(self.q + self.offset - self.arm()).max() < tolerance:
                break

    def home(self) -> None:
        self.joints_to(HOME, CLOSED + 2)
        self.settle(0.6)
        for _ in range(int(1.5 * self.fps)):  # an open jaw would be mistaken for the fixed fingertip
            if self.obs["gripper.pos"] < CLOSED + 5:
                break
            self.tick(self.q, self.grip)

    def check_empty(self) -> None:
        """At HOME with the gripper closed: stop if the car is stuck between the fingers. Going on would press it onto the
        paper and push the camera stand."""
        if self.obs["gripper.pos"] > CLOSED + 9:
            raise Stop("the car is stuck in the gripper")

    def takeover(self) -> None:
        """Continue from wherever the arm is now (after a stop, or after something else moved it)."""
        self.obs = self.robot.get_observation()
        self.q, self.grip = self.arm(), self.obs["gripper.pos"]
        self.bias[:] = 0
        self.offset, self.stuck = np.zeros(5), 0
        self.next_tick = self.clock.perf_counter()

    def rescue(self) -> None:
        """After a stop: give up the current target, then return home slowly."""
        self.stop, self.on_frame, self.disturb = (lambda: False), None, None
        self.takeover()
        self.grip = max(self.grip, 20.0)
        for _ in range(self.fps):
            self.tick(self.q, self.grip)
        up = self.q.copy()
        up[1] = max(up[1] - 15, -61)  # lean back first, which lifts the hand
        self.joints_to(up, deg_s=20)
        self.joints_to(HOME, deg_s=25)

    # --- scene -----------------------------------------------------------------------------------
    def look(self):
        """Where to grip the car (m), long-axis angle (deg) and the detections, from the current image."""
        self.settle(0.3)
        frames = []
        for _ in range(9):  # the camera's white balance flickers: take the sheet of medium size
            self.tick(self.q, self.grip)
            frames.append(self.obs["front"])
        car = detect_car(frames[-1], self.cfg["perception"])
        papers = sorted((p for p in detect_papers(frames, self.cfg["perception"]) if p is not None), key=lambda p: p.area)
        paper = papers[len(papers) // 2] if papers else None
        if car is None or paper is None:
            raise Stop(f"{'car' if car is None else 'paper'} not visible")
        a, b, c, _ = car.box
        if np.linalg.norm(a - b) > np.linalg.norm(b - c):
            ends = ((b + c) / 2, (a + car.box[3]) / 2)
        else:
            ends = ((a + b) / 2, (c + car.box[3]) / 2)
        e = [self.geo.to_table(p, CAR_TOP_Z) for p in ends]
        d = e[1] - e[0]
        xy = (e[0] + e[1])[:2] / 2
        bucket = bucket_direction(frames[-1], car)
        if bucket is not None:  # the engine makes the rear heavy: a car gripped in the middle or further ahead tips backwards
            ahead = (self.geo.to_table(np.array(car.center) + 20 * bucket, CAR_TOP_Z) - self.geo.to_table(car.center, CAR_TOP_Z))[:2]
            xy = xy - REAR_GRIP * ahead / np.linalg.norm(ahead)
        return xy, math.degrees(math.atan2(d[1], d[0])), car, paper

    @staticmethod
    def in_view(uv, margin: float) -> bool:
        uv = np.atleast_2d(uv)
        return bool(((uv > margin) & (uv < [640 - margin, 480 - margin])).all())

    def outline(self, xy, axis_deg: float) -> np.ndarray:
        """Pixels of the car's four corners if it stood at xy with its long axis along axis_deg."""
        a = math.radians(axis_deg)
        d, n = np.array([math.cos(a), math.sin(a)]) * CAR_SIZE[0] / 2, np.array([-math.sin(a), math.cos(a)]) * CAR_SIZE[1] / 2
        return np.array([self.geo.project(np.array([*(np.asarray(xy) + i * d + j * n), CAR_TOP_Z])) for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))])

    def paper_target(self, paper) -> tuple[np.ndarray, float]:
        """Where the car's centre should go, and how far (deg) the car is turned from pointing straight away from the base: the middle of the reachable part of the sheet, wherever that lies, clear of
        the camera cable. (It must follow the sheet, or the policy could learn a fixed place instead of looking.)"""
        lab = cv2.cvtColor(self.obs["front"], cv2.COLOR_RGB2LAB)
        dark = (lab[..., 0] < 90).astype(np.uint8)
        hull = np.asarray(paper.hull, np.float32).reshape(-1, 1, 2)
        best = None
        for v in range(20, 460, 10):
            for u in range(20, 620, 10):
                if cv2.pointPolygonTest(hull, (float(u), float(v)), True) < 25:
                    continue
                xy = self.geo.to_table((u, v), CAR_TOP_Z)[:2]
                if xy[1] < self.min_y or (xy - self.place_fix)[1] < self.min_y:
                    continue  # too close to the camera stand
                try:
                    pitch = self.pitch_for(xy - self.place_fix)
                except GraspFailed:
                    continue
                straight = math.degrees(math.atan2(xy[1], xy[0]))
                margin, turn, box = -np.inf, 0, None
                for t in (0, 15, -15, 30, -30):  # turned only where the sheet's edge is near
                    o = self.outline(xy, straight + t)
                    m = min(cv2.pointPolygonTest(hull, (float(a), float(b)), True) for a, b in o)
                    if box is None or min(m, 12) - 0.2 * abs(t) > min(margin, 12) - 0.2 * abs(turn):
                        margin, turn, box = m, t, o
                region = np.zeros_like(dark)
                cv2.fillConvexPoly(region, box.astype(np.int32), 1)
                cable = float((dark & region).sum()) / max(1, int(region.sum()))
                score = -0.8 * abs(turn) + 4 * min(margin, 12) + 0.6 * min(margin, 60) - 60 * cable - 2 * (PITCH - pitch) - 200 * abs(np.hypot(*xy) - 0.21)
                if best is None or score > best[0]:
                    best = (score, xy, margin, turn)
        if best is None or best[2] < -12:
            raise Stop("no reachable spot on the paper")
        return best[1], best[3]

    def table_target(self, paper, rng, other=None) -> tuple[np.ndarray, float]:
        """Start position for the car. Random; while recording (`spread`) the one of several random ones that is farthest from all
        earlier ones, also close to the paper: v4 failed exactly where the random start positions had left a gap."""
        if self.spread is None:
            return self.random_target(paper, rng, other)
        new = [self.random_target(paper, rng, other, off=8) for _ in range(12)]
        far = lambda t: min((math.hypot(*(t[0] - o[0]), 0.03 * math.sin(math.radians(t[1] - o[1]))) for o in self.spread), default=0)  # noqa: E731
        self.spread.append(max(new, key=far))
        return self.spread[-1]

    def random_target(self, paper, rng, other=None, off: float = 20) -> tuple[np.ndarray, float]:
        """Random start position for the car, beside the paper, roughly pointing away from the arm.
        `other`: a second outline (px) to stay clear of, where the paper may be as well."""
        hulls = [np.asarray(h, np.float32).reshape(-1, 1, 2) for h in ([paper.hull] if other is None else [paper.hull, other])]
        low = max(-0.12, self.min_y + 0.045)
        for _ in range(600):
            xy = rng.uniform((0.15, low), (0.265, 0.14))
            axis = math.degrees(math.atan2(xy[1], xy[0])) + rng.uniform(-35, 35)
            box = self.outline(xy, axis)
            if np.linalg.norm(xy - self.geo.point(HOME)[:2]) < 0.075:
                continue  # not under the waiting hand
            border = np.concatenate([np.linspace(box[i], box[(i + 1) % 4], 5) for i in range(4)])
            if not self.in_view(box, 20) or max(cv2.pointPolygonTest(h, (float(a), float(b)), True) for h in hulls for a, b in border) > -off:
                continue  # keep the whole car in view and off the paper
            try:  # it must also be possible to pick it up again, from either side and slightly off target
                self.pitch_for(xy, axis + 90)
                u = self._jaw(xy, HOVER_Z, axis + 90, self.pitch_for(xy, axis + 90))
                for off in (-0.04, 0.04):
                    self.pitch_for(xy + off * u, axis + 90)
                return xy, axis
            except GraspFailed:
                continue
        raise Stop("no reachable start position beside the paper")

    # --- skills ----------------------------------------------------------------------------------
    def pitch_for(self, xy, jaw_deg: float | None = None, most: float = PITCH) -> float:
        """Steepest hand pitch (up to `most`) that reaches xy both at the grasp and at the hover height."""
        for pitch in PITCHES:
            if pitch > most:
                continue
            try:
                for z in (GRASP_Z, HOVER_Z):
                    self.geo.ik(*xy, z, pitch, jaw_deg)
                return pitch
            except ValueError:
                continue
        raise GraspFailed(f"({xy[0]:.3f}, {xy[1]:.3f}) is out of reach")

    def _jaw(self, xy, z, jaw_deg, pitch: float = PITCH) -> np.ndarray:
        q = self.geo.ik(*xy, z, pitch, jaw_deg)
        u = (self.geo.point(q, 0.01) - self.geo.point(q))[:2]
        return u / np.linalg.norm(u)

    def shifted(self, xy: np.ndarray, axis: float, shift: float) -> tuple[np.ndarray, float]:
        """Grasp point `shift` m along the car, and how far the car's centre then lies ahead of the hand."""
        a = math.radians(axis)
        d, ahead = np.array([math.cos(a), math.sin(a)]), xy / np.linalg.norm(xy)
        return xy + shift * d, -shift * float(np.sign(d @ ahead))

    def grasp_point(self, xy: np.ndarray, axis: float) -> np.ndarray:
        """Where the hand goes down to grip the car at xy: the open fixed finger stays clear of it."""
        jaw = axis + 90
        near = xy * min(1.0, 0.28 / np.linalg.norm(xy))  # only for the direction: the hand may reach a car whose centre it cannot
        return xy - self._jaw(near, HOVER_Z, jaw, self.pitch_for(near, jaw)) * (FINGER_GAP + self.geo.p[11])

    def reachable_grip(self, xy: np.ndarray, axis: float) -> np.ndarray | None:
        """The place on the car, as close to its middle as possible, where the arm can grip it."""
        for shift in (0.0, 0.012, -0.012, 0.024, -0.024):
            spot = self.shifted(xy, axis, shift)[0]
            try:
                self.pitch_for(self.grasp_point(spot, axis), axis + 90)
                return spot
            except GraspFailed:
                continue
        return None

    def pick(self, xy: np.ndarray, axis: float, lift: bool = True, most: float = PITCH) -> None:
        """Grip the car at xy, long axis along `axis`, with the hand no steeper than `most` if that is possible."""
        jaw, tool = axis + 90, self.grasp_point(xy, axis)
        if min(tool[1], xy[1]) < self.min_y - 0.02:
            raise Stop("the car is too close to the camera stand to fetch it: please move it by hand")
        try:
            pitch = self.pitch_for(tool, jaw, most)
        except GraspFailed:  # too close to the base for a flat hand
            pitch = self.pitch_for(tool, jaw)
        self.joints_to(self.geo.ik(*tool, HOVER_Z, pitch, jaw), OPEN)
        self.settle()
        above = self.obs.get("wrist")
        self.line_to((*tool, GRASP_Z), jaw, pitch=pitch)
        self.settle(0.6)
        self.close()
        before = self.obs.get("wrist")
        missed = self.obs["gripper.pos"] < 10
        if lift or missed:
            self.line_to((*tool, HOVER_Z), jaw, pitch=pitch)
            self.settle(0.3)
        if missed or self.obs["gripper.pos"] < 10:
            raise GraspFailed("gripper closed without the car")
        if lift and not self.level(before):
            self.line_to((*tool, GRASP_Z + 0.003), jaw, m_s=0.06, pitch=pitch)
            self.path([self.q] * 24, OPEN)
            self.line_to((*tool, HOVER_Z), jaw, pitch=pitch)
            self.check_upright(above)
            raise GraspFailed("the car hung from one end: put down again")

    def check_upright(self, above: np.ndarray) -> None:
        """Hand above the car again after putting it down: from the same height an overturned car shows its black underside, and
        less than half as much orange as before (`above`)."""
        self.settle(0.3)
        if orange_parts(self.obs["wrist"]).sum() < 0.6 * orange_parts(above).sum():
            raise Stop("the car has turned over: please put it on its wheels")

    def level(self, before: np.ndarray | None) -> bool:
        """After lifting: does the car lie level between the fingers? One gripped near its end swings down and would flip out of the
        hand when it touches the paper."""
        return before is None or held_level(before, self.obs["wrist"])

    def far_grip(self, xy: np.ndarray, axis: float) -> tuple[np.ndarray, float, float]:
        """For a car at the edge of the reach: wrist turned the other way round, so that the moving finger reaches over the car
        and the hand stays on the near side. Returns the hand's place, pitch and wrist roll."""
        for pitch in PITCHES:
            try:
                roll = self.geo.ik(*(xy * (1 - 0.03 / np.linalg.norm(xy))), HOVER_Z, pitch, axis + 90)[4] + 180
                if roll > FAR_ROLL + 35:  # the jaw would stand too far from square to the car
                    break
                q = self.geo.ik(*(xy * (1 - 0.03 / np.linalg.norm(xy))), GRASP_Z, pitch)
                q[4] = min(roll, FAR_ROLL)
                across = (self.geo.point(q, 0.01) - self.geo.point(q))[:2]
                tool = xy - across / np.linalg.norm(across) * (FINGER_GAP + 0.004 + self.geo.p[11])
                for z in (GRASP_Z, HOVER_Z):
                    self.geo.ik(*tool, z, pitch)
                return tool, pitch, float(q[4])
            except ValueError:
                continue
        raise GraspFailed(f"({xy[0]:.3f}, {xy[1]:.3f}) is out of reach")

    def pick_far(self, xy: np.ndarray, axis: float) -> None:
        tool, pitch, roll = self.far_grip(xy, axis)
        print(f"  the car is far away: reaching over it (wrist {roll:.0f} deg)", flush=True)

        def at(z):
            q = self.geo.ik(*tool, z, pitch)
            q[4] = roll
            return q

        self.joints_to(at(HOVER_Z), 92.0, deg_s=40)
        self.settle()
        above = self.obs.get("wrist")
        self.path([at(HOVER_Z + s * (GRASP_Z - HOVER_Z)) for s in self._profile(1.5)])
        self.settle(0.6)
        self.close()
        before = self.obs.get("wrist")
        self.path([at(GRASP_Z + s * (HOVER_Z - GRASP_Z)) for s in self._profile(1.5)])
        self.settle(0.3)
        if self.obs["gripper.pos"] < 10:
            raise GraspFailed("gripper closed without the car")
        if not self.level(before):
            self.path([at(HOVER_Z + s * (GRASP_Z + 0.003 - HOVER_Z)) for s in self._profile(1.5)])
            self.path([self.q] * 24, 92.0)
            self.path([at(GRASP_Z + 0.003 + s * (HOVER_Z - GRASP_Z - 0.003)) for s in self._profile(1.5)])
            self.check_upright(above)
            raise GraspFailed("the car hung from one end: put down again")

    def close(self) -> None:
        """Close until the gripper stalls on the car, then keep only a light squeeze (no overload)."""
        seen = []
        while len(seen) < 3 * self.fps:
            self.tick(self.q, max(CLOSED, self.grip - 2.0))
            seen.append(self.obs["gripper.pos"])
            # The gripper lags behind its command even in free air, so only "it has stopped" means contact.
            if len(seen) > 12 and seen[-7] - seen[-1] < 0.8 and (seen[-1] - self.grip > 8 or self.grip <= CLOSED):
                break
        self.grip = max(CLOSED, self.obs["gripper.pos"] - 14)
        for _ in range(6):
            self.tick(self.q, self.grip)

    def place(self, xy: np.ndarray, axis: float | None) -> None:
        jaw = None if axis is None else axis + 90
        pitch = self.pitch_for(xy, jaw)
        self.joints_to(self.geo.ik(*xy, HOVER_Z, pitch, jaw))
        self.settle(0.5)
        if self.obs["gripper.pos"] < 10:
            raise GraspFailed("car was lost on the way")
        self.line_to((*xy, GRASP_Z + 0.003), jaw, m_s=0.06, pitch=pitch)  # put it down gently
        self.settle(0.4)
        self.path([self.q] * 24, OPEN)  # fully: half-open fingers can catch the wheels and lift the car again
        self.settle(0.3)
        self.line_to((*xy, HOVER_Z), jaw, pitch=pitch)

    def demonstrate(self, scene=None, shift: float = 0.0) -> None:
        """The task itself, ending at HOME. Runs while recording. `scene`: result of an earlier look()."""
        xy, axis, _, paper = scene or self.look()
        grasp, ahead = self.shifted(xy, axis, shift)
        try:
            self.pitch_for(grasp, axis + 90)
        except GraspFailed:
            grasp, ahead = xy, 0.0
        target, turn = self.paper_target(paper)
        self.pick(grasp, axis, most=self.pitch_for(target - self.place_fix) + MAX_TILT)
        hand = target - self.place_fix
        for part in (1, 0.5, 0):  # compensate the off-centre grip as far as the arm can reach
            a = math.atan2(hand[1], hand[0]) + math.radians(turn)
            spot = hand - part * ahead * np.array([math.cos(a), math.sin(a)])
            put = math.degrees(math.atan2(spot[1], spot[0])) + turn if turn else None
            try:
                self.pitch_for(spot, None if put is None else put + 90)
                break
            except GraspFailed:
                continue
        self.place(spot, put)
        self.home()
        self.settle(0.5)
        car = detect_car(self.obs["front"], self.cfg["perception"])
        if car is not None:
            miss = self.geo.to_table(car.center, CAR_TOP_Z)[:2] - target
            if np.hypot(*miss) < 0.05:
                self.place_fix = np.clip(self.place_fix + 0.6 * miss, -0.035, 0.035)
            print(f"  landed {1000 * np.hypot(*miss):.0f} mm from the aim", flush=True)

    def holding(self) -> bool:
        """Squeeze lightly: an empty gripper closes, one with the car in it does not."""
        goal = max(CLOSED, self.obs["gripper.pos"] - 14)
        self.path([self.q] * 15, goal)
        for _ in range(3 * self.fps):
            if self.obs["gripper.pos"] < 12:
                return False
            before = self.obs["gripper.pos"]
            self.path([self.q] * 6, max(CLOSED, self.obs["gripper.pos"] - 14))
            if before - self.obs["gripper.pos"] < 0.8:
                return True
        return False

    def put_down_held(self, rng) -> None:
        """If the car is still in the hand (after an interrupted run), put it on the table."""
        if not self.holding():
            return
        print("the car is still in the hand: putting it on the table", flush=True)
        paper = detect_paper(self.obs["front"], self.cfg["perception"])
        if paper is None:
            raise Stop("paper not visible")
        xy, _ = self.table_target(paper, rng)
        self.place(xy, None)
        self.home()

    def wander(self, rng) -> None:
        """Move to a random waiting pose above the table with the gripper open, as after a missed attempt."""
        for _ in range(100):
            x, y, z = rng.uniform((0.16, -0.09, 0.055), (0.24, 0.1, 0.1))
            try:
                return self.joints_to(self.geo.ik(x, y, z, PITCH), rng.uniform(30, OPEN))
            except ValueError:
                continue

    def moved_outline(self, paper, d) -> np.ndarray:
        """Outline of the sheet (px) after sliding it by d (m)."""
        return np.array([self.geo.project(np.array([*(self.geo.to_table(p)[:2] + d), 0.0]))
                         for p in np.asarray(paper.hull, float).reshape(-1, 2)], np.float32)

    def plan_slide(self, paper, hand: np.ndarray, rng):
        """Random new place for the sheet, dragged there by a hand that starts at `hand`. Returns the way (m), the hand
        pitch, and a start position for the car that is beside the sheet whether it follows completely or not at all; once
        the sheet is known to follow, every other time also on the side it has just left. None if nothing suitable is found."""
        smallest = self.cfg["perception"]["paper_min_area"] + 9000  # px; the car may hide 9000 px of it
        trust = self.follows > 0.75 and rng.random() < 0.5
        tries = 0
        for _ in range(300):
            if tries >= 12:  # a big sheet leaves little room: do not search for minutes
                break
            r, a = rng.uniform(0.14, 0.25), rng.uniform(-0.8, 0.8)
            end = np.array([r * math.cos(a), r * math.sin(a)])
            way = end - hand
            if not 0.03 < np.linalg.norm(way) < 0.13 or end[1] < self.min_y:
                continue
            pitch = self.slide_pitch(hand, way)
            hull = cv2.convexHull(self.moved_outline(paper, way))
            seen = cv2.convexHull(np.clip(hull, 0, [639, 479]).astype(np.float32))
            if pitch is None or cv2.contourArea(seen) < max(smallest, 0.8 * cv2.contourArea(hull)):
                continue  # out of reach, or too much of the sheet would leave the image
            tries += 1
            try:
                there = replace(paper, hull=np.round(seen).astype(np.int32))
                self.paper_target(there)
                return (way, pitch, *(self.table_target(there, rng) if trust else self.table_target(paper, rng, seen)))
            except Stop:
                continue
        return None

    def slide_pitch(self, start, way) -> float | None:
        """Steepest pitch with which the hand can go straight from start to start + way, on the sheet and above it."""
        for pitch in PITCHES:
            try:
                for s in np.linspace(0, 1, 6):
                    for z in (PRESS_Z, HOVER_Z):
                        self.geo.ik(*(start + s * way), z, pitch)
                return pitch
            except ValueError:
                continue
        return None

    def slide(self, way: np.ndarray, pitch: float) -> None:
        """Press the held car on the sheet, drag it by `way` (m), and lift it."""
        start, bias = self.geo.point(self.q)[:2], self.bias.copy()
        g0, z0, roll = math.degrees(self.geo.plane(self.q)[2]), self.geo.point(self.q)[2], self.q[4]
        down = [(start, z0 + s * (PRESS_Z - z0), g0 + s * (pitch - g0)) for s in np.linspace(0, 1, 15)]
        across = [(start + s * way, PRESS_Z, pitch) for s in self._profile(max(0.6, 1.9 * np.linalg.norm(way) / 0.07))]
        for xy, z, g in down + across:
            q = self.geo.ik(*xy, z, g)
            q[4] = roll
            self.tick(q, self.grip)
            self.bias = bias.copy()  # do not learn to press harder
        self.line_to((*(start + way), HOVER_Z), None, pitch=pitch)
        self.settle(0.3)

    def reset_scene(self, rng, move_paper: bool = False) -> None:
        """Bring the car from wherever it is to a random start position. With `move_paper` a car that lies on the paper
        first drags the sheet to a random new place, so that nothing in the scene stays where it was."""
        xy, axis, car, paper = self.look()
        plan = None
        if move_paper and inside_fraction(car, paper) > 0.8:
            plan = self.plan_slide(paper, self.grasp_point(xy, axis), rng)
            if plan is None:
                print("  no suitable new place for the paper found: it stays", flush=True)
        target, new_axis = plan[2:] if plan else self.table_target(paper, rng)
        grip = self.reachable_grip(xy, axis)
        if grip is None:
            self.pick_far(xy, axis)
        else:
            self.pick(grip, axis, lift=plan is None, most=self.pitch_for(target, new_axis + 90) + MAX_TILT)
        if plan:
            self.slide(*plan[:2])
        self.place(target, new_axis)
        self.home()
        before = paper
        _, _, car, paper = self.look()  # it sometimes slips out of the hand on the way
        if plan:
            a, b = (self.geo.to_table(np.asarray(p.hull, float).reshape(-1, 2).mean(0))[:2] for p in (before, paper))
            hand = np.linalg.norm(plan[0])
            self.follows += 0.5 * (float((b - a) @ plan[0]) / hand**2 - self.follows)
            print(f"  the sheet moved by {1000 * np.linalg.norm(b - a):.0f} mm (hand: {1000 * hand:.0f} mm)", flush=True)
        if inside_fraction(car, paper) > 0.02:
            raise GraspFailed("the car did not leave the paper")

    # --- calibration -----------------------------------------------------------------------------
    def fingertip(self, search: int = 40, background: np.ndarray | None = None) -> np.ndarray | None:
        """Pixel of the closed fingertips against the dark table (lowest white point of the hand).
        `background`: an image with the hand elsewhere, to ignore glare and everything else that is static."""
        lab = cv2.cvtColor(self.obs["front"], cv2.COLOR_RGB2LAB)
        white = cv2.inRange(lab, (165, 110, 105), (255, 136, 138))
        if background is not None:
            change = cv2.absdiff(self.obs["front"], background).max(axis=2)
            white = cv2.inRange(lab, (125, 108, 100), (255, 138, 140)) & cv2.inRange(change, 40, 255)
            white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        paper = detect_paper(self.obs["front"] if background is None else background, self.cfg["perception"])
        if paper is not None:
            cv2.fillConvexPoly(white, cv2.convexHull(paper.hull), 0)
        q = self.arm()
        guess = self.geo.project(self.geo.fixed_tip(q))
        # Image direction in which the fingers point (outwards and down); the fingertip is the last white pixel along it.
        r, pitch = np.hypot(*self.geo.point(q)[:2]), self.geo.plane(q)[2]
        back = 0.03 * np.array([*(-np.cos(pitch) * self.geo.point(q)[:2] / r), np.sin(pitch)])
        ahead = guess - self.geo.project(self.geo.fixed_tip(q) + back)
        ahead /= np.linalg.norm(ahead)
        vv, uu = np.mgrid[0:480, 0:640]
        along = (uu - guess[0]) * ahead[0] + (vv - guess[1]) * ahead[1]
        across = (vv - guess[1]) * ahead[0] - (uu - guess[0]) * ahead[1]
        window = ((along > -30 - search) & (along < search) & (np.abs(across) < search)).astype(np.uint8) * 255
        n, labels, stats, _ = cv2.connectedComponentsWithStats(white & window)
        if n < 2:
            return None
        big = labels == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
        far = along[big].max()
        if big.sum() < 150 or far >= search - 1:
            return None
        edge = big & (along >= far - 3)
        middle = np.array([uu[edge].mean(), vv[edge].mean()])
        return middle + (far - along[edge].mean()) * ahead

    def camera_offset(self, search: int = 40) -> float | None:
        """At HOME: how far (px) the camera is from where it was calibrated (inf: too far to tell).
        Measured on the table's grain; without a reference image, on the fingertips."""
        if VIEW.exists():
            reference = cv2.cvtColor(cv2.imread(str(VIEW)), cv2.COLOR_BGR2RGB)
            shift, _ = camera_shift(self.obs["front"], reference, self.cfg)
            return float("inf") if shift is None else shift
        tip = self.fingertip(search)
        return None if tip is None else float(np.linalg.norm(tip - self.geo.project(self.geo.fixed_tip(self.arm()))))

    def relocate(self) -> dict | None:
        """At HOME, after paper and camera stand were pushed: adapt the calibration. None if they slid too far."""
        now = self.obs["front"]
        slide = table_slide(now, cv2.cvtColor(cv2.imread(str(VIEW)), cv2.COLOR_BGR2RGB), self.geo, self.cfg)
        if slide is None or slide[2]["mm"] > 150 or abs(slide[2]["deg"]) > 25:
            return None
        self.geo = move_camera(self.geo, *slide[:2])
        self.geo.save(source="earlier calibration, slide of the camera measured on the table's grain", **slide[2])
        cv2.imwrite(str(VIEW), cv2.cvtColor(now, cv2.COLOR_RGB2BGR))
        return slide[2]

    def follow_camera(self, shift: float | None) -> bool:
        """At HOME, `shift` = camera_offset(): follow a slide of a few mm at once. In the v4 test small slides added up until the
        scripted reset missed the car. True if the calibration was changed."""
        if shift is None or not 3 < shift <= 12 or not VIEW.exists() or not (slide := self.relocate()):
            return False
        print(f"  the camera has slid by {slide['mm']:.0f} mm: followed", flush=True)
        return True

    def find_camera(self, folder: Path) -> str:
        """At HOME: make the calibration fit the camera's present position, whatever happened to it. Unchanged: keep it;
        slid a little: adapt it; moved anywhere else: measure it again. Returns what was done."""
        moved = self.camera_offset(130)
        if moved is not None and moved <= 12:
            return f"camera unchanged ({moved:.1f} px)"
        if VIEW.exists() and (slide := self.relocate()):
            left = self.align(folder)
            return f"camera has slid by {slide['mm']:.0f} mm, {slide['deg']:.1f} deg: calibration adapted, fingertips within {left:.1f} px"
        self.recalibrate(folder)
        return "camera was moved: calibrated again"

    def align(self, folder: Path) -> float:
        """At HOME, calibration roughly right: show the fixed fingertip at a few places and make the camera fit them. Returns the
        median error (px)."""
        folder.mkdir(parents=True, exist_ok=True)
        empty, qs, uvs = self.obs["front"].copy(), [], []
        for n, (x, y, z, roll) in enumerate(ALIGN_SPOTS):
            q = self.geo.ik(x, y, z, self.pitch_for((x, y)))
            q[4] = roll
            guess = self.geo.project(self.geo.fixed_tip(q))
            if not self.in_view(guess, 20):
                continue
            self.joints_to(q, OPEN, deg_s=55)  # open: the moving finger is then out of the window
            self.settle(0.8)
            tip, guess = self.fingertip(35, empty), self.geo.project(self.geo.fixed_tip(self.arm()))
            shot = cv2.cvtColor(self.obs["front"], cv2.COLOR_RGB2BGR)
            cv2.drawMarker(shot, tuple(guess.astype(int).tolist()), (255, 0, 255), cv2.MARKER_CROSS, 14, 1)
            if tip is not None:
                cv2.circle(shot, tuple(tip.astype(int).tolist()), 4, (0, 255, 0), 1)
                qs.append(self.arm())
                uvs.append(tip)
            cv2.imwrite(str(folder / f"align{n:02d}.png"), shot)
            print(f"  roll {roll:+3d} at ({x:.3f}, {y:+.3f}): expected {guess.round().tolist()}, seen {None if tip is None else tip.round().tolist()}", flush=True)
        self.home()
        if len(qs) < 6:
            raise Stop(f"fingertip found at only {len(qs)} positions")
        q, uv = np.array(qs), np.array(uvs)
        geo, err, kept = align_camera(self.geo, q, uv)
        np.savez(folder / "align.npz", q=q, uv=uv, kept=kept, before=self.geo.p, after=geo.p)
        print(f"  {len(kept)} of {len(q)} fingertips used, error median {np.median(err):.1f} px, max {err.max():.1f} px", flush=True)
        if np.median(err) > 4:
            raise Stop("the fingertips do not fit the camera position")
        self.geo = geo
        geo.save(source="earlier calibration, camera slide measured on the table's grain and on the fingertips", points=len(kept),
                 median_error_px=round(float(np.median(err)), 2))
        return float(np.median(err))

    def recalibrate(self, folder: Path, touch_only: bool = False) -> None:
        """Full self-calibration with the fingertips; saves geometry and reference image."""
        folder.mkdir(parents=True, exist_ok=True)
        air = dict(np.load(folder / "air.npz")) if touch_only else None
        picture = lambda name, rgb: cv2.imwrite(str(folder / f"{name}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))  # noqa: E731
        geo, err, seen = self.calibrate(SPOTS, picture, lambda name, data: np.savez(folder / f"{name}.npz", **data), air)
        np.savez(folder / "points.npz", **seen)
        n = len(seen["kept"])
        print(f"calibration: {n} of {len(seen['q'])} points used, error median {np.median(err):.1f} px, max {err.max():.1f} px", flush=True)
        if np.median(err) > 5:
            raise Stop("calibration is not accurate enough")
        geo.save(source="self-calibration", points=n, median_error_px=round(float(np.median(err)), 2))
        self.geo = geo
        self.home()
        cv2.imwrite(str(VIEW), cv2.cvtColor(self.obs["front"], cv2.COLOR_RGB2BGR))

    def calibrate(self, spots, debug=lambda name, image: None, save=lambda name, data: None, air: dict | None = None):
        """At HOME find the camera's rough new position, then visit `spots` and refit everything.
        `air`: fingertip observations of an earlier run (camera not moved since), to skip that part.
        Returns the geometry, pixel errors and all observations."""
        tip = self.fingertip(search=130)
        if tip is None:
            raise Stop("fingertips not visible at the start pose")
        if air is None:
            self.geo = shift_camera(self.geo, self.arm(), tip)
        elif np.linalg.norm(tip - self.geo.project(self.geo.fixed_tip(self.arm()))) > 4:
            raise Stop("the camera has moved since the earlier calibration: run a full one")
        home_image = self.obs["front"].copy()
        qs, uvs = [self.arm()], [tip]
        for n, (x, y, z) in enumerate(spots if air is None else []):
            if not self.in_view(self.geo.project(np.array([x, y, z])), 20):
                continue
            self.joints_to(self.geo.ik(x, y, z, self.pitch_for((x, y))), CLOSED, deg_s=45)
            self.settle(1.0)
            guess = self.geo.project(self.geo.fixed_tip(self.arm()))
            tip = self.fingertip(110, home_image)
            shot = self.obs["front"].copy()
            cv2.circle(shot, tuple(guess.astype(int)), 7, (255, 0, 255), 2)
            if tip is not None:
                cv2.circle(shot, tuple(tip.astype(int)), 5, (0, 255, 0), 2)
                qs.append(self.arm())
                uvs.append(tip)
            debug(f"{n:02d}", shot)
            print(f"  ({x:.3f}, {y:.3f}, {z:.3f})  expected {guess.round().tolist()}  seen {None if tip is None else tip.round().tolist()}", flush=True)
        q, uv = (np.array(qs), np.array(uvs)) if air is None else (air["q"], air["uv"])
        if len(q) < 9:
            raise Stop(f"fingertip found at only {len(q)} positions")
        geo, errors, kept = robust_refine(self.geo, q, uv)
        if np.median(errors) > 5:
            return geo, errors, {"q": q, "uv": uv, "kept": kept}
        # Second pass: touch the bare table at a few places. That fixes the height exactly where it matters.
        save("air", {"q": q, "uv": uv, "kept": kept})
        self.geo, q, uv = geo, q[kept], uv[kept]
        touches = []
        for x, y in self.free_probes(geo, home_image)[:4]:
            contact = self.probe(x, y)
            tip = self.fingertip(60, home_image)
            shot = self.obs["front"].copy()
            if tip is not None:
                cv2.circle(shot, tuple(tip.astype(int)), 5, (0, 255, 0), 2)
            debug(f"touch{len(touches)}", shot)
            touches.append(contact)
            save("touch", {"touch": np.array(touches), "q": q, "uv": uv})
            print(f"  touched the table at ({x:.3f}, {y:.3f}): model height was {1000 * geo.plane(contact)[1]:+.0f} mm, tip {None if tip is None else tip.round().tolist()}", flush=True)
            if tip is not None:
                q, uv = np.vstack([q, contact]), np.vstack([uv, tip])
            self.line_to((x, y, HOVER_Z), None, pitch=62.0)
        if len(touches) < 3:
            raise Stop(f"only {len(touches)} free places to touch the table: move the car aside")
        touches = np.array(touches)
        geo, errors, kept = robust_refine(geo, q, uv, touch=touches, arm=1.0)
        print("  table height residuals (mm):", (1000 * geo.plane(touches)[1]).round(1).tolist())
        return geo, errors, {"q": q, "uv": uv, "kept": kept, "touch": touches}

    def free_probes(self, geo: Geometry, image: np.ndarray) -> list[tuple[float, float]]:
        """Probe places that are in view and at least ~3.5 cm away from the car's outline and the paper."""
        car, paper = detect_car(image, self.cfg["perception"]), detect_paper(image, self.cfg["perception"])
        outlines = ([car.box] if car else []) + ([paper.hull] if paper else [])
        free = []
        for x, y in PROBES:
            u, v = (float(c) for c in geo.project(np.array([x, y, 0.0])))
            gaps = [-cv2.pointPolygonTest(np.asarray(o, np.float32).reshape(-1, 1, 2), (u, v), True) for o in outlines]
            if self.in_view((u, v), 40) and min(gaps, default=99) > 42:
                free.append((x, y))
        return free

    def probe(self, x: float, y: float, deepest: float = -0.045, pitch: float = 62.0) -> np.ndarray:
        """Lower the closed fingers gently until the table stops them; returns the joints at contact."""
        self.joints_to(self.geo.ik(x, y, HOVER_Z, pitch), CLOSED, deg_s=45)
        self.line_to((x, y, 0.035), None, pitch=pitch)
        self.settle(0.8)
        frozen, lags, held = self.bias.copy(), [], 0
        for z in np.arange(0.035, deepest, -0.0006):  # 18 mm/s
            q = self.geo.ik(x, y, z, pitch)
            self.tick(q, CLOSED)
            self.bias = frozen.copy()  # do not learn to push harder
            lags.append(self.geo.plane(self.arm())[1] - z)
            if len(lags) > 30:
                # In free air the lag drifts slowly; on the table it climbs by up to 0.6 mm per step.
                held = held + 1 if lags[-1] - np.median(lags[-30:-12]) > 0.0022 else 0
                if held >= 4:
                    contact = self.arm()
                    self.q = contact.copy()  # stop pushing
                    self.settle(0.3)
                    return contact
        print("  probe lag (mm), every 5th step:", [round(1000 * float(v), 1) for v in lags[::5]], flush=True)
        raise Stop(f"no table found under ({x}, {y})")


class Recorder:
    """Writes accepted episodes to a LeRobot dataset; every episode is checked by the referee first."""

    def __init__(self, dataset, features, cfg: dict):
        self.ds, self.features, self.cfg = dataset, features, cfg
        self.log, self.wrist = [], []

    def __call__(self, obs: dict, action: dict) -> None:
        from lerobot.utils.feature_utils import build_dataset_frame

        self.ds.add_frame({**build_dataset_frame(self.features, obs, "observation"),
                           **build_dataset_frame(self.features, action, "action"), "task": self.cfg["task"]})
        self.log.append((obs["front"], [obs[f"{j}.pos"] for j in ARM]))
        self.wrist.append(cv2.resize(obs["wrist"], (320, 240)) if "wrist" in obs else np.zeros((240, 320, 3), np.uint8))

    def verdict(self) -> Verdict:
        step = max(1, round(self.cfg["cameras"]["fps"] / self.cfg["judge"]["sample_hz"]))
        idx = sorted({*range(0, len(self.log), step), len(self.log) - 1})
        frames = [self.log[i][0] for i in idx]
        return judge([detect_car(f, self.cfg["perception"]) for f in frames],
                     detect_papers(frames, self.cfg["perception"]),
                     np.array([self.log[i][1] for i in idx]), np.array(idx) / self.cfg["cameras"]["fps"], self.cfg["judge"])

    def finish(self, keep: bool) -> None:
        if keep:
            self.ds.save_episode()
        elif self.log:
            self.ds.clear_episode_buffer()
            self.film(Path(__file__).parents[1] / "outputs" / "rejected")
        self.log, self.wrist = [], []

    def film(self, folder: Path) -> None:
        """Small video of a discarded attempt, to find out what went wrong."""
        folder.mkdir(parents=True, exist_ok=True)
        size = (640, 240)
        out = cv2.VideoWriter(str(folder / time.strftime("%m%d_%H%M%S.mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 15, size)
        for (front, _), wrist in zip(self.log[::2], self.wrist[::2]):
            out.write(cv2.cvtColor(np.hstack([cv2.resize(front, (320, 240)), wrist]), cv2.COLOR_RGB2BGR))
        out.release()
