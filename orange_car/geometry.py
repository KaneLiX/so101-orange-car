"""SO-101 kinematics and overhead-camera model, identified from observed fingertip positions.

World frame: origin on the table below the base rotation axis, x forward, y to the robot's left, z up (m).
Joint angles are LeRobot degrees; `offsets` map them to the zero pose of the SO-101 geometry.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ROOT

GEOMETRY = ROOT / "configs" / "geometry.json"
SHOULDER = (0.0304, 0.1166)  # m, lift axis in the arm plane
UPPER, LOWER, HAND = (0.028, 0.11257), (0.1349, 0.0052), 0.159
L1, L2 = np.hypot(*UPPER), np.hypot(*LOWER)
A1, A2 = np.arctan2(*UPPER), np.arctan2(LOWER[1], LOWER[0])
# Mechanical limits of this follower (deg) minus a margin.
LIMITS = np.array([[-78.0, 78.0], [-62.6, 61.0], [-93.0, 95.0], [-88.0, 88.0], [-175.0, 175.0]])

# camera rotation (3), position (3), focal/1000, joint offsets pan/lift/elbow/wrist (rad),
# lateral offset of the fixed finger (m), table height (m), radial distortion
N_PARAMS = 14
SIGMA = np.array([0.5, 0.5, 0.5, 0.2, 0.2, 0.2, 0.15, *np.radians([3, 3, 3, 3]), 0.01, 0.01, 0.15])


@dataclass
class Geometry:
    p: np.ndarray

    @classmethod
    def load(cls, path: Path = GEOMETRY) -> "Geometry":
        return cls(np.array(json.loads(path.read_text())["params"]))

    def save(self, path: Path = GEOMETRY, **info) -> None:
        path.write_text(json.dumps({"params": [round(float(x), 6) for x in self.p], **info}, indent=2))

    def stand_shift(self, cfg: dict) -> float:
        """How far (m, along y) the camera stand is from where the `min_y` limits were measured; it moves with the camera."""
        return float(np.clip(self.p[4] - cfg["camera_y"], -0.06, 0.06)) if "camera_y" in cfg else 0.0

    # --- arm -----------------------------------------------------------------------------------
    def plane(self, q: np.ndarray) -> tuple[np.ndarray, ...]:
        """Radius, height and pitch (rad, down positive) of the tool point for joints q[..., 5] in deg."""
        q = np.radians(q)
        a = q[..., 1] + self.p[8]
        b = a + q[..., 2] + self.p[9]
        g = b + q[..., 3] + self.p[10]
        r = SHOULDER[0] + UPPER[0] * np.cos(a) + UPPER[1] * np.sin(a) + LOWER[0] * np.cos(b) + LOWER[1] * np.sin(b) + HAND * np.cos(g)
        z = SHOULDER[1] - UPPER[0] * np.sin(a) + UPPER[1] * np.cos(a) - LOWER[0] * np.sin(b) + LOWER[1] * np.cos(b) - HAND * np.sin(g)
        return r, z - self.p[12], g

    def point(self, q: np.ndarray, lateral: float = 0.0) -> np.ndarray:
        """World position of the tool point, or of a point `lateral` m along the jaw axis."""
        q = np.asarray(q, float)
        r, z, g = self.plane(q)
        pan, roll = np.radians(q[..., 0]) + self.p[7], np.radians(q[..., 4])
        r = r + lateral * np.sin(roll) * np.sin(g)
        z = z + lateral * np.sin(roll) * np.cos(g)
        t = lateral * np.cos(roll)
        return np.stack([r * np.cos(pan) - t * np.sin(pan), -(r * np.sin(pan) + t * np.cos(pan)), z], -1)

    def fixed_tip(self, q: np.ndarray) -> np.ndarray:
        return self.point(q, self.p[11])

    def ik(self, x: float, y: float, z: float, pitch_deg: float, jaw_deg: float | None = None) -> np.ndarray:
        """Joints (deg) that put the tool point at (x, y, z). `jaw_deg`: direction of the jaw axis on
        the table (world angle, modulo 180). Raises ValueError when out of reach."""
        pan = np.arctan2(-y, x)
        g, r = np.radians(pitch_deg), np.hypot(x, y)
        dx = r - HAND * np.cos(g) - SHOULDER[0]
        dz = z + self.p[12] + HAND * np.sin(g) - SHOULDER[1]
        d = np.hypot(dx, dz)
        if not abs(L1 - L2) < d < L1 + L2:
            raise ValueError(f"out of reach: r={r:.3f} z={z:.3f} pitch={pitch_deg}")
        up = np.arctan2(dz, dx) + np.arccos((L1**2 + d**2 - L2**2) / (2 * L1 * d))
        fore = np.arctan2(dz - L1 * np.sin(up), dx - L1 * np.cos(up))
        a, b = np.pi / 2 - up - A1, -fore + A2
        roll = 0.0
        if jaw_deg is not None:
            # Jaw axis on the table = cos(roll) * right + sin(roll) * sin(pitch) * outward.
            rel = np.radians(jaw_deg) - (-pan - np.pi / 2)
            rel = (rel + np.pi / 2) % np.pi - np.pi / 2  # smallest rotation
            roll = np.arctan2(np.sin(rel) / np.sin(g), np.cos(rel))
        q = np.degrees([pan - self.p[7], a - self.p[8], b - a - self.p[9], g - b - self.p[10], roll])
        bad = (q < LIMITS[:, 0]) | (q > LIMITS[:, 1])
        if bad.any():
            raise ValueError(f"joint limits: r={r:.3f} z={z:.3f} pitch={pitch_deg} -> {q.round(1).tolist()}")
        return q

    # --- camera --------------------------------------------------------------------------------
    def _rotation(self) -> np.ndarray:
        w = self.p[:3]
        th = np.linalg.norm(w) + 1e-12
        k = w / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        rod = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
        return rod @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]])

    def project(self, X: np.ndarray) -> np.ndarray:
        table = np.array([0, 0, self.p[12]])
        Y = (np.asarray(X) + table - self.p[3:6]) @ self._rotation().T
        n = Y[..., :2] / Y[..., 2:]
        return np.array([320.0, 240.0]) + 1000 * self.p[6] * n * (1 + self.p[13] * (n**2).sum(-1, keepdims=True))

    def to_table(self, uv, z: float = 0.0) -> np.ndarray:
        """World point at height z above the table seen at pixel uv."""
        m = (np.asarray(uv, float) - [320, 240]) / (1000 * self.p[6])
        n = m.copy()
        for _ in range(10):
            n = m / (1 + self.p[13] * (n @ n))
        d = np.array([*n, 1.0]) @ self._rotation()
        c = self.p[3:6] - [0, 0, self.p[12]]
        return c + (z - c[2]) / d[2] * d


def shift_camera(geo: Geometry, q: np.ndarray, uv: np.ndarray) -> Geometry:
    """Slide the camera horizontally so that the fixed fingertip at joints q appears at pixel uv."""
    p = geo.p.copy()
    for _ in range(10):
        g = Geometry(p)
        r = uv - g.project(g.fixed_tip(q))
        J = np.zeros((2, 2))
        for i in range(2):
            d = p.copy()
            d[3 + i] += 1e-5
            J[:, i] = (Geometry(d).project(g.fixed_tip(q)) - g.project(g.fixed_tip(q))) / 1e-5
        p[3:5] += np.linalg.solve(J, r)
    return Geometry(p)


def relocate(geo: Geometry, X: np.ndarray, uv: np.ndarray) -> Geometry:
    """Rough camera pose after a big move, from >= 3 known world points; tries all four image orientations."""
    best = None
    for yaw in np.radians([0, 90, 180, -90]):
        prior = np.array([0.0, 0.0, yaw, 0.25, 0.0, geo.p[5]])
        p, lam = prior.copy(), 1e-2
        full = lambda c: Geometry(np.concatenate([c, geo.p[6:]]))
        res = lambda c: np.concatenate([(full(c).project(X) - uv).ravel() / 3, (c - prior) / [0.6, 0.6, 0.6, 0.2, 0.2, 0.1]])
        cost = float(np.sum(res(p) ** 2))
        for _ in range(200):
            r0 = res(p)
            J = np.stack([(res(p + 1e-6 * e) - r0) / 1e-6 for e in np.eye(6)], 1)
            H = J.T @ J
            trial = p + np.linalg.solve(H + lam * np.diag(np.diag(H)), -J.T @ r0)
            c = float(np.sum(res(trial) ** 2))
            p, cost, lam = (trial, c, lam / 2) if c < cost else (p, cost, min(lam * 4, 1e9))
        if best is None or cost < best[0]:
            best = (cost, full(p))
    return best[1]


def refine(start: Geometry, q: np.ndarray, uv: np.ndarray, px: float = 2.0, camera: float = 0.3,
           touch: np.ndarray | None = None, arm: float = 0.3) -> tuple[Geometry, np.ndarray]:
    """Fit all parameters to fixed-finger observations, staying near `start` (Levenberg-Marquardt).
    `touch`: joint positions at which the fingertip touched the table."""
    # The arm geometry hardly changes; the camera may have been moved (`camera` = how freely it is refitted).
    prior, sigma = start.p.copy(), SIGMA * arm
    sigma[:6] = SIGMA[:6] * camera

    def res(p):
        g = Geometry(p)
        parts = [(g.project(g.fixed_tip(q)) - uv).ravel() / px, (p - prior) / sigma]
        if touch is not None:
            parts.append(g.plane(touch)[1] / 0.0015)  # the fingertip was on the table here
        return np.concatenate(parts)

    p, lam = prior.copy(), 1e-2
    cost = float(np.sum(res(p) ** 2))
    for _ in range(60):
        r0 = res(p)
        J = np.stack([(res(p + 1e-6 * e) - r0) / 1e-6 for e in np.eye(N_PARAMS)], 1)
        H = J.T @ J
        trial = p + np.linalg.solve(H + lam * np.diag(np.diag(H)), -J.T @ r0)
        c = float(np.sum(res(trial) ** 2))
        p, cost, lam = (trial, c, lam / 2) if c < cost else (p, cost, min(lam * 4, 1e9))
    g = Geometry(p)
    return g, np.linalg.norm(g.project(g.fixed_tip(q)) - uv, axis=1)


def robust_refine(start: Geometry, q: np.ndarray, uv: np.ndarray, limit: float = 7.0, camera: float = 1.0, touch=None, arm: float = 0.3):
    """refine(), dropping the worst observation while it is a clear outlier. Returns geometry, errors, kept."""
    keep = np.arange(len(q))
    while True:
        # Leave-one-out finds the culprit: a wrong point spoils the fit of all the others.
        geo, err = refine(start, q[keep], uv[keep], camera=camera, touch=touch, arm=arm)
        if err.max() <= limit or len(keep) <= max(8, len(q) * 6 // 10):
            return geo, err, keep
        trials = []
        for i in range(len(keep)):
            rest = np.delete(keep, i)
            trials.append((float(np.sqrt((refine(start, q[rest], uv[rest], camera=camera, touch=touch, arm=arm)[1] ** 2).mean())), i))
        keep = np.delete(keep, min(trials)[1])


def move_camera(geo: Geometry, R: np.ndarray, t: np.ndarray) -> Geometry:
    """The camera slid over the table: a table point the old model placed at a is really at R a + t (R 2x2)."""
    Rz = np.eye(3)
    Rz[:2, :2] = R
    out = Geometry(geo.p.copy())
    out.p[3:6] = Rz @ geo.p[3:6] + [t[0], t[1], 0]
    axes = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]])
    M = geo._rotation() @ Rz.T @ axes.T
    angle = np.arccos(np.clip((np.trace(M) - 1) / 2, -1, 1))
    if angle > 1e-9:
        out.p[:3] = angle / (2 * np.sin(angle)) * np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    return out


def align_camera(geo: Geometry, q: np.ndarray, uv: np.ndarray, limit: float = 8.0) -> tuple[Geometry, np.ndarray, np.ndarray]:
    """Fine adjustment after move_camera from a few fingertip observations: only the camera's place and heading on the table
    and the finger's lateral offset. Four numbers cannot bend the model, so it also holds where no fingertip was seen (on the
    paper). Needs different wrist rolls to tell the finger offset from the camera. Returns geometry, errors, kept."""
    def moved(v):
        c, s = np.cos(v[0]), np.sin(v[0])
        out = move_camera(geo, np.array([[c, -s], [s, c]]), v[1:3])
        out.p[11] = geo.p[11] + v[3]
        return out

    def fit(rows):
        v, scale = np.zeros(4), np.array([0.1, 0.03, 0.03, 0.01])
        res = lambda v: np.concatenate([((g := moved(v)).project(g.fixed_tip(q[rows])) - uv[rows]).ravel() / 2, v / scale])  # noqa: E731
        for _ in range(15):
            r0 = res(v)
            J = np.stack([(res(v + 1e-6 * e) - r0) / 1e-6 for e in np.eye(4)], 1)
            v = v - np.linalg.lstsq(J, r0, rcond=None)[0]
        g = moved(v)
        return g, np.linalg.norm(g.project(g.fixed_tip(q[rows])) - uv[rows], axis=1)

    keep = np.arange(len(q))
    while True:
        out, err = fit(keep)
        if err.max() <= limit or len(keep) <= max(6, len(q) * 6 // 10):
            return out, err, keep
        worst = min(range(len(keep)), key=lambda i: (fit(np.delete(keep, i))[1] ** 2).mean())
        keep = np.delete(keep, worst)
