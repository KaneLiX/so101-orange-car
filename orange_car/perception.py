"""Colour-based detection of the orange car and the white paper in the overhead image.

This is NOT used to control the robot: the policy acts on raw pixels. It is an independent
referee that measures success, checks demonstrations and maps where the car was placed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Car:
    center: tuple[float, float]  # px
    area: int
    mask: np.ndarray  # uint8 0/255, full image size
    box: np.ndarray  # 4x2 rotated rectangle


@dataclass
class Paper:
    hull: np.ndarray  # Nx1x2 int32, convex outline
    area: float
    touches_border: bool


def _components(mask: np.ndarray, min_area: int):
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    order = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    return labels, [(i, stats[i], centers[i]) for i in order if stats[i, cv2.CC_STAT_AREA] >= min_area]


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2LAB)


def detect_car(rgb: np.ndarray, cfg: dict) -> Car | None:
    lab = _lab(rgb)
    # By daylight the wooden table itself is reddish: stay clear of its colour (the median of the image).
    min_a = max(cfg["car_min_a"], float(np.median(lab[::4, ::4, 1])) + cfg["car_above_table_a"])
    mask = cv2.inRange(lab, (30, min_a, cfg["car_min_b"]), (255, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # The dark cab and wheels split the body into several orange parts: bridge the gaps to group
    # them, but keep only true orange pixels in the final mask.
    joined = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55)))  # parts < 55 px apart
    labels, comps = _components(joined, cfg["car_min_area"])
    if not comps:
        return None
    best = max(comps, key=lambda c: int(np.count_nonzero(mask[labels == c[0]])))
    own = np.where(labels == best[0], mask, 0).astype(np.uint8)
    area = int(np.count_nonzero(own))
    if area < cfg["car_min_area"]:
        return None
    pts = cv2.findNonZero(own)
    rect = cv2.minAreaRect(pts)
    return Car(center=rect[0], area=area, mask=own, box=cv2.boxPoints(rect))


def _side_view(rgb: np.ndarray, car: Car) -> tuple[np.ndarray, np.ndarray]:
    """How orange the car is along its length: a 24x12 picture of it, turned so that the long axis runs to the right along the
    returned unit vector (px)."""
    a, b, c, _ = car.box
    along = b - a if np.linalg.norm(b - a) > np.linalg.norm(c - b) else c - b
    size = float(np.linalg.norm(along))
    e = along / size if along[0] > 0 else -along / size
    middle, scale = np.array(car.center), size / 100
    src = np.float32([middle, middle + 50 * scale * e, middle + 25 * scale * np.array([-e[1], e[0]])])
    turned = cv2.warpAffine(rgb, cv2.getAffineTransform(src, np.float32([[60, 30], [110, 30], [60, 55]])), (120, 60))
    orange = np.clip((cv2.cvtColor(turned, cv2.COLOR_RGB2LAB)[..., 1].astype(np.float32) - 140) / 40, 0, 1)
    return cv2.resize(cv2.GaussianBlur(orange, (9, 9), 0), (24, 12)), e


def bucket_direction(rgb: np.ndarray, car: Car) -> np.ndarray | None:
    """Unit vector (px) from the car's middle towards its bucket; None if in doubt. A linear classifier (tools/train_heading.py)
    compares the picture of the car with its mirror image."""
    view, e = _side_view(rgb, car)
    score = float(((view - view[:, ::-1]) * np.load(Path(__file__).with_name("heading.npy"))).sum())
    return None if abs(score) < 0.4 else e * np.sign(score)


def _grown(box: np.ndarray, px: float):
    """Size and angle of a rotated rectangle, enlarged by px on every side."""
    _, (w, h), angle = cv2.minAreaRect(box)
    return (w + 2 * px, h + 2 * px), angle


def detect_paper(rgb: np.ndarray, cfg: dict) -> Paper | None:
    """The paper is bright and clearly less reddish than the wood in the same image. Comparing it with the table, not with
    fixed limits, works by lamp light and by daylight, with a drifting white balance, and wherever the sheet lies; the
    lamp's reflection on the varnish keeps some of the wood's colour and is left out."""
    lab = _lab(rgb)
    wood = lab[::4, ::4].reshape(-1, 3)
    wood = wood[(wood[:, 0] > 40) & (wood[:, 0] < 120)]
    if len(wood) < 200:
        return None
    max_a = float(wood[:, 1].mean()) - cfg["paper_below_table_a"]
    mask = cv2.inRange(lab, (cfg["paper_min_l"], 0, 0), (255, max_a, cfg["paper_max_b"]))
    # Opening cuts thin bridges to other bright things (gripper, reflections).
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    labels, comps = _components(mask, 1)
    if not comps:
        return None
    sheet = labels == comps[0][0]
    hull = cv2.convexHull(cv2.findNonZero(sheet.astype(np.uint8)))
    # A car lying across a small sheet cuts it in two: join the parts it touches, but only if the result is as solid as a
    # sheet. A white gripper that holds the car beside the paper is not: its outline would enclose a lot of wood.
    car = detect_car(rgb, cfg)
    if car is not None:
        cover = cv2.fillConvexPoly(np.zeros_like(mask), cv2.boxPoints((car.center, *_grown(car.box, 12))).astype(np.int32), 1) > 0
        joined = cv2.connectedComponents(((mask > 0) | cover).astype(np.uint8))[1]
        whole = (joined == joined[sheet][0]) & (mask > 0)
        if np.count_nonzero(whole) > np.count_nonzero(sheet):
            outline = cv2.convexHull(cv2.findNonZero(whole.astype(np.uint8)))
            region = cv2.fillConvexPoly(np.zeros_like(mask), outline, 1) > 0
            if np.count_nonzero(region & (whole | cover)) > 0.95 * np.count_nonzero(region):
                sheet, hull = whole, outline
    if np.count_nonzero(sheet) < cfg["paper_min_area"]:
        return None
    # The convex hull fills in the car itself and anything lying across the sheet.
    h, w = mask.shape
    p = hull.reshape(-1, 2)
    border = bool((p[:, 0] <= 1).any() or (p[:, 1] <= 1).any() or (p[:, 0] >= w - 2).any() or (p[:, 1] >= h - 2).any())
    return Paper(hull=hull, area=float(cv2.contourArea(hull)), touches_border=border)


def detect_papers(frames, cfg: dict) -> list[Paper | None]:
    return [detect_paper(f, cfg) for f in frames]


def inside_fraction(car: Car, paper: Paper) -> float:
    region = np.zeros(car.mask.shape, np.uint8)
    cv2.fillConvexPoly(region, paper.hull, 255)
    return float(np.count_nonzero(car.mask & region)) / max(car.area, 1)


def draw(rgb: np.ndarray, car: Car | None, paper: Paper | None, text: str = "") -> np.ndarray:
    out = rgb.copy()
    if paper is not None:
        cv2.polylines(out, [paper.hull], True, (0, 120, 255), 2)
    if car is not None:
        cv2.polylines(out, [car.box.astype(np.int32)], True, (0, 220, 0), 2)
        cv2.circle(out, tuple(int(round(c)) for c in car.center), 4, (0, 220, 0), -1)
    if text:
        cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out
