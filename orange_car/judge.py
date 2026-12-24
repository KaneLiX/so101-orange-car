"""Decide from an episode's overhead video + joint positions whether the task succeeded.

Success = at the end the car lies on the paper AND it was released. An overhead camera cannot tell
"held above the paper" from "lying on it", so release is inferred from motion: once the car has come
to rest, the arm must move away while the car stays where it is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .perception import Car, Paper, inside_fraction


@dataclass
class Verdict:
    success: bool
    reason: str  # placed | not_released | off_paper | started_on_paper | not_moved | car_not_visible | paper_not_visible
    inside: float = 0.0
    start: tuple[float, float] | None = None
    end: tuple[float, float] | None = None
    placed_at_s: float | None = None


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def judge(cars: list[Car | None], papers: list[Paper | None], joints: np.ndarray, times: np.ndarray, cfg: dict) -> Verdict:
    """`joints` are arm joints in degrees (without gripper), one row per sampled frame."""
    seen = [i for i, c in enumerate(cars) if c is not None]
    if not seen or seen[-1] < len(cars) - 3:  # must be visible in one of the last 3 samples
        return Verdict(False, "car_not_visible", start=cars[seen[0]].center if seen else None)
    start, last = cars[seen[0]].center, cars[seen[-1]]
    # Arm, car and shade often hide part of the sheet, glare sometimes adds to it: neither the largest outline nor the
    # median is right, the upper quartile is. The sheet itself does not move during an episode.
    outlines = sorted((p for p in papers if p is not None), key=lambda p: p.area)
    if not outlines:
        return Verdict(False, "paper_not_visible", start=start, end=last.center)
    paper = outlines[(len(outlines) - 1) * 3 // 4]
    inside = inside_fraction(last, paper)
    base = {"inside": inside, "start": start, "end": last.center}
    if inside_fraction(cars[seen[0]], paper) >= cfg["min_inside"]:
        return Verdict(False, "started_on_paper", **base)  # car was not put back before the episode
    if inside < cfg["min_inside"]:
        moved = _dist(start, last.center) > 5 * cfg["still_px"]
        return Verdict(False, "off_paper" if moved else "not_moved", **base)

    # First sample since which the car has not moved. The retreating arm hides parts of the car, which shifts the
    # centre of what is visible; so test that all visible orange lies within the car's final outline instead.
    size = 2 * int(round(cfg["still_px"])) + 1
    outline = cv2.dilate(last.mask, np.ones((size, size), np.uint8))
    rest = seen[-1]
    for i in reversed(seen):
        if np.count_nonzero(cars[i].mask & ~outline) > 0.08 * cars[i].area:
            break
        rest = i
    retreat = float(np.abs(joints[rest:] - joints[rest]).max())
    if retreat < cfg["min_retreat_deg"]:
        return Verdict(False, "not_released", **base)
    return Verdict(True, "placed", placed_at_s=float(times[rest]), **base)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % confidence interval of a success rate; honest for the small n of robot trials."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)
