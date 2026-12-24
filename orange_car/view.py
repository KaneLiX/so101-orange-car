"""Has the overhead camera moved? Compares fixed marks on the table (wood grain, spots) with a reference image.

Works in any light as long as reference and current image were taken in roughly the same one: every mark is matched
by normalised correlation, so brightness and white balance do not matter. The paper is ignored, because the
camera stand stands on it and both slide together."""

import cv2
import numpy as np

from .perception import detect_car, detect_paper

PATCH = 14  # half size, px


def _grain(rgb: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.GaussianBlur(grey, (3, 3), 0) - cv2.GaussianBlur(grey, (0, 0), 8)


def camera_shift(now: np.ndarray, reference: np.ndarray, cfg: dict, search: int = 40) -> tuple[float | None, int]:
    """(median displacement of the marks in px, marks that agree). None if too few marks agree: moved far, or other light."""
    a, b = _grain(reference), _grain(now)
    mask = np.full(a.shape, 255, np.uint8)
    paper = detect_paper(reference, cfg["perception"])
    if paper is not None:
        cv2.fillConvexPoly(mask, cv2.convexHull(paper.hull), 0)
        mask = cv2.erode(mask, np.ones((2 * PATCH + 9,) * 2, np.uint8))
    mask[:220, :260] = 0  # the arm at its start pose, its cable and shadow
    m = PATCH + 2
    mask[:m], mask[-m:], mask[:, :m], mask[:, -m:] = 0, 0, 0, 0
    corners = cv2.goodFeaturesToTrack(np.clip(a * 3 + 128, 0, 255).astype(np.uint8), 60, 0.02, 25, mask=mask)
    moves = []
    for x, y in ([] if corners is None else corners.reshape(-1, 2).astype(int)):
        patch = a[y - PATCH : y + PATCH + 1, x - PATCH : x + PATCH + 1]
        x0, y0 = max(0, x - PATCH - search), max(0, y - PATCH - search)
        area = b[y0 : y + PATCH + search + 1, x0 : x + PATCH + search + 1]
        _, score, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED))
        if score > 0.6:
            moves.append((x0 + u - (x - PATCH), y0 + v - (y - PATCH)))
    if len(moves) < 6:
        return None, len(moves)
    moves = np.array(moves, float)
    middle = np.median(moves, axis=0)
    agree = int((np.linalg.norm(moves - middle, axis=1) < 6).sum())
    if agree < max(6, len(moves) / 2):
        return None, agree
    return float(np.linalg.norm(middle)), agree


def _marks(rgb: np.ndarray, cfg: dict):
    """SIFT features of the bare table: without the paper, the car and the arm at its start pose."""
    mask = np.full(rgb.shape[:2], 255, np.uint8)
    paper, car = detect_paper(rgb, cfg["perception"]), detect_car(rgb, cfg["perception"])
    for outline in ([paper.hull] if paper else []) + ([car.box.astype(np.int32)] if car else []):
        cv2.fillConvexPoly(mask, cv2.convexHull(outline), 0)
    mask = cv2.erode(mask, np.ones((21, 21), np.uint8))
    mask[:190, :230] = 0
    grey = cv2.createCLAHE(4.0, (8, 8)).apply(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    return cv2.SIFT_create(8000, contrastThreshold=0.005).detectAndCompute(grey, mask)


def table_slide(now: np.ndarray, reference: np.ndarray, geo, cfg: dict) -> tuple[np.ndarray, np.ndarray, dict] | None:
    """How the camera (with its stand, and perhaps the paper) has slid on the table since `reference`, whose calibration is
    `geo`: rotation and translation (m) for geometry.move_camera, from the wood grain. None if that is not certain."""
    (ka, da), (kb, db) = _marks(now, cfg), _marks(reference, cfg)
    if da is None or db is None:
        return None
    pairs = [m[0] for m in cv2.BFMatcher().knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < 0.85 * m[1].distance]
    if len(pairs) < 40:
        return None
    a = np.array([geo.to_table(ka[m.queryIdx].pt)[:2] for m in pairs], np.float32)
    b = np.array([geo.to_table(kb[m.trainIdx].pt)[:2] for m in pairs], np.float32)
    fit, inliers = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=0.003, maxIters=20000, confidence=0.9999)
    if fit is None:
        return None
    good, scale = inliers.ravel().astype(bool), float(np.hypot(*fit[:, 0]))
    # Chance matches never agree on the scale: 1 means the camera is still at the same height. With very many matches chance is
    # excluded; a larger slide then shows small errors of the calibration, which the fingertip check corrects.
    if good.sum() < 40 or abs(scale - 1) > (0.03 if good.sum() >= 150 else 0.015) or np.ptp(a[good], axis=0).min() < 0.08:
        return None
    ca, cb = a[good].mean(0), b[good].mean(0)
    u, _, vt = np.linalg.svd((a[good] - ca).T @ (b[good] - cb))
    rot = vt.T @ np.diag([1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    t = cb - rot @ ca
    centre = np.array([0.22, -0.12])  # about the middle of the sheet
    info = {"mm": float(1000 * np.linalg.norm(rot @ centre + t - centre)), "deg": float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))),
            "features": int(good.sum()), "residual_mm": float(1000 * np.median(np.linalg.norm(a[good] @ rot.T + t - b[good], axis=1)))}
    return rot, t, info
