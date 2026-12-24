"""Train the small classifier that tells the car's bucket end from its rear (orange_car/heading.npy).

usage: python tools/train_heading.py FOLDER   with overhead pictures in FOLDER/left and FOLDER/right (where the bucket points)
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orange_car.config import load  # noqa: E402
from orange_car.perception import _side_view, detect_car  # noqa: E402

rows = []
for side in ("left", "right"):
    for file in sorted((Path(sys.argv[1]) / side).glob("*.png")):
        rgb = cv2.cvtColor(cv2.imread(str(file)), cv2.COLOR_BGR2RGB)
        view = _side_view(rgb, detect_car(rgb, load()["perception"]))[0]
        view = view if side == "right" else view[:, ::-1]
        for dx in (-1, 0, 1):
            for dy in (-0.6, 0, 0.6):
                for s in (0.94, 1, 1.06):
                    v = cv2.warpAffine(np.ascontiguousarray(view), np.float32([[s, 0, 12 * (1 - s) + dx], [0, s, 6 * (1 - s) + dy]]), (24, 12), borderMode=cv2.BORDER_REPLICATE)
                    rows.append((v - v[:, ::-1]).ravel())
x = np.array(rows)
w = x.T @ np.linalg.solve(x @ x.T + 30 * np.eye(len(x)), np.ones(len(x)))  # ridge regression: every row should give 1
np.save(Path(__file__).resolve().parents[1] / "orange_car" / "heading.npy", w.reshape(12, 24).astype(np.float32))
print(len(rows) // 27, "pictures, lowest score", round(float((x @ w).min()), 2))
