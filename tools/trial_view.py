"""Overview of the newest auto trial: a contact sheet of both cameras plus the gripper trace. Offline."""

import glob
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def frames(path: str) -> list[np.ndarray]:
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, img = cap.read()
        if not ok:
            return out
        out.append(cv2.resize(img, (400, 300)))


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(str(ROOT / "data" / "auto_trial_*")))[-1]
    views = [frames(sorted(glob.glob(f"{root}/videos/*{v}*/**/*.mp4", recursive=True))[-1]) for v in ("front", "wrist")]
    n, rows = min(map(len, views)), []
    idx = np.linspace(0, n - 1, 12).astype(int)
    for a in range(0, 12, 4):
        for v in views:
            tiles = [cv2.putText(v[i].copy(), f"{i / 30:.1f}s", (5, 290), 0, 0.7, (0, 255, 255), 2) for i in idx[a : a + 4]]
            rows.append(np.hstack(tiles))
    cv2.imwrite(str(ROOT / "outputs" / "trial_sheet.jpg"), np.vstack(rows))
    d = pd.read_parquet(sorted(glob.glob(f"{root}/data/**/*.parquet", recursive=True))[-1])
    s, c = np.stack(d["observation.state"])[:, 5], np.stack(d["action"])[:, 5]
    print(Path(root).name, n, "frames; gripper real/command every 0.5 s:")
    print(" ".join(f"{x:.0f}/{y:.0f}" for x, y in zip(s[::15], c[::15])))


if __name__ == "__main__":
    main()
