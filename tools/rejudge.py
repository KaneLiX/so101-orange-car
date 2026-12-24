"""Judge a recorded dataset again from its video (e.g. after changing the detection) and draw first/last frames."""

import glob
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orange_car.config import load
from orange_car.judge import judge
from orange_car.perception import detect_car, detect_paper, draw


def main() -> None:
    cfg = load()
    root = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(str(ROOT / "data" / "auto_trial_*")))[-1]
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/**/*.parquet", recursive=True))])
    frames = []
    for path in sorted(glob.glob(f"{root}/videos/*front*/**/*.mp4", recursive=True)):
        cap = cv2.VideoCapture(path)
        while (got := cap.read())[0]:
            frames.append(cv2.cvtColor(got[1], cv2.COLOR_BGR2RGB))
    state, start, rows = np.stack(d["observation.state"]), 0, []
    for ep, n in d.groupby("episode_index").size().items():
        idx = sorted({*range(0, n, 5), n - 1})
        view = [frames[start + i] for i in idx]
        cars, papers = [detect_car(f, cfg["perception"]) for f in view], [detect_paper(f, cfg["perception"]) for f in view]
        v = judge(cars, papers, state[start : start + n][idx][:, :5], np.array(idx) / 30, cfg["judge"])
        print(f"episode {ep}: {v.reason}, {v.inside:.2f} of the car on the paper", flush=True)
        rows.append(np.hstack([draw(view[0], cars[0], papers[0]), draw(view[-1], cars[-1], papers[-1])]))
        start += n
    cv2.imwrite(str(ROOT / "outputs" / "ends.jpg"), cv2.cvtColor(np.vstack(rows[-4:]), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
