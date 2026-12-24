"""Contact sheets of recorded trials (overhead above wrist, one column every 2 s) and their joint traces.

Usage: python tools/eval_view.py <dataset folder> [episode ...]
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orange_car.cli import OUT, save_rgb  # noqa: E402
from orange_car.episodes import WRIST, Episodes  # noqa: E402

root = Path(sys.argv[1]).resolve()
eps = Episodes("local/" + root.name, root)
actions = np.stack(list(eps.ds.hf_dataset.with_format("numpy")["action"]))
for ep in [int(a) for a in sys.argv[2:]] or range(len(eps)):
    views = [eps.clip(ep, 0.5), eps.clip(ep, 0.5, WRIST)]
    n = min(len(v.frames) for v in views)
    rows = []
    for start in range(0, n, 7):
        for v in views:
            tiles = [cv2.resize(f, (272, 204), interpolation=cv2.INTER_AREA) for f in v.frames[start:start + 7]]
            for t, im in zip(v.times[start:start + 7], tiles):
                cv2.putText(im, f"{t:.0f}s", (6, 22), 0, 0.7, (255, 255, 0), 2)
            rows.append(np.hstack(tiles + [np.zeros_like(tiles[0])] * (7 - len(tiles))))
    out = OUT / "eval_view" / f"{root.name}_ep{ep}.jpg"
    save_rgb(out, np.vstack(rows))
    pick = eps._episode == ep
    s, a = eps._state[pick], actions[pick]
    print(f"episode {ep} -> {out}\n  t   state (5 joints, gripper) | command")
    for i in range(0, len(s), 45):
        print(f"{i / eps.fps:4.1f}", s[i].round().astype(int), a[i].round().astype(int))
