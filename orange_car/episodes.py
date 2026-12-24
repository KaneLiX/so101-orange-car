"""Read episodes from a local LeRobot dataset, judge them, and write a report."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .judge import Verdict, judge, wilson
from .perception import detect_car, detect_paper, detect_papers, draw

FRONT, WRIST = "observation.images.front", "observation.images.wrist"


@dataclass
class Clip:
    frames: np.ndarray  # N,H,W,3 RGB
    joints: np.ndarray
    times: np.ndarray


class Episodes:
    def __init__(self, repo_id: str, root: Path):
        from lerobot.datasets import LeRobotDataset

        self.ds = LeRobotDataset(repo_id, root=root)
        self.fps = self.ds.fps
        table = self.ds.hf_dataset.with_format("numpy")
        self._episode = np.asarray(table["episode_index"])
        self._state = np.stack(list(table["observation.state"]))
        names = self.ds.features["observation.state"]["names"]
        self._arm = [i for i, n in enumerate(names) if "gripper" not in n]

    def __len__(self) -> int:
        return self.ds.meta.total_episodes

    def clip(self, ep: int, hz: float, key: str = FRONT) -> Clip:
        from lerobot.datasets.video_utils import decode_video_frames

        state = self._state[self._episode == ep]
        step = max(1, round(self.fps / hz))
        idx = np.arange(0, len(state), step)
        if idx[-1] != len(state) - 1:
            idx = np.append(idx, len(state) - 1)  # the verdict depends on the very last frame
        t0 = float(self.ds.meta.episodes[ep][f"videos/{key}/from_timestamp"])
        video = self.ds.root / self.ds.meta.get_video_file_path(ep, key)
        frames = decode_video_frames(video, [t0 + int(i) / self.fps for i in idx], 1e-2)
        frames = np.ascontiguousarray((frames * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy())  # OpenCV needs this
        return Clip(frames, state[idx][:, self._arm], idx / self.fps)

    def judge(self, ep: int, cfg: dict) -> tuple[Verdict, Clip]:
        clip = self.clip(ep, cfg["judge"]["sample_hz"])
        cars = [detect_car(f, cfg["perception"]) for f in clip.frames]
        papers = detect_papers(clip.frames, cfg["perception"])
        return judge(cars, papers, clip.joints, clip.times, cfg["judge"]), clip


def report(repo_id: str, root: Path, out: Path, cfg: dict) -> dict:
    """Judge every episode; write episodes.csv, summary.json, start_map.png, final_frames.png."""
    eps = Episodes(repo_id, root)
    out.mkdir(parents=True, exist_ok=True)
    verdicts, tiles, background = [], [], None
    notes = root / "aborted.json"
    aborted = {int(k): r for k, r in json.loads(notes.read_text(encoding="utf-8")).items()} if notes.exists() else {}
    for ep in range(len(eps)):
        v, clip = eps.judge(ep, cfg)
        if ep in aborted:  # stopped by a safety limit: never a success, wherever the car is
            v = replace(v, success=False, reason=aborted[ep])
        verdicts.append(v)
        background = clip.frames[0] if background is None else background
        last = clip.frames[-1]
        text = f"ep {ep}: {'OK' if v.success else 'FAIL'} {v.reason}"
        img = draw(last, detect_car(last, cfg["perception"]), detect_paper(last, cfg["perception"]), text)
        tiles.append(cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA))
        print(f"  {text}")

    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["episode", "success", "reason", "inside", "start_x", "start_y", "end_x", "end_y", "placed_at_s"])
        for ep, v in enumerate(verdicts):
            xy = [round(c, 1) for p in (v.start, v.end) for c in (p or (float("nan"),) * 2)]
            w.writerow([ep, int(v.success), v.reason, round(v.inside, 3), *xy, v.placed_at_s])

    n, ok = len(verdicts), sum(v.success for v in verdicts)
    lo, hi = wilson(ok, n)
    times = [v.placed_at_s for v in verdicts if v.success]
    summary = {
        "dataset": repo_id, "episodes": n, "successes": ok,
        "success_rate": round(ok / n, 3) if n else None,
        "ci95": [round(lo, 3), round(hi, 3)],
        "outcomes": dict(Counter(v.reason for v in verdicts)),
        "median_time_to_place_s": round(float(np.median(times)), 1) if times else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def save(name, rgb):
        cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tofile(str(out / name))

    if verdicts:
        start_map = (background * 0.6).astype(np.uint8)
        for v in verdicts:
            if v.start is not None:
                cv2.circle(start_map, tuple(int(c) for c in v.start), 7, (0, 220, 0) if v.success else (255, 40, 40), 2)
        save("start_map.png", start_map)
        cols = min(5, len(tiles))
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
        save("final_frames.png", np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]))
    return summary


def demo_video(repo_id: str, root: Path, ep: int, out: Path, cfg: dict) -> None:
    """Side-by-side overhead (with referee overlay) + wrist view, as MP4 and a README-sized GIF."""
    import subprocess

    eps = Episodes(repo_id, root)
    verdict, _ = eps.judge(ep, cfg)
    front, wrist = eps.clip(ep, eps.fps), eps.clip(ep, eps.fps, WRIST)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = front.frames.shape[1:3]
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * w}x{h}",
         "-r", str(eps.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
        stdin=subprocess.PIPE,
    )
    for f, wr, t in zip(front.frames, wrist.frames, front.times):
        done = verdict.success and t >= verdict.placed_at_s
        img = draw(f, detect_car(f, cfg["perception"]), detect_paper(f, cfg["perception"]),
                   f"{t:4.1f}s  {'PLACED' if done else ''}")
        enc.stdin.write(np.hstack([img, wr]).tobytes())
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg failed")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-vf",
         "fps=10,scale=800:-1,split[a][b];[a]palettegen[p];[b][p]paletteuse", str(out.with_suffix(".gif"))],
        check=True,
    )
