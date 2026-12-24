"""Compare a policy's predicted actions with the held-out demonstrations (no robot needed).

This only shows that the policy reproduces the recorded motion; it is not a success rate.
Usage: python tools/offline_check.py [checkpoint folder ...]
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orange_car.cli import DEMOS, latest_policy  # noqa: E402
from orange_car.config import load  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def main() -> None:
    from lerobot.datasets import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    cfg = load()
    total = json.loads((DEMOS / "meta" / "info.json").read_text(encoding="utf-8"))["total_episodes"]
    held_out = list(range(total - round(total * cfg["train"]["eval_split"]), total))  # LeRobot holds out the last ones
    ds = LeRobotDataset(cfg["dataset"]["repo_id"], root=DEMOS, episodes=held_out)
    actions = np.stack(ds.hf_dataset["action"]).astype(float)
    episode = np.array(ds.hf_dataset["episode_index"])
    starts = [i for i in range(0, len(ds), 15) if i + 100 <= len(ds) and episode[i] == episode[i + 99]]
    frames = [ds[i] for i in starts]
    for ckpt in [Path(a) for a in sys.argv[1:]] or [latest_policy()]:
        policy = ACTPolicy.from_pretrained(ckpt).to("cuda").eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=str(ckpt))
        error = []
        for i, f in zip(starts, frames):
            batch = pre({k: v for k, v in f.items() if k.startswith("observation")} | {"task": cfg["task"]})
            with torch.inference_mode():
                chunk = post(policy.predict_action_chunk(batch)).cpu().numpy()[0]
            error.append(np.abs(chunk - actions[i:i + 100]))
        error = np.array(error)
        print(f"\n{ckpt.parent.name}: {len(starts)} windows of 100 frames from episodes {held_out}")
        print("mean absolute error (joints in degrees, gripper in %):")
        for j, name in enumerate(JOINTS):
            e = error[:, :, j]
            print(f"  {name:14s} mean {e.mean():5.2f}   first second {e[:, :30].mean():5.2f}   last second {e[:, -30:].mean():5.2f}   p99 {np.percentile(e, 99):5.1f}")


if __name__ == "__main__":
    main()
