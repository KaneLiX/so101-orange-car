"""Upload to the Hugging Face Hub. Needs `hf auth login`. Repositories are private unless --public."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path


def model_card(cfg: dict, user: str, dataset_id: str, summary: dict | None, code: str = "", note: str = "") -> str:
    if summary:
        lo, hi = summary["ci95"]
        results = (
            f"Real-robot evaluation: **{summary['successes']}/{summary['episodes']}** successful "
            f"({summary['success_rate']:.0%}, 95% CI {lo:.0%}-{hi:.0%}). Outcomes: `{summary['outcomes']}`."
        )
    else:
        results = "Not evaluated on the robot yet."
    return f"""---
license: apache-2.0
library_name: lerobot
pipeline_tag: robotics
tags: [lerobot, robotics, imitation-learning, {cfg['train']['policy']}, so101]
datasets: [{dataset_id}]
---
# {cfg['train']['policy'].upper()} policy: orange toy car onto white paper (SO-101)

Task: *{cfg['task']}*. Input: two 640x480 RGB cameras (overhead `front`, `wrist`) and joint positions.
Output: chunks of joint targets at {cfg['cameras']['fps']} Hz. Trained from scratch with LeRobot on
demonstrations collected autonomously by a scripted expert (not by human teleoperation).

Code: {code}

## Results
{results}
{note}
Success is decided automatically from the overhead video: the car must rest on the paper and stay there
while the arm moves away.
"""


def dataset_card(cfg: dict, info: dict, code: str) -> str:
    return f"""---
license: apache-2.0
task_categories: [robotics]
tags: [LeRobot, so101, imitation-learning, {cfg['train']['policy']}]
configs:
- config_name: default
  data_files: data/*/*.parquet
---
# SO-101 puts an orange toy car on white paper

{info['total_episodes']} successful demonstrations ({info['total_frames'] / info['fps'] / 60:.0f} minutes, {info['fps']} Hz) of a low-cost SO-101 arm: *{cfg['task']}*.
LeRobot format {info['codebase_version']}. Code: {code}

- `observation.images.front`: overhead camera, `observation.images.wrist`: camera on the gripper (both 640x480)
- `observation.state`, `action`: five joint angles (deg) and the gripper opening (0-100)

**How it was collected:** by a scripted expert (car and paper detection plus inverse kinematics), **not** by human
teleoperation. Every episode was checked by an automatic referee; failed attempts are not included. Episodes in
which the car lay on its side, hung from the gripper or was upside down were removed afterwards. In many episodes the
arm was pushed off its path on purpose: `action` stays the clean command, so these episodes also show how to come back.

**Limits:** one car, one table, one sheet of paper that hardly moves in the image, few camera positions, lamp light and daylight.
"""


def clean_copy(policy: Path, to: Path) -> Path:
    """Copy of a checkpoint without the folder names of this computer."""
    shutil.copytree(policy, to)
    for file in to.glob("*.json"):
        text = file.read_text(encoding="utf-8")
        # "D:\\\\Apps\\\\...\\\\data\\\\demos" -> "data/demos"
        text = re.sub(r'"[A-Za-z]:(?:\\\\|/)[^"]*?((?:data|outputs)(?:\\\\|/)[^"]*)"', lambda m: '"' + m[1].replace("\\\\", "/") + '"', text)
        if re.search(r'"[A-Za-z]:(\\\\|/)|Users', text):
            raise SystemExit(f"{file.name} still contains a local path")
        json.loads(text)
        file.write_text(text, encoding="utf-8", newline="\n")
    return to


def publish(cfg: dict, args, demos: Path, policy: Path | None) -> None:
    from huggingface_hub import HfApi

    if not (args.dataset or policy):
        raise SystemExit("Nothing to do: pass --dataset and/or --policy <checkpoint>")
    name = cfg["dataset"]["repo_id"].split("/")[1]
    dataset_id, model_id = f"{args.user}/{name}", f"{args.user}/{cfg['train']['policy']}_{name}"
    visibility = "PUBLIC" if args.public else "private"
    print(f"Uploading ({visibility}):", *([dataset_id] if args.dataset else []), *([model_id] if policy else []))
    if input("Type yes to continue: ").strip().lower() != "yes":
        raise SystemExit("cancelled")
    if args.dataset:
        from lerobot.datasets import LeRobotDataset

        LeRobotDataset(dataset_id, root=demos).push_to_hub(tags=["so101", "imitation-learning"], private=not args.public)
        info = json.loads((demos / "meta" / "info.json").read_text(encoding="utf-8"))
        card = dataset_card(cfg, info, args.code or "see the author's GitHub page").encode("utf-8")
        HfApi().upload_file(repo_id=dataset_id, repo_type="dataset", path_or_fileobj=card, path_in_repo="README.md")
        print(f"https://huggingface.co/datasets/{dataset_id}")
    if policy:
        summary = json.loads((Path(args.results) / "summary.json").read_text(encoding="utf-8")) if args.results else None
        api = HfApi()
        api.create_repo(model_id, private=not args.public, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            api.upload_folder(repo_id=model_id, folder_path=str(clean_copy(policy, Path(tmp) / "model")))
        card = model_card(cfg, args.user, dataset_id, summary, args.code or "", args.note or "").encode("utf-8")
        api.upload_file(repo_id=model_id, path_or_fileobj=card, path_in_repo="README.md")
        print(f"https://huggingface.co/{model_id}")
