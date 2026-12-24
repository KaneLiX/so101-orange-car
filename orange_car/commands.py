"""Build the LeRobot command lines from configs/project.yaml (kept separate so they can be tested)."""

from __future__ import annotations

import sys
from pathlib import Path

# Wide enough to cover lamp light and daylight, which also differ in white balance (hue).
TRANSFORMS = (
    "{brightness: {weight: 1.0, type: ColorJitter, kwargs: {brightness: [0.6, 1.4]}}, "
    "contrast: {weight: 1.0, type: ColorJitter, kwargs: {contrast: [0.6, 1.4]}}, "
    "saturation: {weight: 1.0, type: ColorJitter, kwargs: {saturation: [0.6, 1.4]}}, "
    "hue: {weight: 1.0, type: ColorJitter, kwargs: {hue: [-0.03, 0.03]}}}"
)


def _robot_tool(script: str) -> list[str]:
    return [sys.executable, "-m", "orange_car.robot_entry", script]


def _device(prefix: str, d: dict) -> list[str]:
    return [f"--{prefix}.{k}={d[k]}" for k in ("type", "port", "id")]


def _cameras(cfg: dict, index: dict[str, int]) -> str:
    c = cfg["cameras"]
    size = f"width: {c['width']}, height: {c['height']}, fps: {c['fps']}"
    # Only the DirectShow backend opens these cameras on Windows.
    views = ", ".join(f"{v}: {{type: opencv, index_or_path: {index[v]}, {size}, backend: DSHOW}}" for v in ("front", "wrist"))
    return f"--robot.cameras={{{views}}}"


def _dataset(cfg: dict, repo_id: str, root: Path, episodes: int, section: dict) -> list[str]:
    return [
        f"--dataset.repo_id={repo_id}", f"--dataset.root={root}", "--dataset.no_stamp=true",
        "--dataset.push_to_hub=false",  # publishing is a separate, deliberate step
        f"--dataset.single_task={cfg['task']}", f"--dataset.fps={cfg['cameras']['fps']}",
        f"--dataset.num_episodes={episodes}", f"--dataset.episode_time_s={section['episode_time_s']}",
        f"--dataset.reset_time_s={section['reset_time_s']}", "--dataset.streaming_encoding=true",
        f"--dataset.rgb_encoder.vcodec={cfg['dataset']['vcodec']}",
    ]


def teleop(cfg: dict, index: dict) -> list[str]:
    return [*_robot_tool("lerobot_teleoperate"), *_device("robot", cfg["robot"]), _cameras(cfg, index),
            *_device("teleop", cfg["teleop"]), "--display_data=true"]


def record(cfg: dict, index: dict, root: Path, episodes: int, resume: bool) -> list[str]:
    cmd = [*_robot_tool("lerobot_record"), *_device("robot", cfg["robot"]), _cameras(cfg, index),
           *_device("teleop", cfg["teleop"]), "--display_data=true",
           *_dataset(cfg, cfg["dataset"]["repo_id"], root, episodes, cfg["dataset"])]
    return cmd + (["--resume=true"] if resume else [])


def train(cfg: dict, root: Path, out: Path, steps: int | None = None) -> list[str]:
    t = cfg["train"]
    steps = steps or t["steps"]
    return [
        sys.executable, "-m", "orange_car.train_entry", f"--dataset.repo_id={cfg['dataset']['repo_id']}", f"--dataset.root={root}",
        f"--dataset.eval_split={t['eval_split']}", f"--eval_steps={min(t['eval_steps'], steps)}",
        "--max_eval_samples=512",
        # Lighting jitter only: geometric augmentation would break the image <-> joint-angle relation.
        "--dataset.image_transforms.enable=true", f"--dataset.image_transforms.tfs={TRANSFORMS}",
        f"--policy.type={t['policy']}", "--policy.device=cuda", "--policy.push_to_hub=false",
        f"--policy.use_amp={str(t['mixed_precision']).lower()}",
        f"--output_dir={out}", f"--job_name={out.name}", f"--batch_size={t['batch_size']}",
        f"--steps={steps}", f"--save_freq={min(t['save_freq'], steps)}", f"--log_freq={min(200, max(1, steps // 5))}",
        f"--num_workers={t['num_workers']}", "--wandb.enable=false",
    ]


def rollout(cfg: dict, index: dict, policy: str, root: Path, episodes: int) -> list[str]:
    return [*_robot_tool("lerobot_rollout"), "--strategy.type=episodic", f"--policy.path={policy}",
            *_device("robot", cfg["robot"]), _cameras(cfg, index), f"--task={cfg['task']}",
            f"--fps={cfg['cameras']['fps']}", "--display_data=true",
            *_dataset(cfg, "local/eval_" + cfg["dataset"]["repo_id"].split("/")[1], root, episodes, cfg["eval"])]
