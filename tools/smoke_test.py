"""End-to-end check without a robot: fake dataset -> referee -> short training -> policy inference -> demo.

The fake episodes slide the car from the real photo across the image. They only prove that the software
works; they are never used as training data or as results.
Usage: python tools/smoke_test.py [--steps 40]
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from conftest import ASSETS, move_car  # noqa: E402

from orange_car import cli, commands  # noqa: E402
from orange_car.config import load  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def fake_dataset(cfg: dict, root: Path, episodes: int) -> None:
    import cv2
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets import LeRobotDataset

    scene = cv2.cvtColor(cv2.imread(str(ASSETS / "overhead_real.jpg")), cv2.COLOR_BGR2RGB)
    vec = {"dtype": "float32", "shape": (6,), "names": [f"{j}.pos" for j in JOINTS]}
    img = {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}
    ds = LeRobotDataset.create(
        cfg["dataset"]["repo_id"], 30, root=root, robot_type="so_follower",
        features={"observation.state": vec, "action": vec, "observation.images.front": img, "observation.images.wrist": img},
        streaming_encoding=True, rgb_encoder=RGBEncoderConfig(vcodec=cfg["dataset"]["vcodec"]),
    )
    rng = np.random.default_rng(0)
    for ep in range(episodes):
        y = int(rng.integers(200, 280))
        x_end = 400 if ep == episodes - 1 else 150  # the last episode misses the paper
        for i in range(120):
            s = np.clip((i - 20) / 60, 0, 1)
            joints = np.full(6, i / 2, np.float32)
            front = move_car(scene, int(540 + s * (x_end - 540)), y)
            ds.add_frame({"observation.state": joints, "action": joints + 0.5, "observation.images.front": front,
                          "observation.images.wrist": front[:, ::-1].copy(), "task": cfg["task"]})
        ds.save_episode()
    ds.finalize()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=40)
    args = p.parse_args()
    cfg = load()
    cfg["train"] |= {"eval_split": 0.2, "num_workers": 2}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        demos, run = tmp / "demos", tmp / "train"
        cli.RESULTS = tmp / "results"

        fake_dataset(cfg, demos, episodes=5)
        cli.summarize(cfg, demos)
        import json

        s = json.loads((cli.RESULTS / "demos" / "summary.json").read_text())
        assert s["outcomes"] == {"placed": 4, "off_paper": 1}, s
        print("OK  dataset + referee")

        cli.demo(cfg, argparse.Namespace(dataset=str(demos), episode=0))
        print("OK  demo video")

        log = tmp / "train.log"
        cli.run(commands.train(cfg, demos, run, args.steps), log)
        cli.plot_loss(log, tmp / "loss.png")
        train_pts, eval_pts = cli.parse_log(log.read_text(encoding="utf-8"))
        assert train_pts and eval_pts, "no losses found in the training log"
        assert (run / "checkpoints" / "last" / "pretrained_model").exists(), "'last' checkpoint link missing"
        print("OK  training", train_pts, eval_pts)

        import torch
        from lerobot.policies.act.modeling_act import ACTPolicy

        ckpt = next(run.glob("checkpoints/*/pretrained_model"))
        policy = ACTPolicy.from_pretrained(ckpt).to("cuda").eval()
        obs = {"observation.state": torch.zeros(1, 6), "observation.images.front": torch.zeros(1, 3, 480, 640),
               "observation.images.wrist": torch.zeros(1, 3, 480, 640)}
        obs = {k: v.cuda() for k, v in obs.items()}
        times = []
        for _ in range(20):
            policy.reset()
            t = time.perf_counter()
            action = policy.select_action(obs)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        assert action.shape == (1, 6)
        print(f"OK  inference, {np.median(times) * 1000:.1f} ms per action chunk")

        # The rollout command line must be accepted by LeRobot (it loads the checkpoint config).
        import draccus
        from lerobot.configs import parser
        from lerobot.scripts import lerobot_rollout  # noqa: F401  (registers robots and cameras)
        from lerobot.rollout import RolloutConfig

        sys.argv = commands.rollout(cfg, {"front": 2, "wrist": 1}, str(ckpt), tmp / "eval", 3)[3:]
        rc = draccus.parse(RolloutConfig, args=parser.filter_path_args(["policy"], sys.argv[1:]))
        assert rc.policy.type == "act" and rc.strategy.type == "episodic" and rc.dataset.num_episodes == 3
        print("OK  rollout command")
    print("ALL OK")


if __name__ == "__main__":
    main()
