"""Command line: python -m orange_car <command>  (on Windows: run.ps1 <command>)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import cv2

from . import cameras, commands, pose
from .config import CONFIG, ROOT, load
from .perception import detect_car, detect_paper, draw, inside_fraction

DATA, OUT, RESULTS = ROOT / "data", ROOT / "outputs", ROOT / "results"
DEMOS = DATA / "demos"


def save_rgb(path: Path, rgb) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(path.suffix, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tofile(str(path))


def run(cmd: list[str], log: Path | None = None) -> None:
    print("\n> " + " ".join(f'"{c}"' if " " in c else c for c in cmd) + "\n", flush=True)
    if log is None:
        code = subprocess.run(cmd, cwd=ROOT).returncode
    else:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as f:
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
            for line in p.stdout:
                print(line, end="", flush=True)
                f.write(line)
            code = p.wait()
    if code:
        raise SystemExit(f"{cmd[0]} exited with code {code}")


def cams(cfg, args) -> None:
    devices = cameras.list_cameras()
    if args.assign:
        text = CONFIG.read_text(encoding="utf-8")
        for item in args.assign:
            view, index = item.split("=")
            if view not in ("front", "wrist"):
                raise SystemExit("use front=N wrist=N")
            port = cameras.port_of(devices[int(index)])
            text = re.sub(rf'(?m)^(  {view}: )"[^"]*"', rf'\g<1>"{port}"', text)
            print(f"{view} -> camera {index} [{port}]")
        CONFIG.write_text(text, encoding="utf-8")
        return
    vendor = {cameras.port_of(d) for d in devices if "icspring" in d["name"].lower()}
    for d in devices:
        port = cameras.port_of(d)
        if port not in vendor:  # never open the laptop's own webcam
            print(f"{d['index']}: {d['name']} (built-in, skipped)")
            continue
        path = OUT / "cams" / f"cam{d['index']}.jpg"
        save_rgb(path, cameras.grab(d["index"]))
        role = next((v for v in ("front", "wrist") if cfg["cameras"][v].lower() == port), "UNASSIGNED")
        print(f"{d['index']}: {d['name']} [{port}] {role} -> {path}")


def check(cfg, args) -> dict[str, int]:
    """Pre-flight: arms and cameras connected, whole sheet and car visible."""
    from serial.tools import list_ports

    problems, warnings = [], []
    ports = {p.device for p in list_ports.comports()}
    for arm in ("robot", "teleop"):
        if cfg[arm]["port"] not in ports:
            problems.append(f"{arm} arm not found on {cfg[arm]['port']} (USB cable / power?)")
    index = cameras.resolve(cfg)
    img = cameras.grab(index["front"], cfg["cameras"]["width"], cfg["cameras"]["height"])
    cameras.grab(index["wrist"], cfg["cameras"]["width"], cfg["cameras"]["height"])
    car, paper = detect_car(img, cfg["perception"]), detect_paper(img, cfg["perception"])
    if car is None:
        problems.append("orange car not visible in the overhead camera")
    if paper is None:
        problems.append("white paper not visible in the overhead camera")
    elif paper.touches_border:
        print("note: part of the paper is outside the image; only the visible part counts as target")
    if car and paper and inside_fraction(car, paper) > 0.2:
        warnings.append("car already lies on the paper")
    save_rgb(OUT / "check.jpg", draw(img, car, paper, "pre-flight check"))
    print(f"cameras: {index}\noverlay: {OUT / 'check.jpg'}")
    for w in warnings:
        print("WARNING:", w)
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        raise SystemExit(1)
    print("ready")
    return index


def episodes_in(root: Path) -> int:
    info = root / "meta" / "info.json"
    return json.loads(info.read_text(encoding="utf-8"))["total_episodes"] if info.exists() else 0


def need_episodes(root: Path) -> None:
    if not episodes_in(root):
        raise SystemExit(f"No recorded episodes in {root}. Record demonstrations first: run.ps1 record --episodes 10")


def teleop(cfg, args) -> None:
    index = check(cfg, args)
    pose.require_similar(pose.read_gap(cfg))
    run(commands.teleop(cfg, index))


def record(cfg, args) -> None:
    index = check(cfg, args)
    pose.require_similar(pose.read_gap(cfg))
    have = episodes_in(DEMOS)
    if DEMOS.exists() and not have:  # leftover of an aborted first session
        DEMOS.rename(DEMOS.with_name(f"demos_empty_{time.strftime('%Y%m%d_%H%M%S')}"))
    print(f"{have} episodes recorded so far, adding up to {args.episodes}")
    run(commands.record(cfg, index, DEMOS, args.episodes, resume=have > 0))


def auto(cfg, args) -> None:
    from .auto import run as run_expert

    index = check(cfg, args)
    root = DEMOS.with_name(f"auto_trial_{time.strftime('%Y%m%d_%H%M%S')}") if args.trial else DEMOS
    if args.out:
        root = DATA / args.out
    have = episodes_in(root)
    if args.episodes and root.exists() and not have:
        root.rename(root.with_name(f"demos_empty_{time.strftime('%Y%m%d_%H%M%S')}"))
    run_expert(cfg, index, root, have, args.episodes, args.calibrate, args.speed, args.seed, args.trial, args.vary, args.move_paper)


def train(cfg, args) -> None:
    root = DATA / args.data if args.data else DEMOS
    need_episodes(root)
    out = OUT / "train" / (args.name or time.strftime(f"{cfg['train']['policy']}_%Y%m%d_%H%M%S"))
    log = OUT / "logs" / f"{out.name}.log"
    os.environ["ORANGE_CAR_GRIP_VARIATION"] = str(int(cfg["train"]["grip_variation"]))
    run(commands.train(cfg, root, out, args.steps), log)
    plot_loss(log, RESULTS / out.name / "loss.png")


def number(text: str) -> float:
    return float(text[:-1]) * {"K": 1e3, "M": 1e6}[text[-1]] if text[-1] in "KM" else float(text)


def parse_log(text: str) -> tuple[list, list]:
    logged = re.findall(r"step:(\S+) .*?\bloss:([\d.]+)", text)
    every = number(logged[0][0]) if logged else 0  # later steps are printed rounded ("4K"), but come at a fixed interval
    train_pts = [(every * (i + 1), float(b)) for i, (_, b) in enumerate(logged)]
    eval_pts = [(int(a), float(b)) for a, b in re.findall(r"step (\d+): eval_loss=([\d.]+)", text)]
    return train_pts, eval_pts


def plot_loss(log: Path, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for pts, label in zip(parse_log(log.read_text(encoding="utf-8")), ("train", "held-out episodes")):
        if pts:
            ax.plot(*zip(*pts), label=label)
    ax.set(xlabel="training step", ylabel="loss", yscale="log")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


def latest_policy() -> Path:
    found = sorted((OUT / "train").glob("*/checkpoints/*/pretrained_model"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit("No trained policy yet. Run: run.ps1 train")
    return found[-1]


def evaluate(cfg, args) -> None:
    index = check(cfg, args)
    policy = args.policy or str(latest_policy())
    root = DATA / f"eval_{time.strftime('%Y%m%d_%H%M%S')}"
    episodes = args.episodes or cfg["eval"]["episodes"]
    if args.manual:
        run(commands.rollout(cfg, index, policy, root, episodes))
    else:
        from .evaluate import run as run_trials

        run_trials(cfg, index, policy, root, episodes, args.seed, args.replan or cfg["eval"]["replan"], args.move_paper)
    summarize(cfg, root)
    how = "" if args.manual else f"\nreplan={args.replan or cfg['eval']['replan']} seed={args.seed} move_paper={args.move_paper}"
    (RESULTS / root.name / "policy.txt").write_text(policy + how, encoding="utf-8")


def summarize(cfg, root: Path) -> None:
    need_episodes(root)
    from .episodes import report

    summary = report("local/" + root.name, root, RESULTS / root.name, cfg)
    print(json.dumps(summary, indent=2), f"\nreport: {RESULTS / root.name}")


def judge(cfg, args) -> None:
    summarize(cfg, Path(args.dataset).resolve() if args.dataset else DEMOS)


def demo(cfg, args) -> None:
    from .episodes import demo_video

    root = Path(args.dataset).resolve()
    out = RESULTS / root.name / f"demo_ep{args.episode}.mp4"
    demo_video("local/" + root.name, root, args.episode, out, cfg)
    print("wrote", out, "and", out.with_suffix(".gif"))


def publish(cfg, args) -> None:
    from .publish import publish as push

    push(cfg, args, DATA / args.data if args.data else DEMOS, Path(args.policy) if args.policy else None)


def main() -> None:
    p = argparse.ArgumentParser(prog="orange_car", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        return s

    add("cams", cams, "list cameras / save a frame of each").add_argument("--assign", nargs="+", metavar="VIEW=INDEX")
    add("check", check, "pre-flight check of arms, cameras and scene")
    add("teleop", teleop, "practise without recording")
    add("record", record, "record demonstrations (continues an existing dataset)").add_argument("--episodes", type=int, default=10)
    s = add("auto", auto, "the arm collects demonstrations by itself (Esc = stop)")
    s.add_argument("--episodes", type=int, default=10)
    s.add_argument("--out", help="other folder below data/ (default: demos)")
    s.add_argument("--vary", action="store_true",
                   help="varied demonstrations: disturbances, different grips and start poses")
    s.add_argument("--move-paper", action="store_true", help="drag the paper to a random new place before every episode")
    s.add_argument("--trial", action="store_true", help="save to a separate folder and keep failed attempts too")
    s.add_argument("--calibrate", nargs="?", const="full", choices=("full", "touch", "fine"),
                   help="measure the camera-to-arm geometry first (touch: reuse the last fingertip views, only touch the table; fine: only adjust the camera's place)")
    s.add_argument("--speed", type=float, default=1.0)
    s.add_argument("--seed", type=int)
    s = add("train", train, "train the policy on the demonstrations")
    s.add_argument("--steps", type=int)
    s.add_argument("--name")
    s.add_argument("--data", help="other folder below data/ (default: demos)")
    s = add("eval", evaluate, "run the policy on the robot and measure its success rate")
    s.add_argument("--policy", help="checkpoint folder or Hub id (default: latest checkpoint)")
    s.add_argument("--episodes", type=int)
    s.add_argument("--seed", type=int, help="start positions of the car")
    s.add_argument("--replan", type=int, help="steps executed before the policy looks again (1 = temporal ensembling)")
    s.add_argument("--move-paper", action="store_true", help="drag the paper to a random new place before every trial")
    s.add_argument("--manual", action="store_true", help="use lerobot-rollout; you put the car back by hand")
    add("judge", judge, "judge all episodes of a dataset").add_argument("--dataset", help="default: data/demos")
    s = add("demo", demo, "render one episode as MP4 + GIF")
    s.add_argument("--dataset", required=True)
    s.add_argument("--episode", type=int, default=0)
    s = add("publish", publish, "upload dataset and/or policy to the Hugging Face Hub")
    s.add_argument("--data", help="other folder below data/ (default: demos)")
    s.add_argument("--user", required=True, help="Hugging Face account name")
    s.add_argument("--dataset", action="store_true")
    s.add_argument("--policy", help="checkpoint folder (.../pretrained_model)")
    s.add_argument("--results", help="results/<eval run> folder to quote in the model card")
    s.add_argument("--code", help="address of the code repository, for the cards")
    s.add_argument("--note", help="extra sentence for the model card")
    s.add_argument("--public", action="store_true", help="default: private")
    args = p.parse_args()
    args.fn(load(), args)
