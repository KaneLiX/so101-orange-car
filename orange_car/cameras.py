"""Find the two USB cameras by USB port instead of by (unstable) index, and grab frames."""

from __future__ import annotations

import re
import subprocess

import cv2
import numpy as np


def parse_dshow(listing: str) -> list[dict]:
    """Parse `ffmpeg -list_devices` output. DirectShow order == OpenCV CAP_DSHOW index."""
    devices, current = [], None
    for line in listing.splitlines():
        if m := re.search(r'"(.+)" \((video|none|audio)\)', line):
            current = None
            if m[2] != "audio":
                current = {"index": len(devices), "name": m[1], "path": ""}
                devices.append(current)
        elif current is not None and (m := re.search(r'Alternative name "(.+)"', line)):
            current["path"] = m[1].lower()
    return devices


def list_cameras() -> list[dict]:
    cmd = ["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"]
    return parse_dshow(subprocess.run(cmd, capture_output=True).stderr.decode("utf-8", "replace"))


def port_of(device: dict) -> str:
    """USB instance such as '7&2857d67' (changes only when the camera moves to another port)."""
    parts = device["path"].split("#")
    return "&".join(parts[2].split("&")[:2]) if len(parts) > 2 else ""


def resolve(cfg: dict, devices: list[dict] | None = None) -> dict[str, int]:
    devices = list_cameras() if devices is None else devices
    found = {}
    for view in ("front", "wrist"):
        hits = [d for d in devices if cfg["cameras"][view].lower() == port_of(d)]
        if len(hits) != 1:
            seen = ", ".join(f"{d['index']}: {d['name']} [{port_of(d)}]" for d in devices) or "none"
            raise SystemExit(
                f"Camera '{view}' ({cfg['cameras'][view]}) not found. Connected: {seen}\n"
                "Moved to another USB port? Run: run.ps1 cams, then run.ps1 cams --assign front=N wrist=N"
            )
        found[view] = hits[0]["index"]
    return found


def grab(index: int, width: int = 640, height: int = 480, warmup: int = 20) -> np.ndarray:
    """One RGB frame, after letting auto-exposure settle."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        frame = None
        for _ in range(warmup):
            ok, f = cap.read()
            frame = f if ok else frame
        if frame is None:
            raise SystemExit(f"Camera {index} opens but delivers no frames (in use, or USB bandwidth).")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
