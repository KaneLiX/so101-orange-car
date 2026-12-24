"""
SO-101 "range-first" calibration (no middle pose needed for the 5 range joints).

Why: lerobot-calibrate asks you to first pose the arm at the middle of its range and sets that to
2047. If the pose is far from the middle, sweeping a joint crosses the 0/4095 encoder boundary and the
recorded range becomes a full circle (0..4095) -> unusable calibration.

This tool instead:
  1. resets the homing offsets (Present_Position = raw encoder value),
  2. sets wrist_roll's zero from its current pose (it has no end stops),
  3. lets you sweep every other joint end-to-end while it UNWRAPS the readings across 0/4095,
  4. puts the exact centre of each measured range at 2047 and writes offsets + limits to the motors
     and the usual LeRobot calibration JSON (same format/location as lerobot-calibrate).

Torque stays OFF the whole time; nothing moves by itself.

Usage (env python):
  python auto_calibrate.py follower      # white arm, COM4, id my_follower
  python auto_calibrate.py leader        # black arm, COM3, id my_leader
  python auto_calibrate.py follower shoulder_pan   # redo only some joints, keep the others
  (after any change, run align_leader.py again)
"""

import msvcrt
import sys
import time

from lerobot.motors import MotorCalibration
from lerobot.motors.feetech import OperatingMode

RES = 4096
HALF = 2047
RANGE_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "gripper"]
# Rough spans measured on this arm pair (degrees) - only used as a guide on screen.
EXPECTED_DEG = {"shoulder_pan": 165, "shoulder_lift": 125, "elbow_flex": 170, "wrist_flex": 190, "gripper": 70}


def make_device(which: str):
    if which == "follower":
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        return SO101Follower(SO101FollowerConfig(port="COM4", id="my_follower"))
    if which == "leader":
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

        return SO101Leader(SO101LeaderConfig(port="COM3", id="my_leader"))
    raise SystemExit("usage: python auto_calibrate.py follower|leader")


def wait_enter() -> None:
    while msvcrt.kbhit():
        msvcrt.getwch()
    input()


def to_offset(h: int) -> int:
    """Map to the homing-offset register range (sign-magnitude, |h| <= 2047)."""
    h = ((h + 2048) % RES) - 2048  # -> [-2048, 2047]
    return max(-2047, h)


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    only = sys.argv[2:]  # optional: recalibrate just these joints, keep the rest from the file
    dev = make_device(which)
    bus = dev.bus
    if only:
        bad = [j for j in only if j not in bus.motors]
        if bad or not dev.calibration:
            raise SystemExit(f"unknown joints {bad} or no existing calibration file to keep the rest from")
    todo = only or list(bus.motors)
    range_joints = [j for j in RANGE_JOINTS if j in todo]
    bus.connect()
    try:
        bus.disable_torque()
        for m in bus.motors:
            bus.write("Operating_Mode", m, OperatingMode.POSITION.value)
        bus.reset_calibration(todo)  # offset 0, limits 0..4095 -> Present_Position == raw encoder

        print(f"\n=== {which}: torque is OFF, you can move the arm by hand ===")
        print(f"    joints: {', '.join(todo)}\n")
        roll_offset = None
        if "wrist_roll" in todo:
            print("STEP 1  Turn ONLY wrist_roll to neutral")
            print("        (same on both arms), press ENTER.")
            wait_enter()
            raw_roll = bus.read("Present_Position", "wrist_roll", normalize=False)
            roll_offset = to_offset(int(raw_roll) - HALF)

        print("\nSTEP 2  Sweep each joint slowly")
        print("        stop-to-stop (any start pose).")
        print("        pan > lift > elbow > wrist > grip")
        print("        ENTER when all rows say OK.\n")

        last = bus.sync_read("Present_Position", range_joints, normalize=False, num_retry=5) if range_joints else {}
        unwrapped = {m: float(v) for m, v in last.items()}
        lo = dict(unwrapped)
        hi = dict(unwrapped)
        short = {"shoulder_pan": "pan", "shoulder_lift": "lift", "elbow_flex": "elbow",
                 "wrist_flex": "wrist", "gripper": "grip"}
        lines = len(range_joints) + 1
        first = True
        while range_joints:
            pos = bus.sync_read("Present_Position", range_joints, normalize=False, num_retry=5)
            for m in range_joints:
                d = int(pos[m]) - int(last[m])
                if d > RES // 2:
                    d -= RES
                elif d < -RES // 2:
                    d += RES
                unwrapped[m] += d
                lo[m] = min(lo[m], unwrapped[m])
                hi[m] = max(hi[m], unwrapped[m])
            last = pos
            if not first:
                sys.stdout.write(f"\x1b[{lines}A")
            first = False
            # Keep every line short (< 30 cols) so narrow terminals don't wrap and garble the redraw.
            sys.stdout.write("\x1b[2K" + "joint  swept/goal  status\n")
            for m in range_joints:
                span = (hi[m] - lo[m]) * 360 / RES
                ok = "OK" if span >= 0.85 * EXPECTED_DEG[m] else "more"
                sys.stdout.write("\x1b[2K" + f"{short[m]:<6} {span:5.0f}/{EXPECTED_DEG[m]:<4}  {ok}\n")
            sys.stdout.flush()
            if msvcrt.kbhit() and msvcrt.getwch() in ("\r", "\n"):
                break
            time.sleep(0.02)

        calib = {}
        for name, motor in bus.motors.items():
            if name not in todo:
                calib[name] = dev.calibration[name]  # keep existing calibration
                continue
            if name == "wrist_roll":
                calib[name] = MotorCalibration(id=motor.id, drive_mode=0, homing_offset=roll_offset,
                                               range_min=0, range_max=RES - 1)
                continue
            span = hi[name] - lo[name]
            if span < 30 * RES / 360:
                raise SystemExit(f"\n{name}: only {span * 360 / RES:.0f} deg recorded - nothing saved, run again.")
            if span > 330 * RES / 360:
                raise SystemExit(f"\n{name}: {span * 360 / RES:.0f} deg is physically impossible - nothing saved.")
            centre = (lo[name] + hi[name]) / 2
            h = to_offset(round(centre) - HALF)
            # Present = raw - h (mod 4096); shift the unwrapped range into the window centred on 2047.
            m_shift = round((centre - h - HALF) / RES)
            rmin = int(round(lo[name] - h - m_shift * RES))
            rmax = int(round(hi[name] - h - m_shift * RES))
            rmin, rmax = max(0, rmin), min(RES - 1, rmax)
            calib[name] = MotorCalibration(id=motor.id, drive_mode=0, homing_offset=h,
                                           range_min=rmin, range_max=rmax)

        bus.write_calibration(calib)
        dev.calibration = calib
        dev._save_calibration()

        # Verify: registers match and current positions fall inside the new ranges.
        back = bus.read_calibration()
        now = bus.sync_read("Present_Position", normalize=False)
        print("\n\nSaved to", dev.calibration_fpath)
        print("joint    min   max  deg check")
        for name, c in calib.items():
            same = back[name].homing_offset == c.homing_offset and back[name].range_min == c.range_min \
                and back[name].range_max == c.range_max
            inside = c.range_min - 20 <= now[name] <= c.range_max + 20
            print(f"{short.get(name, 'roll'):<6} {c.range_min:5d} {c.range_max:5d} "
                  f"{(c.range_max - c.range_min) * 360 / RES:4.0f} {'OK' if same and inside else 'CHECK!'}")
    finally:
        bus.disconnect(disable_torque=True)


if __name__ == "__main__":
    main()
