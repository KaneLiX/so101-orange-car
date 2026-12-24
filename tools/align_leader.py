"""
Align the LEADER calibration to the FOLLOWER using one shared physical pose.

Why: in degrees mode LeRobot maps   follower_deg = leader_deg   where
     deg = (present - (range_min + range_max) / 2) * 360 / 4095.
That assumes the middle of each arm's range is the same physical pose. On this pair the leader's
mechanical ranges are wider than the follower's (e.g. shoulder_lift ~200 deg vs ~125 deg), so the
range midpoints are different poses and the arms disagree by up to tens of degrees.

What this does (follower calibration is NOT changed):
  1. You pose the follower by hand; it then holds that pose (torque on, goal = current position,
     it does not move on its own).
  2. You pose the leader to match it exactly.
  3. For every joint except the gripper, the leader's homing offset is set so its present position
     equals the follower's, and its range limits are made symmetric around the FOLLOWER's range
     midpoint (leader limits are never used for motion, only for this midpoint).
     -> in this pose both arms report identical degrees, and they move 1:1 from there.
  4. Gripper keeps its own calibration (it is mapped 0..100 % open, not in degrees).

Usage:  python align_leader.py
"""

import json
import msvcrt
import sys

from lerobot.motors import MotorCalibration
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

RES = 4096
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def wait_enter() -> None:
    while msvcrt.kbhit():
        msvcrt.getwch()
    input()


def to_offset(h: int) -> int:
    h = ((h + 2048) % RES) - 2048
    return max(-2047, h)


def deg(cal: MotorCalibration, present: float) -> float:
    return (present - (cal.range_min + cal.range_max) / 2) * 360 / (RES - 1)


def main() -> None:
    fol = SO101Follower(SO101FollowerConfig(port="COM4", id="my_follower"))
    lead = SO101Leader(SO101LeaderConfig(port="COM3", id="my_leader"))
    if not fol.calibration or not lead.calibration:
        raise SystemExit("Calibrate both arms first (auto_calibrate.py follower / leader).")

    fb, lb = fol.bus, lead.bus
    fb.connect()
    lb.connect()
    torque_on = False
    try:
        # Make sure the motors hold exactly the calibration in the files.
        fb.disable_torque()
        lb.disable_torque()
        fb.write_calibration(fol.calibration)
        lb.write_calibration(lead.calibration)

        print("\nSTEP 1  Pose the WHITE follower by hand in")
        print("        an open pose (no joint at a stop),")
        print("        keep holding it, press ENTER.")
        print("        It will then hold that pose itself.")
        wait_enter()
        f_now = fb.sync_read("Present_Position", normalize=False, num_retry=5)
        fb.sync_write("Goal_Position", f_now, normalize=False)
        fb.enable_torque()
        torque_on = True
        print("        Follower is holding. You can let go.")

        print("\nSTEP 2  Pose the BLACK leader to match the")
        print("        follower exactly (every joint, incl.")
        print("        wrist roll). Press ENTER.")
        wait_enter()
        f_now = fb.sync_read("Present_Position", normalize=False, num_retry=5)
        l_now = lb.sync_read("Present_Position", normalize=False, num_retry=5)

        new_cal = dict(lead.calibration)
        report = []
        for j in JOINTS:
            fc, lc = fol.calibration[j], lead.calibration[j]
            F, L = int(f_now[j]), int(l_now[j])
            raw = (L + lc.homing_offset) % RES  # Present = Actual - Homing_Offset
            h_new = to_offset(raw - F)
            if j == "wrist_roll":
                rmin, rmax = 0, RES - 1
            else:
                shift = F - L  # leader positions move by this amount in the new frame
                lo, hi = lc.range_min + shift, lc.range_max + shift
                if lo < 0 or hi > RES - 1:
                    raise SystemExit(f"{j}: leader range would cross 0/4095 ({lo}..{hi}). "
                                     "Poses probably don't match - nothing saved, run again.")
                s = fc.range_min + fc.range_max  # 2 * follower midpoint
                a = max(s / 2 - lo, hi - s / 2) + 20
                rmin = int(max(0, round(s / 2 - a)))
                rmax = s - rmin
                if rmax > RES - 1:
                    rmax = RES - 1
                    rmin = s - rmax
                if rmin < 0:
                    raise SystemExit(f"{j}: cannot centre leader range on follower midpoint - nothing saved.")
            new_cal[j] = MotorCalibration(id=lc.id, drive_mode=0, homing_offset=h_new,
                                          range_min=rmin, range_max=rmax)
            report.append((j, deg(lc, L) - deg(fc, F)))

        lb.write_calibration(new_cal)
        lead.calibration = new_cal
        lead._save_calibration()

        l_after = lb.sync_read("Present_Position", normalize=False, num_retry=5)
        print("\nSaved", lead.calibration_fpath)
        print("joint   before  after (leader-follower deg)")
        for j, before in report:
            after = deg(new_cal[j], int(l_after[j])) - deg(fol.calibration[j], int(f_now[j]))
            label = {"shoulder_pan": "pan", "shoulder_lift": "lift", "elbow_flex": "elbow",
                     "wrist_flex": "wrist", "wrist_roll": "roll"}[j]
            print(f"{label:<7} {before:6.1f} {after:6.1f}")

        print("\nHOLD the white follower, then press ENTER")
        print("to release its torque.")
        wait_enter()
    finally:
        if torque_on:
            fb.disable_torque()
        fb.disconnect(disable_torque=True)
        lb.disconnect(disable_torque=True)


if __name__ == "__main__":
    main()
