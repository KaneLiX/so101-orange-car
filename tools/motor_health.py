"""Read-only servo check: communication errors, supply voltage, temperature, load and error flags."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

from orange_car.config import load

FIELDS = ["Present_Voltage", "Present_Temperature", "Present_Load", "Present_Current", "Status", "Torque_Enable"]


def main(reads: int = 100) -> None:
    cfg = load()
    for name, arm in (
        ("follower", SO101Follower(SO101FollowerConfig(port=cfg["robot"]["port"], id=cfg["robot"]["id"]))),
        ("leader", SO101Leader(SO101LeaderConfig(port=cfg["teleop"]["port"], id=cfg["teleop"]["id"]))),
    ):
        bus = arm.bus
        bus.connect(handshake=False)
        try:
            print(f"\n{name} ({bus.port})")
            for m, motor in bus.motors.items():
                failed = 0
                for _ in range(reads):
                    try:
                        bus.read("Present_Position", m, normalize=False, num_retry=0)
                    except ConnectionError:
                        failed += 1
                row = {}
                for f in FIELDS:
                    try:
                        row[f] = bus.read(f, m, normalize=False, num_retry=3)
                    except (ConnectionError, RuntimeError) as e:
                        row[f] = "ERR " + str(e)[-60:]
                volt = row["Present_Voltage"]
                volt = f"{volt / 10:.1f} V" if isinstance(volt, int) else volt
                print(f"  id {motor.id} {m:<14} lost {failed}/{reads}  {volt}  " +
                      "  ".join(f"{k.replace('Present_', '')}={row[k]}" for k in FIELDS[1:]))
        finally:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
