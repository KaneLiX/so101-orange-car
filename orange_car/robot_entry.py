"""Run lerobot-record / -teleoperate / -rollout with retries on motor register writes.

LeRobot switches torque on and off without retrying, so a single lost packet on the servo bus aborts
the whole session (seen: "Failed to write 'Torque_Enable' on id_=3 ... There is no status packet!").
Repeating the write of a register is harmless.

A gripper that squeezes an object reports "Overload error" in its replies (its built-in protection).
LeRobot raises on that while switching torque off, which would leave the remaining joints powered, so
for torque-off the flag is only logged: the servo did execute the command.
Usage: python -m orange_car.robot_entry lerobot_record <flags>
"""

import importlib
import logging
import sys

RETRIES = 5


def add_write_retries(bus_class, retries: int = RETRIES) -> None:
    original = bus_class.write

    def write(self, data_name, motor, value, *, normalize=True, num_retry=0):
        try:
            return original(self, data_name, motor, value, normalize=normalize, num_retry=max(num_retry, retries))
        except RuntimeError as e:
            releasing = data_name in ("Torque_Enable", "Lock") and value == 0
            if not (releasing and "Overload" in str(e)):
                raise
            logging.warning("%s: overload flag while releasing torque (it was gripping something)", motor)

    bus_class.write = write


def main() -> None:
    from lerobot.motors.feetech import FeetechMotorsBus

    script = sys.argv.pop(1)
    add_write_retries(FeetechMotorsBus)
    importlib.import_module(f"lerobot.scripts.{script}").main()


if __name__ == "__main__":
    main()
