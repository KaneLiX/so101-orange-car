"""Parse the generated command lines with LeRobot's own config classes, so a wrong flag fails here."""

from pathlib import Path

import draccus
import pytest

from orange_car import cameras, commands
from orange_car.cli import parse_log

INDEX = {"front": 2, "wrist": 1}
LISTING = r'''
[in#0 @ 0] "FHD Camera" (video)
[in#0 @ 0]   Alternative name "@device_pnp_\\?\usb#vid_5986&pid_1193&mi_00#6&16c53d1b&0&0000#{65e8773d}\global"
[in#0 @ 0] "icspring camera" (video)
[in#0 @ 0]   Alternative name "@device_pnp_\\?\usb#vid_32e6&pid_9251&mi_00#6&2cb0479d&0&0000#{65e8773d}\global"
[in#0 @ 0] "icspring camera" (video)
[in#0 @ 0]   Alternative name "@device_pnp_\\?\usb#vid_32e6&pid_9251&mi_00#7&2857d67&0&0000#{65e8773d}\global"
[in#0 @ 0] "Microphone" (audio)
[in#0 @ 0]   Alternative name "@device_cm_{33D9A762}\wave_{D9E579EF}"
'''


def test_cameras_resolved_by_usb_port():
    cfg = {"cameras": {"front": "7&2857d67", "wrist": "6&2cb0479d"}}
    devices = cameras.parse_dshow(LISTING)
    assert cameras.resolve(cfg, devices) == INDEX
    with pytest.raises(SystemExit):
        cameras.resolve(cfg, devices[:2])


def test_record_flags(cfg):
    from lerobot.scripts.lerobot_record import RecordConfig

    c = draccus.parse(RecordConfig, args=commands.record(cfg, INDEX, Path("data/x"), 7, resume=True)[4:])
    assert c.robot.cameras["front"].index_or_path == 2 and c.robot.cameras["wrist"].index_or_path == 1
    assert c.robot.cameras["front"].backend == 700  # DirectShow
    assert c.dataset.num_episodes == 7 and c.dataset.push_to_hub is False and c.resume
    assert c.dataset.single_task == cfg["task"]


def test_teleop_flags(cfg):
    from lerobot.scripts.lerobot_teleoperate import TeleoperateConfig

    assert draccus.parse(TeleoperateConfig, args=commands.teleop(cfg, INDEX)[4:]).teleop.port == cfg["teleop"]["port"]


def test_train_flags(cfg):
    from lerobot.configs.train import TrainPipelineConfig

    c = draccus.parse(TrainPipelineConfig, args=commands.train(cfg, Path("data/x"), Path("outputs/y"))[3:])
    assert c.policy.type == "act" and c.policy.use_amp and c.policy.push_to_hub is False
    assert set(c.dataset.image_transforms.tfs) == {"brightness", "contrast", "saturation", "hue"}


def test_parse_log():
    log = "INFO step:1K smpl:8K ep:20 epch:0.4 loss:1.234 grdn:9.0\nINFO step 2000: eval_loss=0.5678\n"
    assert parse_log(log) == ([(1000.0, 1.234)], [(2000, 0.5678)])


def test_motor_writes_are_retried():
    from orange_car.robot_entry import add_write_retries

    class Bus:
        def write(self, data_name, motor, value, *, normalize=True, num_retry=0):
            return num_retry

    add_write_retries(Bus, 5)
    assert Bus().write("Torque_Enable", "gripper", 1, num_retry=0) == 5


def test_overload_flag_is_only_ignored_when_releasing_torque():
    from orange_car.robot_entry import add_write_retries

    class Bus:
        def write(self, data_name, motor, value, *, normalize=True, num_retry=0):
            raise RuntimeError("[RxPacketError] Overload error!")

    add_write_retries(Bus)
    Bus().write("Torque_Enable", "gripper", 0)
    with pytest.raises(RuntimeError):
        Bus().write("Torque_Enable", "gripper", 1)
