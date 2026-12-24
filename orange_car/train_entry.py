"""`lerobot-train` that also works for normal Windows users.

LeRobot marks the newest checkpoint with a symbolic link, which Windows only allows with administrator
rights or Developer Mode: training would crash at its first checkpoint (WinError 1314). A directory
junction does the same job without special rights.
"""

import os
from pathlib import Path


def link_last(checkpoint_dir: Path) -> None:
    import _winapi

    link = checkpoint_dir.parent / "last"
    if link.is_junction():
        os.rmdir(link)  # removes the link only, not the checkpoint behind it
    elif link.is_symlink():
        link.unlink()
    _winapi.CreateJunction(str(checkpoint_dir.resolve()), str(link))


def main() -> None:
    from lerobot.scripts import lerobot_train

    if os.name == "nt":
        lerobot_train.update_last_checkpoint = link_last
    if os.environ.get("ORANGE_CAR_GRIP_VARIATION") == "1":
        from orange_car.augment import GripVariation

        make = lerobot_train.make_train_eval_datasets

        def make_varied(cfg):
            train, held_out = make(cfg)
            print("grip variation: on (training episodes only)", flush=True)
            return GripVariation.wrap(train), held_out

        lerobot_train.make_train_eval_datasets = make_varied
    lerobot_train.main()


if __name__ == "__main__":
    main()
