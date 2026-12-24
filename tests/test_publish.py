import json

import pytest

from orange_car.publish import clean_copy


def test_model_copy_has_no_local_paths(tmp_path):
    src = tmp_path / "model"
    src.mkdir()
    config = {"dataset": {"root": "D:\\Somewhere\\project\\data\\demos"}, "output_dir": "D:\\Somewhere\\project\\outputs\\train\\act"}
    (src / "train_config.json").write_text(json.dumps(config, indent=1))
    out = clean_copy(src, tmp_path / "copy")
    assert json.loads((out / "train_config.json").read_text()) == {"dataset": {"root": "data/demos"}, "output_dir": "outputs/train/act"}
    (src / "other.json").write_text(json.dumps({"x": "C:\\Users\\someone\\file"}))
    with pytest.raises(SystemExit):
        clean_copy(src, tmp_path / "copy2")
