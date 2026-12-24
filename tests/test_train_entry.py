import os

import pytest

from orange_car.train_entry import link_last


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
def test_last_link_moves_and_keeps_old_checkpoint(tmp_path):
    for step in ("010000", "020000"):
        (tmp_path / step).mkdir()
        (tmp_path / step / "model.txt").write_text(step)
        link_last(tmp_path / step)
        assert (tmp_path / "last" / "model.txt").read_text() == step
    assert (tmp_path / "010000" / "model.txt").exists()
