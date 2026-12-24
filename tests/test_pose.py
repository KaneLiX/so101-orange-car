import pytest

from orange_car.pose import require_similar


def test_large_pose_gap_blocks_start():
    require_similar({"shoulder_pan": 12.0, "elbow_flex": -5.0})
    with pytest.raises(SystemExit, match="elbow_flex"):
        require_similar({"shoulder_pan": 12.0, "elbow_flex": -46.0})
