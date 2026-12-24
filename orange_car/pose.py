"""Compare leader and follower pose before start-up: the follower jumps to the leader's pose."""

MAX_GAP_DEG = 30.0


def read_gap(cfg: dict) -> dict[str, float]:
    """Leader minus follower for every arm joint, in degrees. Read-only, nothing moves."""
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    leader = SO101Leader(SO101LeaderConfig(port=cfg["teleop"]["port"], id=cfg["teleop"]["id"]))
    follower = SO101Follower(SO101FollowerConfig(port=cfg["robot"]["port"], id=cfg["robot"]["id"]))
    pos = []
    for arm in (leader, follower):
        arm.bus.connect()
        try:
            pos.append(arm.bus.sync_read("Present_Position", num_retry=5))
        finally:
            arm.bus.disconnect(disable_torque=False)
    return {j: pos[0][j] - pos[1][j] for j in pos[0] if j != "gripper"}


def require_similar(gap: dict[str, float], limit: float = MAX_GAP_DEG) -> None:
    print("leader - follower (deg):", "  ".join(f"{j} {g:+.0f}" for j, g in gap.items()))
    far = [j for j, g in gap.items() if abs(g) > limit]
    if far:
        raise SystemExit(f"Pose the black leader like the white follower first: {', '.join(far)} differ by more than {limit:.0f} deg.")
