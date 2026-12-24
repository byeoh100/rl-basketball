"""
Tests for the Day 2 physics. Run:  pytest   (or: python test_physics.py)
Each test checks one rule we designed.
"""
import numpy as np

from physics import MAX_SPEED, PLAYER_RADIUS, integrate, physics_tick, resolve_collisions
from state import PlayerState, Team


def player(pid, pos, vel=(0, 0), target=None):
    return PlayerState(pid, Team.OFFENSE, np.array(pos, float), np.array(vel, float),
                       target=None if target is None else np.array(target, float))


def test_speed_never_exceeds_max():
    p = player(0, (0, 0), target=(50, 47))
    for _ in range(100):
        integrate(p)
        assert np.linalg.norm(p.vel) <= MAX_SPEED + 1e-9


def test_player_cannot_stop_instantly():
    """Acceleration limit: at full speed, one tick later you're still moving."""
    p = player(0, (25, 25), vel=(MAX_SPEED, 0), target=None)
    integrate(p)
    assert np.linalg.norm(p.vel) > 0


def test_player_arrives_and_settles():
    p = player(0, (10, 10), target=(30, 10))
    for _ in range(100):
        integrate(p)
    assert np.linalg.norm(p.pos - p.target) < 0.5


def test_collisions_leave_no_overlap():
    a, b = player(0, (25, 25), vel=(10, 0)), player(1, (26, 25), vel=(-10, 0))
    resolve_collisions([a, b])
    assert np.linalg.norm(b.pos - a.pos) >= 2 * PLAYER_RADIUS - 1e-9
    assert np.dot(b.vel - a.vel, np.array([1.0, 0])) >= 0   # no longer approaching


def test_set_screener_does_not_move():
    """A set player (nearly stopped) takes none of the push; the mover takes all of it."""
    screener = player(0, (25, 25), vel=(0, 0))
    defender = player(1, (26.5, 25), vel=(-15, 0))
    resolve_collisions([screener, defender])
    assert np.array_equal(screener.pos, np.array([25.0, 25.0]))
    assert np.array_equal(screener.vel, np.zeros(2))
    assert np.linalg.norm(defender.pos - screener.pos) >= 2 * PLAYER_RADIUS - 1e-9
    assert defender.vel[0] >= 0        # stopped going into the screener


def test_two_moving_players_split_the_push():
    a, b = player(0, (25, 25), vel=(10, 0)), player(1, (26, 25), vel=(-10, 0))
    resolve_collisions([a, b])
    assert np.isclose(25 - a.pos[0], b.pos[0] - 26)   # each moved the same amount


def test_backpedaling_is_slower_than_running_forward():
    from physics import BACKPEDAL_SPEED_FACTOR
    fwd = player(0, (25, 25), target=(25, 400)); fwd.facing = np.array([0.0, 1.0])
    back = player(1, (25, 25), target=(25, -400)); back.facing = np.array([0.0, 1.0])   # faces up, moves down
    for _ in range(30):
        integrate(fwd); integrate(back)
    assert np.linalg.norm(back.vel) <= MAX_SPEED * BACKPEDAL_SPEED_FACTOR + 1e-6
    assert np.linalg.norm(fwd.vel) > np.linalg.norm(back.vel) + 5


def test_braking_is_stronger_than_accelerating():
    """Stopping from full speed takes less distance than reaching full speed."""
    p = player(0, (0, 25), vel=(MAX_SPEED, 0))
    stop_dist = 0.0
    while np.linalg.norm(p.vel) > 0.1:
        x = p.pos[0]; integrate(p); stop_dist += p.pos[0] - x
    q = player(1, (0, 25), target=(500, 25))
    go_dist = 0.0
    while np.linalg.norm(q.vel) < MAX_SPEED - 0.1:
        x = q.pos[0]; integrate(q); go_dist += q.pos[0] - x
    assert stop_dist < go_dist * 0.8


def test_same_start_same_result():
    """Determinism: the physics has no hidden randomness."""
    from demo_movement import run
    f1, _ = run(collisions=True)
    f2, _ = run(collisions=True)
    assert all(np.array_equal(x, y) for x, y in zip(f1, f2))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed:", name)
