"""
Tests for the Day 4 shot model and release. Run:  pytest   (or: python test_shot.py)
"""
import numpy as np

from ball import throw_pass
from shot import make_probability, release_seconds, start_shot
from sim import tick
from state import DefenseState, GameState, Held, Outcome, PlayState, PlayerState, Team


def test_layups_are_much_easier_than_jump_shots():
    """The layup bonus makes a clear jump at 4 ft (different technique)."""
    assert make_probability(4.0, 10, 0) - make_probability(4.1, 10, 0) > 0.15


def test_jump_shots_get_harder_with_distance_but_flatten():
    p5, p15, p25 = (make_probability(d, 10, 0) for d in (5, 15, 25))
    assert p5 > p15 > p25
    assert (p5 - p15) > (p15 - p25)        # the log curve flattens further out


def test_defender_beyond_6_ft_has_no_effect():
    assert make_probability(24, 6.0, 0) == make_probability(24, 20.0, 0)
    assert make_probability(24, 1.0, 0) < make_probability(24, 4.0, 0) < make_probability(24, 6.0, 0)


def test_moving_shooter_is_penalized():
    assert make_probability(24, 10, 8.0) < make_probability(24, 10, 0.0)


def test_release_times():
    assert release_seconds(3.0, 10.0) == 0.0     # layup range: immediate, even on the move
    assert release_seconds(20.0, 0.5) == 0.5     # set shot
    assert release_seconds(20.0, 8.0) == 1.0     # pull-up


def shooting_state(defender_spot, shooter_vel=(0, 0), seed=0):
    spots = {0: (25, 28), 1: (5, 20), 2: (45, 20), 3: defender_spot, 4: (2, 45), 5: (48, 45)}
    players = [PlayerState(i, Team.OFFENSE if i < 3 else Team.DEFENSE, np.array(s, float), np.zeros(2))
               for i, s in spots.items()]
    players[0].vel = np.array(shooter_vel, float)
    s = GameState(players, Held(0), PlayState(0), DefenseState(0, {3: 0, 4: 1, 5: 2}),
                  rng=np.random.default_rng(seed))
    for p in players:
        p.target = p.pos.copy()
    return s


def test_set_shot_releases_after_half_a_second():
    s = shooting_state(defender_spot=(25, 12))
    start_shot(s)
    ticks = 0
    while not s.done:
        tick(s)
        ticks += 1
    assert ticks == 5 and s.result.outcome in (Outcome.SHOT_MADE, Outcome.SHOT_MISSED)


def test_shooter_cannot_pass_during_release():
    s = shooting_state(defender_spot=(25, 12))
    start_shot(s)
    try:
        throw_pass(s, 1)
        assert False, "pass should be refused"
    except AssertionError as e:
        assert "committed" in str(e)


def test_closeout_during_release_contests_the_shot():
    """A defender who closes in during the release lowers the chance at release time."""
    # 7 ft away. In a 0.5 s release a defender starting from a standstill covers
    # only ~2.5 ft (20 ft/s^2 acceleration), so closeouts must start close.
    open_shot = shooting_state(defender_spot=(25, 21))
    open_shot.players[3].decision_timer = 99                # stays where he is
    start_shot(open_shot)
    while not open_shot.done:
        tick(open_shot)
    closing = shooting_state(defender_spot=(25, 21))
    closing.players[3].decision_timer = 99                 # don't let his rule retarget him
    closing.players[3].target = np.array([25.0, 26.5])     # sprints at the shooter
    start_shot(closing)
    while not closing.done:
        tick(closing)
    assert closing.result.expected_points < open_shot.result.expected_points


def test_shot_is_measured_where_it_is_released():
    """A pull-up started at 6 ft that gathers into layup range is scored as a layup."""
    s = shooting_state(defender_spot=(45, 40), shooter_vel=(0, -15))   # driving at the rim
    s.players[0].pos = np.array([25.0, 11.25])                         # 6 ft from the hoop
    start_shot(s)
    assert s.shot.release_tick == 10                                    # pull-up: 1.0 s, set at the start
    while not s.done:
        tick(s)
    assert s.result.shot_distance < 6.0
    assert np.isclose(s.result.expected_points, 2 * make_probability(s.result.shot_distance, 20, 15.0), atol=0.02)


def test_defender_behind_a_screen_cannot_contest():
    from shot import contest_gap
    s = shooting_state(defender_spot=(25, 25))           # 3 ft away: normally a contest
    assert contest_gap(s, s.players[0]) < 4
    s.players[1].pos = np.array([25.0, 26.5])            # a teammate's body in between
    assert contest_gap(s, s.players[0]) > 6              # screened off: the shooter is open


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed:", name)
