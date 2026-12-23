"""
Tests for the Day 3 ball rules. Run:  pytest   (or: python test_ball.py)
"""
import numpy as np

from ball import (CONTACT_END, PASS_SPEED, STEAL_DEFENDER_INITIATED, STEAL_HANDLER_INITIATED,
                  ball_tick, contested_catch, lead_point, point_segment_distance, steal_chance,
                  throw_pass, update_pass)
from state import (DefenseState, GameState, Held, Loose, Outcome, Pass, PlayState,
                   PlayerState, Team)


def make_state(spots, seed=0, ball=None):
    """spots: {player_id: (x, y)}; ids 0-2 offense, 3-5 defense."""
    players = [PlayerState(i, Team.OFFENSE if i < 3 else Team.DEFENSE,
                           np.array(s, float), np.zeros(2)) for i, s in spots.items()]
    return GameState(players, ball or Held(0), PlayState(0),
                     DefenseState(0, {3: 0, 4: 1, 5: 2}), rng=np.random.default_rng(seed))


FAR = {3: (2, 45), 4: (48, 45), 5: (25, 45)}   # defenders parked out of the way


def test_point_segment_distance():
    d, t = point_segment_distance(np.array([5.0, 3.0]), np.array([0.0, 0.0]), np.array([10.0, 0.0]))
    assert np.isclose(d, 3.0) and np.isclose(t, 0.5)
    d, t = point_segment_distance(np.array([-4.0, 3.0]), np.array([0.0, 0.0]), np.array([10.0, 0.0]))
    assert np.isclose(d, 5.0) and t == 0.0          # closest point is the start of the segment


def test_lead_pass_meets_a_moving_receiver():
    passer = np.array([25.0, 30.0])
    receiver, vel = np.array([10.0, 20.0]), np.array([0.0, -15.0])
    aim = lead_point(passer, receiver, vel)
    flight = np.linalg.norm(aim - passer) / PASS_SPEED
    assert np.linalg.norm(receiver + vel * flight - aim) < 0.05


def test_clean_pass_is_caught():
    s = make_state({0: (25, 30), 1: (10, 30), 2: (40, 10), **FAR})
    throw_pass(s, 1)
    for _ in range(10):
        ball_tick(s)
    assert isinstance(s.ball, Held) and s.ball.holder == 1 and not s.done


def test_pass_into_defender_body_is_always_intercepted():
    for seed in range(50):
        s = make_state({0: (25, 30), 1: (5, 30), 2: (40, 10), 3: (15, 30), 4: (48, 45), 5: (25, 45)}, seed)
        throw_pass(s, 1)
        for _ in range(10):
            ball_tick(s)
            if s.done:
                break
        assert s.result.outcome is Outcome.INTERCEPTION


def run_reach_pass(seed, reacted=True, off_line=2.5):
    """Defender off_line ft from the passing line: inside reach, outside the body."""
    s = make_state({0: (25, 30), 1: (5, 30), 2: (40, 10), 3: (15, 30 + off_line), 4: (48, 45), 5: (25, 45)}, seed)
    if reacted:
        s.players[3].last_decision_tick = 0     # looked at the court right as the pass was thrown
    throw_pass(s, 1)
    for _ in range(10):
        ball_tick(s)
        if s.done or not isinstance(s.ball, Pass):
            break
    if s.done:
        return "intercept"
    return "deflect" if isinstance(s.ball, Loose) else "through"


def expected_touch(off_line):
    chord = 2 * np.sqrt(3.0 ** 2 - off_line ** 2)          # feet of path inside his 3 ft reach
    return 1 - np.exp(-8.0 * chord / PASS_SPEED)            # hazard rate over the time spent there


def test_touch_chance_follows_the_hazard_rate():
    """At 2.5 ft off the line: ~49% touched, split 25/75 into interceptions/deflections."""
    outcomes = [run_reach_pass(seed) for seed in range(4000)]
    n, p = len(outcomes), expected_touch(2.5)
    assert abs(outcomes.count("intercept") / n - 0.25 * p) < 0.025
    assert abs(outcomes.count("deflect") / n - 0.75 * p) < 0.03
    assert abs(outcomes.count("through") / n - (1 - p)) < 0.03


def test_pass_across_the_front_is_riskier_than_the_edge():
    def touched(off_line):
        res = [run_reach_pass(seed, off_line=off_line) for seed in range(1500)]
        return 1 - res.count("through") / len(res)
    front, edge = touched(1.2), touched(2.8)
    assert front > edge + 0.25
    assert abs(front - expected_touch(1.2)) < 0.04 and abs(edge - expected_touch(2.8)) < 0.04


def test_defender_who_has_not_reacted_cannot_touch_it():
    """Reaction time (2b): no look at the court since the throw, so the pass goes by."""
    outcomes = {run_reach_pass(seed, reacted=False) for seed in range(200)}
    assert outcomes == {"through"}


def test_pass_into_body_is_intercepted_even_without_reacting():
    s = make_state({0: (25, 30), 1: (5, 30), 2: (40, 10), 3: (15, 30), 4: (48, 45), 5: (25, 45)})
    assert s.players[3].last_decision_tick < 0        # never reacted
    throw_pass(s, 1)
    for _ in range(10):
        ball_tick(s)
        if s.done:
            break
    assert s.result.outcome is Outcome.INTERCEPTION


def contest(seed, defender_spot, reacted=True):
    """Call the contested-catch rule directly: receiver catching at (13, 30)."""
    s = make_state({0: (25, 30), 1: (10, 30), 2: (40, 10), 3: defender_spot, 4: (48, 45), 5: (25, 45)}, seed)
    if reacted:
        s.players[3].last_decision_tick = 0
    throw_pass(s, 1)
    return "touched" if contested_catch(s, s.ball, np.array([13.0, 30.0])) else "clean"


def test_catch_inside_a_defenders_reach_is_contested():
    """Defender 2 ft from the catch point: about 55% of catches get touched."""
    res = [contest(seed, (13.0, 32.0)) for seed in range(3000)]
    assert abs(res.count("touched") / len(res) - (1 - np.exp(-0.8))) < 0.03


def test_catch_out_of_reach_is_clean():
    assert {contest(seed, (13.0, 34.0)) for seed in range(200)} == {"clean"}


def test_unreacted_defender_cannot_contest_the_catch():
    assert {contest(seed, (13.0, 32.0), reacted=False) for seed in range(200)} == {"clean"}


def test_steal_rolls_once_per_contact():
    """Standing in contact for many ticks rolls for a steal only once."""
    rolls = 0
    for seed in range(300):
        s = make_state({0: (25, 30), 1: (10, 20), 2: (40, 20), 3: (25, 28), 4: (48, 45), 5: (2, 45)}, seed)
        for _ in range(30):
            ball_tick(s)
            if s.done:
                break
        rolls += 1
        assert len([e for e in s.events if "contact" in e]) == 1
    assert rolls == 300


def test_contact_ends_only_past_the_margin():
    s = make_state({0: (25, 30), 1: (10, 20), 2: (40, 20), 3: (25, 28), 4: (48, 45), 5: (2, 45)}, seed=1)
    ball_tick(s)
    s.players[3].pos = np.array([25.0, 30 - (CONTACT_END - 0.2)])   # inside the margin: still touching
    ball_tick(s)
    assert (0, 3) in s.contacts or s.done
    s.players[3].pos = np.array([25.0, 30 - (CONTACT_END + 0.2)])   # past the margin: contact over
    ball_tick(s)
    assert (0, 3) not in s.contacts


def test_steal_chance_blends_by_who_initiated():
    s = make_state({0: (25, 30), 1: (10, 20), 2: (40, 20), 3: (25, 28), 4: (48, 45), 5: (2, 45)})
    handler, defender = s.players[0], s.players[3]
    handler.vel, defender.vel = np.array([0.0, -10.0]), np.zeros(2)     # driver runs into him
    assert np.isclose(steal_chance(handler, defender), STEAL_HANDLER_INITIATED)
    handler.vel, defender.vel = np.zeros(2), np.array([0.0, 10.0])      # defender steps into him
    assert np.isclose(steal_chance(handler, defender), STEAL_DEFENDER_INITIATED)
    handler.vel, defender.vel = np.array([0.0, -7.0]), np.array([0.0, 3.0])   # 70/30
    assert np.isclose(steal_chance(handler, defender), 0.7 * 0.15 + 0.3 * 0.05)


def test_shot_clock_violation():
    s = make_state({0: (25, 30), 1: (10, 20), 2: (40, 20), **FAR})
    s.shot_clock = 0.0
    ball_tick(s)
    assert s.result.outcome is Outcome.SHOT_CLOCK


def test_deflector_cannot_grab_his_own_tip_right_away():
    """The tipper is blocked for his reaction time, even with the ball in his hands' reach."""
    s = make_state({0: (25, 30), 1: (10, 20), 2: (40, 20), 3: (25, 20), 4: (48, 45), 5: (2, 45)},
                   ball=Loose(pos=np.array([25.0, 21.5]), vel=np.zeros(2), blocked_until={3: 3}))
    ball_tick(s)                      # tick 0: blocked
    assert not s.done and isinstance(s.ball, Loose)
    s.tick = 3
    ball_tick(s)                      # tick 3: reacted, grabs it
    assert s.result.outcome is Outcome.RECOVERY


def test_deflected_ball_out_of_bounds_is_a_dead_ball():
    s = make_state({0: (25, 30), 1: (10, 20), 2: (40, 20), **FAR},
                   ball=Loose(pos=np.array([49.5, 30.0]), vel=np.array([20.0, 0.0])))
    ball_tick(s)
    assert s.result.outcome is Outcome.DEAD_BALL and s.result.points == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed:", name)
