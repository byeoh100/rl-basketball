"""
Tests for the Day 3 ball rules. Run:  pytest   (or: python test_ball.py)
"""
import numpy as np

from ball import (PASS_SPEED, ball_tick, check_steals, contested_catch, hand_to_ball, lead_point,
                  point_segment_distance, throw_pass, update_dribble, update_pass)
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


def run_reach_pass(seed, reacted=True, off_line=1.8):
    """
    Defender off_line ft from the passing line: inside his hands' reach (2.5 ft
    from a shoulder), outside his body. The pass leaves from the passer's hand,
    so the line is measured from there.
    """
    from state import held_ball_position
    s = make_state({0: (25, 30), 1: (5, 30), 2: (40, 10), 3: (15, 40), 4: (48, 45), 5: (25, 45)}, seed)
    line_y = held_ball_position(s, s.players[0])[1]
    s.players[1].pos[1] = line_y
    s.players[3].pos[1] = line_y + off_line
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


def touched(off_line, n=1500):
    res = [run_reach_pass(seed, off_line=off_line) for seed in range(n)]
    return 1 - res.count("through") / len(res), res


def test_touches_split_about_25_75_into_interceptions_and_deflections():
    _, res = touched(1.8, 3000)
    touches = res.count("intercept") + res.count("deflect")
    assert touches > 300
    assert 0.20 < res.count("intercept") / touches < 0.30


def test_pass_across_the_front_is_riskier_than_the_edge():
    """Hazard rate: more time within a defender's hands = more touches."""
    front, _ = touched(1.3)
    edge, _ = touched(3.0)
    assert front > edge + 0.2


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


def steal_setup(defender_spot, ball_hand, seed=0):
    """Handler at (25, 30) facing the hoop (down); one defender."""
    s = make_state({0: (25, 30), 1: (10, 20), 2: (40, 20), 3: defender_spot, 4: (48, 45), 5: (2, 45)}, seed)
    h = s.players[0]
    h.facing = np.array([0.0, -1.0])
    h.ball_hand = ball_hand
    s.players[3].facing = np.array([0.0, 1.0])
    return s


def steal_rate(defender_spot, ball_hand, ticks=30, n=300):
    stolen = 0
    for seed in range(n):
        s = steal_setup(defender_spot, ball_hand, seed)
        for _ in range(ticks):
            check_steals(s)
            if s.done:
                stolen += 1
                break
    return stolen / n


def test_body_between_ball_and_defender_protects_it():
    """
    Facing down, his right hand is toward -x. A defender on his -x side can reach
    a ball in the right hand, but not one in the left (the body is in between).
    """
    exposed = steal_rate((22.5, 28.0), "right")
    protected = steal_rate((22.5, 28.0), "left")
    assert exposed > 0.15 and protected < exposed / 3


def test_out_of_reach_means_no_steals():
    assert steal_rate((25, 22), "right") == 0.0


def test_crossover_reflex_moves_the_ball_away_from_the_defender():
    s = steal_setup((20.5, 28.0), "right")          # defender over on the ball (right/-x) side, with space
    update_dribble(s)
    h = s.players[0]
    assert h.ball_hand == "left" and h.crossover_until == s.tick + 3
    s.tick += 3
    from state import ball_position
    assert hand_to_ball(s.players[3], ball_position(s)) > 3.0     # now on the far side


def test_pass_leaves_from_the_hand():
    from state import held_ball_position
    s = make_state({0: (25, 30), 1: (10, 30), 2: (40, 10), **FAR})
    s.players[0].facing = np.array([0.0, -1.0])
    hand = held_ball_position(s, s.players[0]).copy()
    throw_pass(s, 1)
    assert np.allclose(s.ball.pos, hand)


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


def test_no_strips_during_a_shot():
    from shot import start_shot
    s = steal_setup((22.5, 28.0), "right")
    start_shot(s, "designed")
    for _ in range(30):
        check_steals(s)
    assert not s.done



def test_crossover_moves_the_ball_from_the_old_hand_to_the_new_one():
    from state import held_ball_position, side_vector
    s = steal_setup((20.5, 28.0), "right")
    h = s.players[0]
    before = float(np.dot(held_ball_position(s, h) - h.pos, side_vector(h)))
    update_dribble(s)
    sides = []
    for _ in range(4):
        sides.append(float(np.dot(held_ball_position(s, h) - h.pos, side_vector(h))))
        s.tick += 1
    assert before > 1.0                                   # right hand
    assert np.isclose(sides[0], before)                   # starts where it was
    assert all(a > b for a, b in zip(sides, sides[1:]))   # moves steadily across
    assert sides[-1] < -1.0                               # ends in the left hand
