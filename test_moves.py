"""Day 6: dribble moves (driving line, counter) and their placeholder decision rules."""
import numpy as np

import drills
from decisions import pick_drive_side, should_counter
from moves import (counter, drive_heading, drive_target, is_cut_off, rim_frame, start_drive, clear_drives,
                   RIM_SPOT)
from state import Pass


def handler_vs(defender_xy, holder_xy=(25.0, 30.0)):
    s = drills.mini_game({0: holder_xy}, {5: (defender_xy, 0)}, holder=0)
    return s, s.players[0], s.players[1]


def test_attacks_the_side_the_defender_is_not_shading():
    # Facing the rim from (25, 30), his right is -x. A defender shading toward -x shades his right.
    s, h, _ = handler_vs((23.5, 27.0))
    assert pick_drive_side(s, h) == "left"
    s, h, _ = handler_vs((26.5, 27.0))
    assert pick_drive_side(s, h) == "right"


def test_dead_center_defender_means_ball_hand_side():
    s, h, _ = handler_vs((25.0, 27.0))
    h.ball_hand = "left"
    assert pick_drive_side(s, h) == "left"


def test_driving_line_is_45_degrees_toward_the_drive_side():
    s, h, _ = handler_vs((25.0, 27.0))
    start_drive(s, h, "right")
    to_rim, right = rim_frame(h)
    heading = drive_heading(h)
    assert np.isclose(heading @ to_rim, np.cos(np.radians(45)))
    assert np.isclose(heading @ right, np.sin(np.radians(45)))


def test_starting_a_drive_does_not_force_a_crossover():
    """The reflex decides the hand; a forced crossover in the defender's face got stripped (Day 6 bug)."""
    s, h, _ = handler_vs((25.0, 27.0))
    h.ball_hand = "left"
    start_drive(s, h, "right")
    assert h.ball_hand == "left" and h.crossover_until <= s.tick


def test_defender_on_the_line_cuts_him_off_but_one_beside_it_does_not():
    s, h, _ = handler_vs((25.0, 20.0))          # far away: not cut off
    start_drive(s, h, "right")
    assert not is_cut_off(s, h)
    on_line = h.pos + drive_heading(h) * 2.5
    s.players[1].pos = on_line
    assert is_cut_off(s, h) and should_counter(s, h)


def test_counter_switches_side_and_hand_once():
    s, h, _ = handler_vs((25.0, 27.0))
    start_drive(s, h, "right")
    s.tick += 5
    counter(s, h)
    assert h.drive_side == "left" and h.ball_hand == "left" and h.counters_used == 1
    s.players[1].pos = h.pos + drive_heading(h) * 2.5
    assert not should_counter(s, h)               # placeholder rule: one counter per drive


def test_once_past_he_stays_on_the_way_to_the_rim():
    s, h, d = handler_vs((25.0, 27.0))
    start_drive(s, h, "right")
    d.pos = np.array([25.0, 33.0])                # defender behind him: hip is past
    assert np.allclose(drive_target(s, h), RIM_SPOT) and h.turned_corner
    d.pos = np.array([25.0, 27.0])                # defender recovers in front
    assert np.allclose(drive_target(s, h), RIM_SPOT)   # latched: no drifting back to the line


def test_drive_ends_when_he_gives_up_the_ball():
    s, h, _ = handler_vs((25.0, 27.0))
    start_drive(s, h, "right")
    s.ball = Pass(passer=0, target=0, pos=h.pos.copy(), vel=np.zeros(2), thrown_tick=0)
    clear_drives(s)
    assert h.drive_side is None and not h.turned_corner


def test_calibration_driving_line_gets_past_about_a_third_of_the_time():
    """Day 6 calibration target: a driver with no moves beats a set tight-man defender ~35% of the time."""
    r = drills.drive_line(96)
    assert 20 <= int(r["beat him"].rstrip("%")) <= 50


def test_beaten_means_trailing_not_side_by_side():
    from state import has_beaten
    s, h, d = handler_vs((25.0, 27.0))
    h.pos, d.pos = np.array([20.0, 20.0]), np.array([22.0, 20.0])     # hip to hip
    assert not has_beaten(h, d)
    d.pos = np.array([21.0, 23.0])                                    # trailing by more than 2 ft
    assert has_beaten(h, d)


def test_reaction_times_vary_but_are_reproducible():
    from physics import next_reaction
    s1, _, _ = handler_vs((25.0, 27.0)); s2, _, _ = handler_vs((25.0, 27.0))
    a = [next_reaction(s1) for _ in range(400)]
    b = [next_reaction(s2) for _ in range(400)]
    assert a == b                                    # same seed, same reactions
    assert set(a) == {1, 2, 3} and 1.85 < np.mean(a) < 2.15


def test_behind_the_backboard_is_a_much_worse_shot():
    from shot import make_probability
    from state import behind_backboard
    assert behind_backboard(np.array([25.0, 2.5])) and not behind_backboard(np.array([25.0, 7.0]))
    assert not behind_backboard(np.array([1.5, 2.0]))                 # corner three: not behind the board
    assert make_probability(2.75, 10, 0, behind_board=True) < make_probability(2.75, 10, 0) - 0.4


def test_no_layup_from_behind_the_board():
    from plays import finish_at_rim
    s, h, _ = handler_vs((40.0, 40.0), holder_xy=(25.0, 2.5))
    assert not finish_at_rim(s, h) and s.shot is None


def test_contained_when_stalled_and_the_instinct_picks_something():
    from decisions import contained_choice
    from moves import is_contained, track_drive
    s, h, d = handler_vs((25.0, 26.5))
    start_drive(s, h, "right")
    track_drive(s, h)
    s.tick += 6                                       # 0.6 s with no progress, defender in front
    assert is_contained(s, h)
    choice, receiver = contained_choice(s, h)
    assert choice in ("pull-up", "pass", "reset")
    assert (receiver is None) == (choice != "pass")


def test_reset_backs_away_from_the_rim():
    from moves import start_reset
    from state import distance_to_hoop
    s, h, _ = handler_vs((25.0, 26.5))
    start_drive(s, h, "right")
    start_reset(s, h)
    assert h.drive_side is None and distance_to_hoop(h.reset_to) > distance_to_hoop(h.pos) + 4


def test_reset_from_the_baseline_goes_up_the_floor_not_out_of_bounds():
    from moves import start_reset
    s, h, _ = handler_vs((44.0, 9.0), holder_xy=(41.0, 1.0))
    start_reset(s, h)
    x, y = h.reset_to
    assert y >= 5.25 + 4.0 - 1e-6 and 3.0 < x < 47.0


def test_defenders_read_every_0_2_seconds_on_average():
    """The timer must produce the drawn gap (1/2/3 ticks), not one tick more (Day 3 off-by-one)."""
    s, h, d = handler_vs((25.0, 26.0))
    from sim import tick
    gaps, last = [], d.last_decision_tick
    for k in range(400):
        h.target = np.array([15.0 if (k // 15) % 2 == 0 else 35.0, 30.0])
        tick(s)
        if s.done:
            break
        if d.last_decision_tick != last:
            gaps.append(d.last_decision_tick - last)
            last = d.last_decision_tick
    assert set(gaps) <= {1, 2, 3} and 1.8 < np.mean(gaps) < 2.2


def test_pass_is_aimed_from_the_hand():
    from ball import pass_aim, throw_pass
    from state import held_ball_position
    s = drills.mini_game({0: (25.0, 30.0), 1: (5.0, 30.0)}, {5: ((40.0, 40.0), 0)}, holder=0)
    release = held_ball_position(s, s.players[0]).copy()
    aim = pass_aim(s.players[0], s.players[1], origin=release)
    throw_pass(s, 1)
    to_aim = (aim - release) / np.linalg.norm(aim - release)
    assert np.allclose(s.ball.vel / np.linalg.norm(s.ball.vel), to_aim)


def test_close_defender_does_not_block_a_pass_thrown_away_from_him():
    from decisions import lane_is_open
    # handler at (25, 30) facing the rim; defender right in front; teammate behind him up the floor
    s = drills.mini_game({0: (25.0, 30.0), 1: (25.0, 44.0)}, {5: ((25.0, 27.5), 0)}, holder=0)
    s.players[0].facing = np.array([0.0, -1.0])
    s.players[2].facing = np.array([0.0, 1.0])
    assert lane_is_open(s, s.players[0], s.players[1])
    # ...but a pass straight through him is blocked
    s2 = drills.mini_game({0: (25.0, 30.0), 1: (25.0, 15.0)}, {5: ((25.0, 27.5), 0)}, holder=0)
    s2.players[0].facing = np.array([0.0, -1.0])
    assert not lane_is_open(s2, s2.players[0], s2.players[1])


def test_rotator_tracks_the_man_he_rotated_to():
    from state import guarded_man
    from plays import new_possession
    s = new_possession(6, 0, 1)
    helper, rotator = 5, 6
    s.defense.helper, s.defense.rotator = helper, rotator
    assert guarded_man(s, s.players[rotator]) is s.players[s.defense.assignments[helper]]
    assert guarded_man(s, s.players[7]) is s.players[s.defense.assignments[7]]


def test_counter_is_not_cut_short_by_the_contained_check():
    from moves import is_contained, track_drive
    s, h, _ = handler_vs((25.0, 26.5))
    start_drive(s, h, "right")
    track_drive(s, h)
    s.tick += 4
    counter(s, h)                       # crossover running
    s.tick += 2
    assert not is_contained(s, h)       # mid-crossover: not judged
    s.tick += 2
    assert not is_contained(s, h)       # fresh attack after the counter: stall clock restarted


def test_reset_from_behind_the_rim_stays_on_his_side():
    from moves import start_reset
    for x, side in ((20.0, -1), (30.0, 1)):
        s, h, _ = handler_vs((40.0, 40.0), holder_xy=(x, 3.0))
        start_reset(s, h)
        assert np.sign(h.reset_to[0] - 25.0) == side
