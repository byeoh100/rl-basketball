"""
Decision points (Day 4). Every choice a player makes with the ball goes
through one of these functions. Today each one is a hand-written rule.
Later, the learned policy can replace this file without touching the plays:
that's how the agent gets more autonomy (the "options framework": learned
choices at decision points, built-in skills in between).

    decide_shot(state)           -> "forced" / "improvised" / None
    lane_is_open(state, a, b)    -> can a pass from a to b get through?
    pick_open_shooter(state, h)  -> a teammate to kick out to, or None
    pick_drive_side(state, h)    -> "left" / "right"         (Day 6, placeholder)
    should_counter(state, h)     -> change direction now?    (Day 6, placeholder)
    contained_choice(state, h)   -> ("pull-up"|"pass"|"reset", receiver)  (Day 6, placeholder)
"""
from __future__ import annotations

import numpy as np

from ball import pass_aim, point_segment_distance
from shot import CONTEST_RANGE, LAYUP_RANGE, contest_gap, nearest_defender_gap
from state import (ARM_REACH, GameState, Held, PlayerState, Team, behind_backboard, distance_to_hoop,
                   held_ball_position, is_three_pointer, shoulders)

RECEIVER_SPACE = 3.0         # ft: receiver not within a defender's reach (no contested catch)
FORCED_SHOT_SECONDS = 1.5    # shoot no matter what with this little shot clock left


def decide_shot(state: GameState) -> str | None:
    """
    Should whoever has the ball shoot right now, outside the play's plan?
    - forced: the shot clock is about to run out.
    - improvised: COMPLETELY open (no defender within 6 ft) AND a layup or a
      three. Open mid-range jumpers are passed up.
    """
    if not isinstance(state.ball, Held) or state.shot is not None:
        return None
    if state.shot_clock <= FORCED_SHOT_SECONDS:
        return "forced"
    h = state.players[state.ball.holder]
    completely_open = contest_gap(state, h) > CONTEST_RANGE     # screened-off defenders don't count
    good_spot = (distance_to_hoop(h.pos) <= LAYUP_RANGE and not behind_backboard(h.pos)) or is_three_pointer(h.pos)
    return "improvised" if completely_open and good_spot else None


def lane_is_open(state: GameState, passer: PlayerState, receiver: PlayerState) -> bool:
    """
    No defender's HANDS can reach the passing lane (Day 6: measured from each
    shoulder with ARM_REACH, the same reach that deflects and intercepts passes),
    and the receiver isn't within a defender's reach (no contested catch).
    The lane runs from the passer's HAND (where the ball really leaves) to the
    aim point, and shoulders behind the release don't count. Measuring from his
    body center made a close on-ball defender block every pass in every
    direction (25 of 40 contained drives: 100% resets).
    The old version measured from defenders' bodies (2 ft), which was written
    before hands existed: passers threw into lanes the hands could cover.
    """
    release = held_ball_position(state, passer)
    aim = pass_aim(passer, receiver, origin=release)
    path = aim - release
    length = float(np.linalg.norm(path))
    direction = path / length if length > 1e-9 else np.array([0.0, 1.0])
    for d in state.players:
        if d.team is not Team.DEFENSE:
            continue
        for s in shoulders(d):
            if float((s - release) @ direction) <= 0.0:
                continue        # behind the release: a pass thrown AWAY from him doesn't go past his hands
            if point_segment_distance(s, release, aim)[0] < ARM_REACH:
                return False
    return nearest_defender_gap(state, aim) >= RECEIVER_SPACE


def pick_open_shooter(state: GameState, h: PlayerState) -> PlayerState | None:
    """The most open teammate behind the arc, if he's completely open and the lane is clear."""
    shooters = [p for p in state.players if p.team is Team.OFFENSE and p is not h and is_three_pointer(p.pos)]
    for s in sorted(shooters, key=lambda p: -nearest_defender_gap(state, p.pos)):
        if nearest_defender_gap(state, s.pos) > CONTEST_RANGE and lane_is_open(state, h, s):
            return s
    return None


# ---------------------------------------------------------------------------
# Driving (Day 6). PLACEHOLDERS: plain rules, deliberately not tuned, so a
# learned policy has room to beat them. The moves themselves are in moves.py.
# ---------------------------------------------------------------------------
OPEN_SIDE_MARGIN = 0.3       # ft: a defender this far off the line is "shading" a side
MAX_COUNTERS = 1             # counters per drive


def pick_drive_side(state: GameState, h: PlayerState) -> str:
    """
    Attack the open side: the side his defender ISN'T shading (he's always a
    bit off the line from the handler to the rim). Dead center: the ball hand.
    """
    from moves import on_ball_defender, rim_frame
    d = on_ball_defender(state, h)
    if d is None:
        return h.ball_hand
    _, right = rim_frame(h)
    lean = float(np.dot(d.pos - h.pos, right))        # + = defender is shading his right
    if lean > OPEN_SIDE_MARGIN:
        return "left"
    if lean < -OPEN_SIDE_MARGIN:
        return "right"
    return h.ball_hand


def should_counter(state: GameState, h: PlayerState) -> bool:
    """Counter (cross over, go the other way) when cut off, once per drive."""
    from moves import is_cut_off
    return h.counters_used < MAX_COUNTERS and is_cut_off(state, h)


PULL_UP_MIN_POINTS = 0.85    # contained: pull up if the shot from here is worth at least this


def contained_choice(state: GameState, h: PlayerState) -> tuple[str, PlayerState | None]:
    """
    The drive is contained. In order:
      1. pull up, if a shot from here is worth >= PULL_UP_MIN_POINTS expected points
         (the shot model sees the angle, the contest, and the backboard);
      2. pass to the most open teammate with a clear lane (a reset pass);
      3. back out and reset.
    """
    from shot import shot_value_now
    if shot_value_now(state, h) >= PULL_UP_MIN_POINTS:
        return "pull-up", None
    mates = [p for p in state.players if p.team is Team.OFFENSE and p is not h and lane_is_open(state, h, p)]
    if mates:
        return "pass", max(mates, key=lambda p: nearest_defender_gap(state, p.pos))
    return "reset", None
