"""
Decision points (Day 4). Every choice a player makes with the ball goes
through one of these functions. Today each one is a hand-written rule.
Later, the learned policy can replace this file without touching the plays:
that's how the agent gets more autonomy (the "options framework": learned
choices at decision points, built-in skills in between).

    decide_shot(state)           -> "forced" / "improvised" / None
    lane_is_open(state, a, b)    -> can a pass from a to b get through?
    pick_open_shooter(state, h)  -> a teammate to kick out to, or None
"""
from __future__ import annotations

from ball import pass_aim, point_segment_distance
from shot import CONTEST_RANGE, LAYUP_RANGE, contest_gap, nearest_defender_gap
from state import GameState, Held, PlayerState, Team, distance_to_hoop, is_three_pointer

PASS_LANE_CLEARANCE = 2.0    # ft: no defender's body (or most of his reach) on the lane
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
    good_spot = distance_to_hoop(h.pos) <= LAYUP_RANGE or is_three_pointer(h.pos)
    return "improvised" if completely_open and good_spot else None


def lane_is_open(state: GameState, passer: PlayerState, receiver: PlayerState) -> bool:
    """No defender near the passing lane, and the receiver isn't within a defender's reach."""
    aim = pass_aim(passer, receiver)
    for d in state.players:
        if d.team is Team.DEFENSE:
            dist, _ = point_segment_distance(d.pos, passer.pos, aim)
            if dist < PASS_LANE_CLEARANCE:
                return False
    return nearest_defender_gap(state, aim) >= RECEIVER_SPACE


def pick_open_shooter(state: GameState, h: PlayerState) -> PlayerState | None:
    """The most open teammate behind the arc, if he's completely open and the lane is clear."""
    shooters = [p for p in state.players if p.team is Team.OFFENSE and p is not h and is_three_pointer(p.pos)]
    for s in sorted(shooters, key=lambda p: -nearest_defender_gap(state, p.pos)):
        if nearest_defender_gap(state, s.pos) > CONTEST_RANGE and lane_is_open(state, h, s):
            return s
    return None
