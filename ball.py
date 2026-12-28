"""
The ball (Day 3): passes, catches, interceptions, deflections, loose balls,
steals, shots, and every way a possession can end.

Design decisions:
- The ball is a state machine with three modes: Held, Pass, Loose.
      Held  -> Pass             holder passes (aimed where the receiver WILL be)
      Held  -> [ends: shot]     holder shoots (see shot.py); a shot always ends the possession
      Held  -> [ends: steal]    on each NEW contact with a defender: 15% if the ball
                                handler initiated it, 5% if the defender did, blended
      Pass  -> Held             the intended receiver reaches it (or it's thrown into a teammate's body)
      Pass  -> [ends: interception]
      Pass  -> Loose            deflected by a defender (who can't touch it again for 0.3 s)
      Pass  -> [ends: out of bounds]
      Loose -> Held             an offensive player gets to it first; the play goes on
      Loose -> [ends: recovery] a defender gets to it first
      Loose -> [ends: dead ball] it rolls out of bounds (0 points in v1)
      any   -> [ends: shot clock violation] at 0.0
- Passes fly at 40 ft/s in a straight line.
- A pass HEADED into a defender's body (1 ft) is always intercepted, reacted
  or not: bad passes get punished.
- Inside a defender's reach (1-3 ft), the chance of a touch grows with the
  TIME the ball spends in reach (a hazard rate, lambda = 8 per second), but
  only after the defender has REACTED (looked at the court since the throw).
  A pass across a defender's front: ~68% touched. Clipping the edge: ~33%.
  Touches are 75% deflections, 25% interceptions.
- Contested catch: if a reacted defender can reach the spot where the ball is
  caught, he gets a ~55% chance to touch it there. Catching on the far side
  of your defender is risky; catching on the inside (ball side) is clean.
- Shots live in shot.py (Day 4).
"""

from __future__ import annotations

import numpy as np

from physics import PLAYER_RADIUS, REACH, REACTION_TICKS
from state import (
    ARM_REACH, COURT_WIDTH, CROSSOVER_TICKS, HALF_COURT_LENGTH, TICK_SECONDS, GameState, Held,
    Loose, Outcome, Pass, PossessionResult, Team, ball_position, distance_to_hoop,
    held_ball_position, is_three_pointer, shoulders, side_vector,
)

PASS_SPEED = 40.0               # ft/s
# Inside reach but not into the body (after the defender has reacted).
TOUCH_HAZARD = 8.0              # touches per second of exposure (the hazard rate, lambda)
TOUCH_INTERCEPT_SHARE = 0.25    # of touches: 25% interceptions, 75% deflections
# Contested catch: if a reacted defender can reach the spot where the ball is
# caught, he gets a chance at it as if the ball sat in his reach this long.
# 1 - exp(-8 * 0.1) = about 55% touched.
CONTESTED_CATCH_EXPOSURE = 0.1  # seconds
DEFLECT_SPEED_KEPT = 0.5        # a deflected ball keeps half its speed...
DEFLECT_MAX_ANGLE = np.radians(60)   # ...and its direction is knocked off by up to 60 degrees
LOOSE_BALL_FRICTION = 15.0      # ft/s^2: a rolling ball slows down and stops
# Steals (Day 5): a defender's HAND has to get to the BALL. Hazard rate: the
# closer his nearest hand can get to the ball, the higher the chance per
# second, from 0 at full arm's length up to STEAL_HAZARD_MAX with the ball
# right at his shoulder. Body contact only blocks; it no longer steals.
STEAL_HAZARD_MAX = 3.5          # steals per second at point-blank range: tuned so strips are ~4% of possessions
STEAL_CURVE = 2                 # rate ~ (1 - reach/ARM_REACH)^STEAL_CURVE: low at arm's length, steep up close
CROSSOVER_TRIGGER = 1.0         # ft: switch hands once the defender is this far over on the ball side
REFLEX_COOLDOWN_TICKS = 5       # 0.5 s after a crossover before the reflex crosses again (hysteresis:
                                # without it the ball ping-ponged hand to hand as he turned, Day 6)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """
    CONCEPT: distance from a point to a line segment.
    The ball moved from a to b this tick. How close did it pass to point p?
    t says where along the segment the closest point is: 0 = at a, 1 = at b.
    Returns (distance, t).
    """
    d = b - a
    length_sq = float(np.dot(d, d))
    if length_sq < 1e-12:
        return float(np.linalg.norm(p - a)), 0.0
    t = float(np.clip(np.dot(p - a, d) / length_sq, 0.0, 1.0))
    closest = a + t * d
    return float(np.linalg.norm(p - closest)), t


def time_inside_circle(center: np.ndarray, radius: float, a: np.ndarray, b: np.ndarray) -> tuple[float, float] | None:
    """
    Which part of the segment a -> b lies inside a circle? Solves
    |a + t(b - a) - center| = radius for t (a quadratic), then keeps the part
    within this tick (0 <= t <= 1). Returns (t_enter, t_exit) or None.
    """
    d, f = b - a, a - center
    qa, qb, qc = float(np.dot(d, d)), 2 * float(np.dot(f, d)), float(np.dot(f, f)) - radius ** 2
    if qa < 1e-12:
        return (0.0, 1.0) if qc <= 0 else None
    disc = qb * qb - 4 * qa * qc
    if disc < 0:
        return None
    root = np.sqrt(disc)
    t0, t1 = (-qb - root) / (2 * qa), (-qb + root) / (2 * qa)
    t0, t1 = max(t0, 0.0), min(t1, 1.0)
    return (t0, t1) if t0 <= t1 else None


def ray_distance(p: np.ndarray, start: np.ndarray, direction: np.ndarray) -> float:
    """Closest the ball will get to p if it keeps flying straight from start (forward only)."""
    length_sq = float(np.dot(direction, direction))
    if length_sq < 1e-12:
        return float(np.linalg.norm(p - start))
    t = max(0.0, float(np.dot(p - start, direction) / length_sq))
    return float(np.linalg.norm(p - (start + t * direction)))


def out_of_bounds(pos: np.ndarray) -> bool:
    return not (0 <= pos[0] <= COURT_WIDTH and 0 <= pos[1] <= HALF_COURT_LENGTH)


# ---------------------------------------------------------------------------
# Actions the offense can take with the ball
# ---------------------------------------------------------------------------

def lead_point(passer_pos: np.ndarray, receiver_pos: np.ndarray, receiver_vel: np.ndarray,
               speed: float = PASS_SPEED, iterations: int = 8) -> np.ndarray:
    """
    CONCEPT: leading a pass. Aim where the receiver WILL be, assuming they keep
    their current velocity. Flight time depends on where we aim, and where we aim
    depends on flight time, so we guess, re-aim, and repeat. Each round shrinks the
    error by about (receiver speed / pass speed), so 8 rounds gets within a fraction of an inch.
    """
    aim = receiver_pos.copy()
    for _ in range(iterations):
        flight_time = np.linalg.norm(aim - passer_pos) / speed
        aim = receiver_pos + receiver_vel * flight_time
    return aim


def pass_aim(passer, receiver, origin: np.ndarray | None = None) -> np.ndarray:
    """
    Where to throw: lead the receiver, but never past the spot he's heading to
    (he stops there) and never off the court (he can't run out of bounds).
    `origin` is where the ball leaves from (the passer's hand); defaults to his body.
    """
    origin = passer.pos if origin is None else origin
    aim = lead_point(origin, receiver.pos, receiver.vel)
    if receiver.target is not None and \
            np.linalg.norm(aim - receiver.pos) > np.linalg.norm(receiver.target - receiver.pos):
        aim = receiver.target.copy()
    return np.clip(aim, [1.0, 1.0], [COURT_WIDTH - 1.0, HALF_COURT_LENGTH - 1.0])


def throw_pass(state: GameState, receiver: int) -> None:
    assert isinstance(state.ball, Held), "only the ball handler can pass"
    assert state.shot is None, "a shooter in his release is committed: no passing"
    passer = state.players[state.ball.holder]
    target = state.players[receiver]
    release = held_ball_position(state, passer)        # the ball leaves from his hand...
    aim = pass_aim(passer, target, origin=release)
    direction = aim - release                          # ...and is aimed from there too (it used to be aimed
    norm = float(np.linalg.norm(direction))            # from his body center and miss by up to 1.26 ft)
    direction = direction / norm if norm > 1e-9 else np.array([0.0, 1.0])
    state.ball = Pass(passer=passer.player_id, target=receiver,
                      pos=release.copy(), vel=direction * PASS_SPEED,
                      thrown_tick=state.tick)
    state.events.append(f"t={state.tick/10:.1f} pass {passer.player_id} -> {receiver}")


def end(state: GameState, outcome: Outcome, points: int = 0,
        expected_points: float = 0.0, shot_distance: float | None = None,
        shot_tag: str | None = None) -> None:
    state.result = PossessionResult(outcome, points, expected_points, shot_distance, state.tick, shot_tag)
    state.events.append(f"t={state.tick/10:.1f} END: {outcome.value} ({points} pts, {expected_points:.2f} expected)")


# ---------------------------------------------------------------------------
# One tick of ball updates (called after the players have moved)
# ---------------------------------------------------------------------------

def ball_tick(state: GameState) -> None:
    if state.done:
        return
    match state.ball:
        case Held():
            check_steals(state)
        case Pass():
            update_pass(state)
        case Loose():
            update_loose(state)
    if not state.done and state.shot_clock <= 0:
        end(state, Outcome.SHOT_CLOCK)


def hand_to_ball(defender, ball: np.ndarray) -> float:
    """How far the defender's nearest HAND would have to reach to touch the ball."""
    return min(float(np.linalg.norm(s - ball)) for s in shoulders(defender))


def check_steals(state: GameState) -> None:
    """
    CONCEPT: hazard rate again. Each tick, every defender whose hand can reach
    the ball gets a steal chance of 1 - exp(-lambda * dt), with lambda growing
    as the ball gets closer to his shoulder. A ball handler who keeps his body
    between the ball and the defender keeps the ball out of reach.
    """
    if state.shot is not None:
        return          # the ball is going up in the shot: out of reach (blocks would be their own feature)
    ball = ball_position(state)
    for d in state.players:
        if d.team is not Team.DEFENSE:
            continue
        reach = hand_to_ball(d, ball)
        if reach >= ARM_REACH:
            continue
        rate = STEAL_HAZARD_MAX * (1 - reach / ARM_REACH) ** STEAL_CURVE
        if state.rng.random() < 1 - np.exp(-rate * TICK_SECONDS):
            state.events.append(f"t={state.tick/10:.1f} {d.player_id} strips the ball ({reach:.1f} ft reach)")
            end(state, Outcome.STEAL)
            return


def start_crossover(state: GameState, h, new_hand: str, why: str = "") -> None:
    """Switch the ball to new_hand: 0.3 s with the ball crossing in front of his body (exposed)."""
    if h.ball_hand == new_hand or state.tick < h.crossover_until:
        return
    h.ball_hand = new_hand
    h.crossover_until = state.tick + CROSSOVER_TICKS
    state.events.append(f"t={state.tick/10:.1f} {h.player_id} crosses over to his {h.ball_hand}{why}")


def update_dribble(state: GameState) -> None:
    """
    The ball handler's reflex (Day 5): keep the ball in the hand AWAY from his
    defender. When the defender gets over to the ball side, he crosses over.
    It stays on during drives too: a drive starts with the ball in the outside
    hand, but if the defender beats him to that side, the ball has to move.
    (Turning it off during drives was a Day 6 bug: 35-46% of drives got stripped.)
    """
    if not isinstance(state.ball, Held) or state.shot is not None:
        return
    h = state.players[state.ball.holder]
    if h.crossover_until >= 0 and state.tick < h.crossover_until + REFLEX_COOLDOWN_TICKS:
        return                                                  # mid-crossover, or just finished one
    defenders = [p for p in state.players if p.team is Team.DEFENSE]
    if not defenders:
        return
    d = min(defenders, key=lambda p: np.linalg.norm(p.pos - h.pos))
    lateral = float(np.dot(d.pos - h.pos, side_vector(h)))     # + = defender on his right
    ball_side = 1.0 if h.ball_hand == "right" else -1.0
    if lateral * ball_side > CROSSOVER_TRIGGER:                 # defender is on the ball side
        start_crossover(state, h, "left" if h.ball_hand == "right" else "right")


def reach_exposure(p, start: np.ndarray, end_pos: np.ndarray) -> tuple[float, float] | None:
    """
    The part of the ball's path this tick within reach of either of p's hands
    (a circle of ARM_REACH around each shoulder). Returns (t_enter, t_exit) of
    the longer exposure, or None.
    """
    best = None
    for s in shoulders(p):
        inside = time_inside_circle(s, ARM_REACH, start, end_pos)
        if inside is not None and (best is None or inside[1] - inside[0] > best[1] - best[0]):
            best = inside
    return best


def update_pass(state: GameState) -> None:
    """
    Move the pass, then check who it reached along its path this tick.
    Checking the whole path (not just where the ball lands) prevents
    tunneling: at 4 ft per tick it could jump past a defender's hands.
    Players are handled in the order the ball reached them.

    CONCEPT: hazard rate. For each defender who has reacted, the time the
    ball spends inside his reach this tick gives a touch chance of
    1 - exp(-lambda * time). Rolling every tick is correct here: the chances
    multiply out to exactly 1 - exp(-lambda * total time), however the
    exposure is split across ticks.
    """
    ball = state.ball
    start = ball.pos.copy()
    end_pos = start + ball.vel * TICK_SECONDS
    speed = float(np.linalg.norm(ball.vel))
    step_seconds = TICK_SECONDS

    reached = []
    for p in state.players:
        if p.player_id == ball.passer:
            continue
        inside = reach_exposure(p, start, end_pos)   # within reach of one of his hands
        if inside is not None:
            reached.append((inside[0], inside, p))   # ordered by when the ball entered his reach
    reached.sort(key=lambda r: r[0])

    for t_enter, (t0, t1), p in reached:
        if p.team is Team.OFFENSE:
            # Only the intended receiver reaches for it. A teammate standing in
            # the way only "catches" it if it's thrown right into his body.
            if p.player_id != ball.target and point_segment_distance(p.pos, start, end_pos)[0] > PLAYER_RADIUS:
                continue
            catch_point = start + t_enter * (end_pos - start)
            if contested_catch(state, ball, catch_point):
                return
            state.ball = Held(holder=p.player_id)
            state.events.append(f"t={state.tick/10:.1f} caught by {p.player_id}")
            return
        # "Headed directly at the body": the ball usually enters the reach zone
        # a tick BEFORE it would hit the body, so we ask where its straight path
        # is HEADED. No reaction needed: a pass thrown into a defender's chest
        # is a bad pass, and it gets punished.
        if ray_distance(p.pos, start, ball.vel) <= PLAYER_RADIUS:
            state.events.append(f"t={state.tick/10:.1f} pass thrown into defender {p.player_id}'s body")
            end(state, Outcome.INTERCEPTION)
            return
        if p.last_decision_tick < ball.thrown_tick:
            continue                      # hasn't reacted to the pass yet: no exposure counts
        exposure = (t1 - t0) * step_seconds      # seconds the ball spent in his reach this tick
        if state.rng.random() < 1 - np.exp(-TOUCH_HAZARD * exposure):
            if state.rng.random() < TOUCH_INTERCEPT_SHARE:
                state.events.append(f"t={state.tick/10:.1f} intercepted by {p.player_id}")
                end(state, Outcome.INTERCEPTION)
            else:
                deflect(state, p.player_id, at=start + (t0 + t1) / 2 * (end_pos - start))
            return

    ball.pos = end_pos
    if out_of_bounds(ball.pos):
        end(state, Outcome.PASS_OUT_OF_BOUNDS)


def contested_catch(state: GameState, ball: Pass, catch_point: np.ndarray) -> bool:
    """
    The receiver is about to catch the ball at catch_point. Any defender who
    has reacted to the pass and can reach that spot gets a chance at it.
    Returns True if a defender got a hand on it (the possession changed or the
    ball came loose), False if the catch is clean.
    """
    for d in state.players:
        if d.team is not Team.DEFENSE or d.last_decision_tick < ball.thrown_tick:
            continue
        if hand_to_ball(d, catch_point) > ARM_REACH:
            continue
        state.events.append(f"t={state.tick/10:.1f} catch contested by {d.player_id}")
        if state.rng.random() < 1 - np.exp(-TOUCH_HAZARD * CONTESTED_CATCH_EXPOSURE):
            if state.rng.random() < TOUCH_INTERCEPT_SHARE:
                state.events.append(f"t={state.tick/10:.1f} intercepted at the catch by {d.player_id}")
                end(state, Outcome.INTERCEPTION)
            else:
                deflect(state, d.player_id, at=catch_point)
            return True
    return False


def deflect(state: GameState, defender: int, at: np.ndarray) -> None:
    """Knock the ball off course: half the speed, direction off by up to 60 degrees."""
    vel = state.ball.vel * DEFLECT_SPEED_KEPT
    angle = state.rng.uniform(-DEFLECT_MAX_ANGLE, DEFLECT_MAX_ANGLE)
    c, s = np.cos(angle), np.sin(angle)
    vel = np.array([c * vel[0] - s * vel[1], s * vel[0] + c * vel[1]])
    # The tipper can't grab his own deflection until he reacts (0.3 s), so a
    # deflection is a real loose ball, not a delayed interception.
    state.ball = Loose(pos=at.copy(), vel=vel,
                       blocked_until={defender: state.tick + REACTION_TICKS})
    state.events.append(f"t={state.tick/10:.1f} deflected by {defender}")


def update_loose(state: GameState) -> None:
    """Roll and slow down. The first player whose reach the ball passes through gets it."""
    ball = state.ball
    speed = np.linalg.norm(ball.vel)
    if speed > 0:
        new_speed = max(0.0, speed - LOOSE_BALL_FRICTION * TICK_SECONDS)
        ball.vel = ball.vel / speed * new_speed
    start, end_pos = ball.pos.copy(), ball.pos + ball.vel * TICK_SECONDS

    reached = []
    for p in state.players:
        if state.tick < ball.blocked_until.get(p.player_id, -1):
            continue                     # still reacting to his own tip
        inside = reach_exposure(p, start, end_pos)
        if inside is not None:
            dist, _ = point_segment_distance(p.pos, start, end_pos)
            reached.append((inside[0], dist, p))
    if reached:
        _, _, p = min(reached, key=lambda r: (r[0], r[1]))
        if p.team is Team.OFFENSE:
            state.ball = Held(holder=p.player_id)
            state.events.append(f"t={state.tick/10:.1f} loose ball recovered by offense ({p.player_id})")
        else:
            end(state, Outcome.RECOVERY)
        return

    ball.pos = end_pos
    if out_of_bounds(ball.pos):
        end(state, Outcome.DEAD_BALL)


def meet_the_pass(state: GameState) -> None:
    """
    A receiver's reflex: while a pass is in the air, he moves to the point on the
    ball's path closest to him, instead of continuing to a spot the ball may
    reach before he does.
    """
    if not isinstance(state.ball, Pass):
        return
    ball = state.ball
    r = state.players[ball.target]
    speed_sq = float(np.dot(ball.vel, ball.vel))
    t = max(0.0, float(np.dot(r.pos - ball.pos, ball.vel)) / speed_sq)   # seconds until closest point
    r.target = ball.pos + ball.vel * t


def set_loose_ball_chasers(state: GameState) -> None:
    """
    During a loose ball, the nearest player from each team chases it and
    everyone else holds their spot (Day 3 decision: avoids a pile-up).
    """
    if not isinstance(state.ball, Loose):
        return
    ball = state.ball.pos
    for team in (Team.OFFENSE, Team.DEFENSE):
        members = [p for p in state.players if p.team is team]
        chaser = min(members, key=lambda p: np.linalg.norm(p.pos - ball))
        for p in members:
            p.target = ball.copy() if p is chaser else p.pos.copy()
