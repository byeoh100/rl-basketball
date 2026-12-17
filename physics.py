"""
Movement physics (Day 2).

Design decisions:
- Players are circles with position, velocity and acceleration, all as (x, y) vectors.
- Every player has the same top speed and acceleration limit (identical players).
- Players collide and can't overlap. Collisions are what make screens work.
- Offensive players curve around people in their path (a reflex, not learned):
  1.5 ft clearance from defenders, 0.5 ft from teammates. Defenders don't.
- A "set" player (slower than SET_SPEED) can't be pushed: screeners hold their
  ground, and a planted defender stops a drive, like taking a charge.
  Two moving players, or two set players, split the push evenly.
- Defenders react after a pause: every REACTION_TICKS they look at the court
  as it is now and pick a new target. In between, they follow their last decision.
- The ball (next module) gets its speed all at once at release, then flies
  at constant velocity, so it needs no acceleration limit.

CONCEPT: Euler integration. Each tick of length dt:
    velocity += acceleration * dt
    position += velocity * dt
"""

from __future__ import annotations

import numpy as np

from state import (COURT_WIDTH, HALF_COURT_LENGTH, HOOP, TICK_SECONDS, GameState, Loose,
                   PlayerState, Team, ball_position)

# ---------------------------------------------------------------------------
# Tunable numbers. Grouped here so experiments can change them in one place
# (they'll move into a config file on Dec 23).
# ---------------------------------------------------------------------------
MAX_SPEED = 22.0          # ft/s, roughly an NBA sprint
MAX_ACCEL = 20.0          # ft/s^2, about 1 second to reach full speed
ARRIVE_RADIUS = 5.0       # ft: start slowing down this far from the target
PLAYER_RADIUS = 1.0       # ft: body size, used for collisions
LOOKAHEAD_SECONDS = 0.5   # avoidance: how far ahead (in travel time) offense checks for people
LOOKAHEAD_MIN = 5.0       # ft: but always at least this far, so a player starting a cut
                          # right next to a defender still sees him
AVOID_CLEARANCE_DEFENDER = 1.5   # ft of space offense tries to leave around defenders
AVOID_CLEARANCE_TEAMMATE = 0.5   # ft around teammates: tight enough to rub off a screen
SET_SPEED = 2.0           # ft/s: slower than this counts as "set" and can't be pushed
REACH = 3.0              # ft: catching/steal reach (used by the ball module)
REACTION_TICKS = 3        # 0.3 s: how often a defender re-reads the court
GUARD_DISTANCE = 4.0      # ft: how far a defender stays off their player, toward the hoop
STEAL_CHANCE_PER_CONTACT = 0.15   # used by the ball module


def clamp_length(v: np.ndarray, max_len: float) -> np.ndarray:
    """Shorten a vector to max_len if it's longer, keeping its direction."""
    length = np.linalg.norm(v)
    if length > max_len:
        return v / length * max_len
    return v


def avoidance_velocity(p: PlayerState, players: list[PlayerState],
                       ball_pos: np.ndarray | None = None) -> np.ndarray:
    """
    CONCEPT: obstacle avoidance (Craig Reynolds), the offense's built-in reflex.
    1. Look ahead along the direction of travel, LOOKAHEAD_SECONDS of travel
       (about 11 ft at a sprint), but never less than LOOKAHEAD_MIN (5 ft):
       a slow player just starting a cut still needs to see a defender
       standing right in front of him.
    2. Find the nearest player inside that corridor. The corridor is wide enough
       for two bodies plus a clearance: 1.5 ft for defenders, only 0.5 ft for
       teammates, so cutters still run tight off their screeners.
    3. Return a sideways velocity away from them, stronger the closer they are.
    Defenders don't do this (Day 2/3 decision): they push straight at their
    spot, get caught on screens, and can learn ways around them in version 2.
    """
    if p.team is not Team.OFFENSE:
        return np.zeros(2)
    speed = np.linalg.norm(p.vel)
    if speed < 0.5:
        return np.zeros(2)                 # standing still: nothing to avoid
    heading = p.vel / speed
    lookahead = max(speed * LOOKAHEAD_SECONDS, LOOKAHEAD_MIN)

    nearest, nearest_ahead, nearest_side = None, np.inf, 0.0
    for o in players:
        if o is p:
            continue
        rel = o.pos - p.pos
        ahead = float(np.dot(rel, heading))                      # distance along my path
        side = float(heading[0] * rel[1] - heading[1] * rel[0])  # cross product: + left, - right
        clearance = AVOID_CLEARANCE_DEFENDER if o.team is Team.DEFENSE else AVOID_CLEARANCE_TEAMMATE
        half_width = 2 * PLAYER_RADIUS + clearance
        if 0 < ahead < lookahead and abs(side) < half_width and ahead < nearest_ahead:
            nearest, nearest_ahead, nearest_side = o, ahead, side
    if nearest is None:
        return np.zeros(2)

    # Steer away from the side the obstacle is on. Dead ahead: pick left,
    # so the result stays deterministic.
    away = -1.0 if nearest_side > 0 else 1.0
    # A play can override the side: "inside" goes around on the ball side,
    # "outside" on the far side. (Only for defenders in the way; teammates
    # are always passed on whichever side is clearer.)
    # (Not when this player has the ball himself: then there's no "ball side".)
    if (p.cut_side and ball_pos is not None and nearest.team is Team.DEFENSE
            and np.linalg.norm(ball_pos - p.pos) > 1e-6):
        rel_ball = ball_pos - p.pos
        ball_side = 1.0 if heading[0] * rel_ball[1] - heading[1] * rel_ball[0] > 0 else -1.0
        away = ball_side if p.cut_side == "inside" else -ball_side
    perpendicular = np.array([-heading[1], heading[0]]) * away
    urgency = 1.0 - nearest_ahead / lookahead          # 0 = far away, 1 = about to touch
    return perpendicular * MAX_SPEED * urgency


def steering_acceleration(p: PlayerState, players: list[PlayerState] | None = None,
                          ball_pos: np.ndarray | None = None) -> np.ndarray:
    """
    CONCEPT: steering (Craig Reynolds).
    1. Desired velocity: point at the target at top speed, slowing down
       inside ARRIVE_RADIUS so the player doesn't overshoot.
       Offensive players add a sideways avoidance velocity (above).
    2. Steering = desired velocity - current velocity (the correction needed).
    3. Turn that correction into an acceleration, capped at MAX_ACCEL,
       so turns and stops take time. Avoidance shares the same cap, so
       players curve around people instead of jumping sideways.
    """
    if p.target is None:
        desired = np.zeros(2)                         # no target: try to stop
    else:
        to_target = p.target - p.pos
        dist = np.linalg.norm(to_target)
        if dist < 1e-6:
            desired = np.zeros(2)
        else:
            speed = MAX_SPEED * min(1.0, dist / ARRIVE_RADIUS)   # "arrive"
            desired = to_target / dist * speed
    if players is not None and p.target is not None:
        desired = clamp_length(desired + avoidance_velocity(p, players, ball_pos), MAX_SPEED)
    # The acceleration that would fix the velocity in one tick, then capped.
    needed = (desired - p.vel) / TICK_SECONDS
    return clamp_length(needed, MAX_ACCEL)


def integrate(p: PlayerState, players: list[PlayerState] | None = None,
              ball_pos: np.ndarray | None = None) -> None:
    """Euler integration for one player, one tick. Pass `players` to turn on avoidance."""
    acc = steering_acceleration(p, players, ball_pos)
    p.vel = clamp_length(p.vel + acc * TICK_SECONDS, MAX_SPEED)
    p.pos = p.pos + p.vel * TICK_SECONDS


def is_set(p: PlayerState) -> bool:
    """A player who is nearly stopped is 'set': a screener, or a planted defender."""
    return np.linalg.norm(p.vel) < SET_SPEED


def inverse_mass(p: PlayerState) -> float:
    """
    CONCEPT: mass in collisions. Each body is pushed in proportion to
    1 / mass. A set player has infinite mass (1/mass = 0), so they don't
    move and the other player takes the whole push. Moving players have
    equal mass, so they split it.
    """
    return 0.0 if is_set(p) else 1.0


def resolve_collisions(players: list[PlayerState]) -> None:
    """
    Players can't overlap. For every overlapping pair:
    1. Push them apart along the line between their centers. Each one's share
       of the push is proportional to its inverse mass, so a set player
       (screener or planted defender) doesn't move at all.
    2. Cancel the part of their velocity heading into each other, shared
       the same way (so they don't keep pushing on the next tick).

    CONCEPT: this checks every pair, so the work grows with n^2.
    6 players = 15 pairs, trivial. 100,000 agents = ~5 billion pairs per tick.
    At that scale you'd use a grid and only check nearby cells (spatial hashing).
    """
    min_dist = 2 * PLAYER_RADIUS
    for i in range(len(players)):
        for j in range(i + 1, len(players)):
            a, b = players[i], players[j]
            delta = b.pos - a.pos
            dist = np.linalg.norm(delta)
            if dist >= min_dist:
                continue
            # Direction from a to b. If they're exactly on top of each other,
            # pick a fixed direction so the result stays deterministic.
            normal = delta / dist if dist > 1e-9 else np.array([1.0, 0.0])
            overlap = min_dist - dist

            wa, wb = inverse_mass(a), inverse_mass(b)
            if wa + wb == 0:          # both set: neither is "heavier", so split evenly
                wa = wb = 1.0
            share_a, share_b = wa / (wa + wb), wb / (wa + wb)

            a.pos = a.pos - normal * overlap * share_a
            b.pos = b.pos + normal * overlap * share_b
            # Relative speed along the normal; negative means approaching.
            approach = np.dot(b.vel - a.vel, normal)
            if approach < 0:
                a.vel = a.vel + normal * approach * share_a
                b.vel = b.vel - normal * approach * share_b


def keep_in_bounds(p: PlayerState) -> None:
    """Players stay on the half court. Hitting a line stops motion into it."""
    lo = np.array([PLAYER_RADIUS, PLAYER_RADIUS])
    hi = np.array([COURT_WIDTH - PLAYER_RADIUS, HALF_COURT_LENGTH - PLAYER_RADIUS])
    clamped = np.clip(p.pos, lo, hi)
    hit = clamped != p.pos
    p.vel = np.where(hit, 0.0, p.vel)
    p.pos = clamped


def guard_spot(offensive_player: PlayerState) -> np.ndarray:
    """A spot between the player and the hoop, GUARD_DISTANCE off the player."""
    to_hoop = HOOP - offensive_player.pos
    dist = np.linalg.norm(to_hoop)
    if dist < 1e-6:
        return offensive_player.pos.copy()
    return offensive_player.pos + to_hoop / dist * min(GUARD_DISTANCE, dist)


def update_defender_targets(state: GameState) -> None:
    """
    The reaction pause. Each defender counts down; at zero they read the court
    as it is NOW, pick a new target, and restart the countdown. Between
    decisions they keep heading toward the old target, so a sudden cut
    isn't answered until their next decision.
    """
    if isinstance(state.ball, Loose):
        return   # during a loose ball, ball.py decides where everyone goes
    for p in state.players:
        if p.team is not Team.DEFENSE:
            continue
        if p.decision_timer > 0:
            p.decision_timer -= 1
            continue
        assigned = state.defense.assignments[p.player_id]
        p.target = guard_spot(state.players[assigned])
        p.decision_timer = REACTION_TICKS
        p.last_decision_tick = state.tick


def stagger_reactions(state: GameState) -> None:
    """Start defenders at different points in their countdown, so they don't all react on the same tick."""
    defenders = [p for p in state.players if p.team is Team.DEFENSE]
    for k, p in enumerate(defenders):
        p.decision_timer = k % (REACTION_TICKS + 1)


def physics_tick(state: GameState, collisions: bool = True) -> None:
    """Advance every player by one tick. Offense targets are set elsewhere (plays, Day 4)."""
    update_defender_targets(state)
    for p in state.players:
        integrate(p, state.players, ball_position(state))
    if collisions:
        resolve_collisions(state.players)
    for p in state.players:
        keep_in_bounds(p)
    state.tick += 1
    state.shot_clock = round(state.shot_clock - TICK_SECONDS, 6)   # round: avoid 0.1 float drift
