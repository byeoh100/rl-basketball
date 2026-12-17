"""
Movement physics (Day 2).

Design decisions:
- Players are circles with position, velocity and acceleration, all as (x, y) vectors.
- Every player has the same top speed and acceleration limit (identical players).
- Players collide and can't overlap. Collisions are what make screens work.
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

from state import COURT_WIDTH, HALF_COURT_LENGTH, HOOP, TICK_SECONDS, GameState, PlayerState, Team

# ---------------------------------------------------------------------------
# Tunable numbers. Grouped here so experiments can change them in one place
# (they'll move into a config file on Dec 23).
# ---------------------------------------------------------------------------
MAX_SPEED = 22.0          # ft/s, roughly an NBA sprint
MAX_ACCEL = 20.0          # ft/s^2, about 1 second to reach full speed
ARRIVE_RADIUS = 5.0       # ft: start slowing down this far from the target
PLAYER_RADIUS = 1.0       # ft: body size, used for collisions
REACH = 3.0               # ft: catching/steal reach (used by the ball module)
REACTION_TICKS = 3        # 0.3 s: how often a defender re-reads the court
GUARD_DISTANCE = 4.0      # ft: how far a defender stays off their player, toward the hoop
STEAL_CHANCE_PER_CONTACT = 0.15   # used by the ball module


def clamp_length(v: np.ndarray, max_len: float) -> np.ndarray:
    """Shorten a vector to max_len if it's longer, keeping its direction."""
    length = np.linalg.norm(v)
    if length > max_len:
        return v / length * max_len
    return v


def steering_acceleration(p: PlayerState) -> np.ndarray:
    """
    CONCEPT: steering (Craig Reynolds).
    1. Desired velocity: point at the target at top speed, slowing down
       inside ARRIVE_RADIUS so the player doesn't overshoot.
    2. Steering = desired velocity - current velocity (the correction needed).
    3. Turn that correction into an acceleration, capped at MAX_ACCEL,
       so turns and stops take time.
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
    # The acceleration that would fix the velocity in one tick, then capped.
    needed = (desired - p.vel) / TICK_SECONDS
    return clamp_length(needed, MAX_ACCEL)


def integrate(p: PlayerState) -> None:
    """Euler integration for one player, one tick."""
    acc = steering_acceleration(p)
    p.vel = clamp_length(p.vel + acc * TICK_SECONDS, MAX_SPEED)
    p.pos = p.pos + p.vel * TICK_SECONDS


def resolve_collisions(players: list[PlayerState]) -> None:
    """
    Players can't overlap. For every overlapping pair:
    1. Push both apart along the line between their centers, half each.
    2. Cancel the part of their velocity heading into each other
       (so they don't keep pushing on the next tick).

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
            a.pos = a.pos - normal * overlap / 2
            b.pos = b.pos + normal * overlap / 2
            # Relative speed along the normal; negative means approaching.
            approach = np.dot(b.vel - a.vel, normal)
            if approach < 0:
                a.vel = a.vel + normal * approach / 2
                b.vel = b.vel - normal * approach / 2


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
    for p in state.players:
        if p.team is not Team.DEFENSE:
            continue
        if p.decision_timer > 0:
            p.decision_timer -= 1
            continue
        assigned = state.defense.assignments[p.player_id]
        p.target = guard_spot(state.players[assigned])
        p.decision_timer = REACTION_TICKS


def stagger_reactions(state: GameState) -> None:
    """Start defenders at different points in their countdown, so they don't all react on the same tick."""
    defenders = [p for p in state.players if p.team is Team.DEFENSE]
    for k, p in enumerate(defenders):
        p.decision_timer = k % (REACTION_TICKS + 1)


def physics_tick(state: GameState, collisions: bool = True) -> None:
    """Advance every player by one tick. Offense targets are set elsewhere (plays, Day 4)."""
    update_defender_targets(state)
    for p in state.players:
        integrate(p)
    if collisions:
        resolve_collisions(state.players)
    for p in state.players:
        keep_in_bounds(p)
    state.tick += 1
    state.shot_clock -= TICK_SECONDS
