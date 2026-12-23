"""
Shooting (Day 4): the shot model and the release.

Design decisions:
- Inputs: distance to the hoop, nearest defender's distance, and the shooter's
  speed when he started the shot. Nothing else (no corner/top, no shot clock):
  those are mostly mental and outside the simulation's focus.
- Distance: the log of distance for jump shots (drops fast close in, flattens
  out), plus a separate layup bonus inside 4 ft, because a layup and a jump
  shot are different techniques.
- Defense: only a defender within 6 ft matters. Inside that, every foot closer
  lowers the chance smoothly. Beyond 6 ft, the shooter is open.
- Speed: a small penalty for shooting on the move, to make players set their feet.
- Release time: you can't shoot instantly.
      inside 4 ft (layup):         immediate
      stationary (< 2 ft/s):       0.5 s
      moving (a pull-up):          1.0 s (he has to gather)
  The shooter is committed during the release (no passing, no cancelling) but
  can still be stripped. Defense is measured when the ball LEAVES his hands,
  so a defender who closes out during the release contests the shot, and a
  pull-up's longer gather gives the defense more time.

CONCEPT: logistic regression.
    z = b0 + b_log * ln(distance) + b_layup * [distance <= 4 ft]
           + b_contest * max(0, 6 - defender_gap) + b_speed * speed
    p = 1 / (1 + exp(-z))
z is a plain weighted sum that can be any number; the logistic function
squashes it into a probability. Each weight shifts the log-odds.

The weights below are hand-picked starting points that roughly match NBA
averages (open, set shooters: ~68% at the rim, ~45% from 5 ft, ~38% from 24 ft).
Session 13 replaces them with weights fit to real NBA shot data.
"""
from __future__ import annotations

import numpy as np

from ball import end
from physics import SET_SPEED
from state import (TICK_SECONDS, GameState, Held, Outcome, ShotWindup, Team,
                   distance_to_hoop, is_three_pointer)

# Release times (seconds)
RELEASE_LAYUP = 0.0
RELEASE_SET = 0.5
RELEASE_PULLUP = 1.0
LAYUP_RANGE = 4.0          # ft
CONTEST_RANGE = 6.0        # ft: beyond this, the shooter is open

# Logistic weights (placeholders until fit to NBA data in session 13)
B0 = 0.095                 # baseline
B_LOG_DISTANCE = -0.184    # per unit of ln(feet): jump shots get harder with distance
B_LAYUP = 0.786            # bonus inside LAYUP_RANGE: a different, easier shot
B_CONTEST = -0.08          # per foot a defender is inside CONTEST_RANGE (~10 points at 1 ft)
B_SPEED = -0.02            # per ft/s of speed when the shot started (~4 points at 8 ft/s)


def make_probability(distance: float, defender_gap: float, speed: float) -> float:
    z = (B0
         + B_LOG_DISTANCE * np.log(max(distance, 1.0))      # ln(1) = 0: no blow-up at the rim
         + B_LAYUP * (distance <= LAYUP_RANGE)
         + B_CONTEST * max(0.0, CONTEST_RANGE - defender_gap)
         + B_SPEED * speed)
    return float(1.0 / (1.0 + np.exp(-z)))


def release_seconds(distance: float, speed: float) -> float:
    if distance <= LAYUP_RANGE:
        return RELEASE_LAYUP
    return RELEASE_SET if speed < SET_SPEED else RELEASE_PULLUP


def nearest_defender_gap(state: GameState, pos: np.ndarray) -> float:
    return min(float(np.linalg.norm(p.pos - pos)) for p in state.players if p.team is Team.DEFENSE)


def start_shot(state: GameState) -> None:
    """The ball handler starts a shot. Layups go up immediately; jump shots take time."""
    assert isinstance(state.ball, Held), "only the ball handler can shoot"
    assert state.shot is None, "already shooting"
    shooter = state.players[state.ball.holder]
    distance = distance_to_hoop(shooter.pos)
    speed = float(np.linalg.norm(shooter.vel))
    seconds = release_seconds(distance, speed)
    state.shot = ShotWindup(shooter.player_id,
                            release_tick=state.tick + round(seconds / TICK_SECONDS),
                            speed_at_start=speed)
    kind = "layup" if seconds == 0 else "set shot" if seconds == RELEASE_SET else "pull-up"
    state.events.append(f"t={state.tick/10:.1f} {shooter.player_id} starts a {kind} from {distance:.1f} ft "
                        f"({seconds:.1f} s release)")
    if seconds == 0:
        release(state)


def shot_tick(state: GameState) -> None:
    """Called every tick (after the ball updates): release the shot when its time comes."""
    if state.done or state.shot is None:
        return
    if not isinstance(state.ball, Held) or state.ball.holder != state.shot.shooter:
        state.shot = None            # he lost the ball during the release
        return
    if state.tick >= state.shot.release_tick:
        release(state)


def release(state: GameState) -> None:
    """The ball leaves his hands: measure the defense NOW and decide the shot."""
    shooter = state.players[state.shot.shooter]
    distance = distance_to_hoop(shooter.pos)
    gap = nearest_defender_gap(state, shooter.pos)
    p = make_probability(distance, gap, state.shot.speed_at_start)
    value = 3 if is_three_pointer(shooter.pos) else 2
    made = state.rng.random() < p
    state.events.append(f"t={state.tick/10:.1f} release: {distance:.1f} ft, nearest defender {gap:.1f} ft, "
                        f"{p:.0%} to go in")
    state.shot = None
    end(state, Outcome.SHOT_MADE if made else Outcome.SHOT_MISSED,
        points=value if made else 0, expected_points=p * value, shot_distance=distance)


def hold_shooter(state: GameState) -> None:
    """During the release, the shooter is committed: he stops moving and stays put."""
    if state.shot is not None:
        shooter = state.players[state.shot.shooter]
        shooter.target = shooter.pos.copy()
