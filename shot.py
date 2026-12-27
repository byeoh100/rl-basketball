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
  lowers the chance smoothly. Beyond 6 ft, the shooter is open. A defender
  with an offensive player's body between him and the shooter (a screen)
  can't contest at all.
- Speed: a small penalty for shooting on the move, to make players set their feet.
- Release time: you can't shoot instantly.
      inside 4 ft (layup):         immediate
      stationary (< 2 ft/s):       0.5 s
      moving (a pull-up):          1.0 s (he has to gather)
  The shooter is committed during the release (no passing, no cancelling) but
  can still be stripped. The release TIME is set where he starts the shot, but
  the shot itself is measured where he RELEASES it: a gather that carries him
  into layup range becomes a layup. Defense is measured when the ball LEAVES his hands,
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
from state import (TICK_SECONDS, GameState, Held, Outcome, ShotWindup, Team, behind_backboard,
                   distance_to_hoop, is_three_pointer)

# Release times (seconds)
RELEASE_LAYUP = 0.0
RELEASE_SET = 0.5
RELEASE_PULLUP = 1.0
LAYUP_RANGE = 4.0          # ft
CONTEST_RANGE = 6.0        # ft: beyond this, the shooter is open
SCREEN_BLOCK_WIDTH = 1.2   # ft: a teammate's body this close to the line blocks a contest

# Logistic weights (placeholders until fit to NBA data in session 13)
B0 = 0.095                 # baseline
B_LOG_DISTANCE = -0.184    # per unit of ln(feet): jump shots get harder with distance
B_LAYUP = 0.786            # bonus inside LAYUP_RANGE: a different, easier shot
B_CONTEST = -0.08          # per foot a defender is inside CONTEST_RANGE (~10 points at 1 ft)
B_SPEED = -0.02            # per ft/s of speed when the shot started (~4 points at 8 ft/s)
B_BEHIND_BOARD = -3.0      # Day 6: shooting from behind the backboard (a 68% layup drops to ~10%)


def make_probability(distance: float, defender_gap: float, speed: float, behind_board: bool = False) -> float:
    z = (B0
         + B_LOG_DISTANCE * np.log(max(distance, 1.0))      # ln(1) = 0: no blow-up at the rim
         + B_LAYUP * (distance <= LAYUP_RANGE)
         + B_CONTEST * max(0.0, CONTEST_RANGE - defender_gap)
         + B_SPEED * speed
         + B_BEHIND_BOARD * behind_board)
    return float(1.0 / (1.0 + np.exp(-z)))


def release_seconds(distance: float, speed: float) -> float:
    if distance <= LAYUP_RANGE:
        return RELEASE_LAYUP
    return RELEASE_SET if speed < SET_SPEED else RELEASE_PULLUP


def nearest_defender_gap(state: GameState, pos: np.ndarray) -> float:
    return min(float(np.linalg.norm(p.pos - pos)) for p in state.players if p.team is Team.DEFENSE)


def screened_off(state: GameState, defender, shooter) -> bool:
    """
    Is an offensive player's body between this defender and the shooter?
    Then the defender can't contest the shot (he's on the wrong side of a screen).
    """
    a, b = defender.pos, shooter.pos
    d = b - a
    length_sq = float(np.dot(d, d))
    if length_sq < 1e-9:
        return False
    for o in state.players:
        if o.team is not Team.OFFENSE or o is shooter:
            continue
        t = float(np.dot(o.pos - a, d)) / length_sq
        if 0.0 < t < 1.0 and np.linalg.norm(o.pos - (a + t * d)) < SCREEN_BLOCK_WIDTH:
            return True
    return False


def contest_gap(state: GameState, shooter) -> float:
    """
    How open is the shooter? The distance to the nearest defender who can
    actually contest: defenders screened off by an offensive player don't count.
    """
    gaps = [float(np.linalg.norm(p.pos - shooter.pos)) for p in state.players
            if p.team is Team.DEFENSE and not screened_off(state, p, shooter)]
    return min(gaps, default=np.inf)


def start_shot(state: GameState, tag: str = "designed") -> None:
    """The ball handler starts a shot. Layups go up immediately; jump shots take time."""
    assert isinstance(state.ball, Held), "only the ball handler can shoot"
    assert state.shot is None, "already shooting"
    shooter = state.players[state.ball.holder]
    distance = distance_to_hoop(shooter.pos)
    speed = float(np.linalg.norm(shooter.vel))
    seconds = release_seconds(distance, speed)
    state.shot = ShotWindup(shooter.player_id,
                            release_tick=state.tick + round(seconds / TICK_SECONDS),
                            speed_at_start=speed, tag=tag)
    kind = "layup" if seconds == 0 else "set shot" if seconds == RELEASE_SET else "pull-up"
    state.events.append(f"t={state.tick/10:.1f} {shooter.player_id} starts a {kind} from {distance:.1f} ft "
                        f"({seconds:.1f} s release, {tag})")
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
    """
    The ball leaves his hands. Everything is measured NOW, where he releases it:
    distance, 2 vs 3, and the defense. A gather that carries him into layup
    range becomes a layup, like a real drive-and-gather; a late closeout counts.
    """
    shooter = state.players[state.shot.shooter]
    distance = distance_to_hoop(shooter.pos)
    value = 3 if is_three_pointer(shooter.pos) else 2
    gap = contest_gap(state, shooter)          # screened-off defenders can't contest
    behind = behind_backboard(shooter.pos)
    p = make_probability(distance, gap, state.shot.speed_at_start, behind)
    made = state.rng.random() < p
    state.events.append(f"t={state.tick/10:.1f} release: {distance:.1f} ft, nearest contesting defender {gap:.1f} ft, "
                        f"{'BEHIND THE BACKBOARD, ' if behind else ''}{p:.0%} to go in")
    tag = state.shot.tag
    state.shot = None
    end(state, Outcome.SHOT_MADE if made else Outcome.SHOT_MISSED,
        points=value if made else 0, expected_points=p * value, shot_distance=distance,
        shot_tag=tag)


def shot_value_now(state: GameState, shooter) -> float:
    """
    Expected points if he shot right now from where he is (used by decisions:
    "is a pull-up here worth it?"). Uses today's contest and speed; the real
    shot is measured again at release.
    """
    distance = distance_to_hoop(shooter.pos)
    value = 3 if is_three_pointer(shooter.pos) else 2
    p = make_probability(distance, contest_gap(state, shooter), float(np.linalg.norm(shooter.vel)),
                         behind_backboard(shooter.pos))
    return p * value


def hold_shooter(state: GameState) -> None:
    """During the release, the shooter is committed: he stops moving and stays put."""
    if state.shot is not None:
        shooter = state.players[state.shot.shooter]
        shooter.target = shooter.pos.copy()
