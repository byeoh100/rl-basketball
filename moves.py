"""
Dribble moves (Day 6). These are SKILLS: how a move is executed. They make no
decisions. Which side to attack and when to counter are decision points in
decisions.py (hand-written placeholders today, the learner's actions later).
Drills call these functions directly with scripted timing, so the moves can
be measured on their own.

Stage 1 (this file): the driving line, the counter, and the reset.
    start_drive(state, h, side)  attack one side of the defender
    counter(state, h)            cross over and attack the other side
    start_reset(state, h)        back out toward the arc, then attack again
    drive_target(state, h)       where the driver should run this tick
    is_contained(state, h)       the drive isn't working (stalled / out of room / too long)
Stage 2 will add the hesitation; stage 3 fakes.

Geometry: "left"/"right" are as seen by the handler facing the rim.

Why a fixed angle (Day 6 finding): we first aimed at a point just outside the
defender's shoulder. But the defender mirrors the driver, so that point slid
sideways every tick and the driver chased it across the court, never cut off,
until he ran into another defender. The line has to be fixed relative to the
rim, not to the defender. 30 degrees ran into the defender's chest; 45 works.
"""
from __future__ import annotations

import numpy as np

from ball import start_crossover
from state import (COURT_WIDTH, HOOP, TICK_SECONDS, GameState, Held, PlayerState, Team, behind_backboard,
                   distance_to_hoop, has_beaten)

DRIVE_ANGLE = np.radians(45)   # the driving line: this far off the line to the rim, toward the drive side
CARROT = 12.0           # ft: the target sits this far ahead along the line (a "carrot" he chases).
                        # Far enough that "arrive" braking never caps his speed (at 6 ft it held
                        # him to ~18 ft/s, below his 22 ft/s dribbling top speed: a Day 6 bug).
RIM_SPOT = HOOP + np.array([0.0, 1.5])    # where a drive finishes (just short of the rim)
CUT_OFF_DISTANCE = 3.0  # ft: a defender within this distance...
CUT_OFF_WIDTH = 2.0     # ft: ...whose center is this close to the driving line (bodies would collide) has cut him off
STALL_SECONDS = 0.5     # contained: no progress toward the rim for this long...
STALL_PROGRESS = 0.5    # ...(progress = getting at least this many ft closer than his best so far)
MAX_DRIVE_SECONDS = 1.5 # contained: driving this long without getting past
EDGE_ROOM = 3.0         # contained: within this many ft of a sideline or the baseline
RESET_DISTANCE = 5.0    # a reset backs out this far, away from the rim...
RESET_MAX_RADIUS = 30.0 # ...but no farther than 30 ft out (a few steps past the arc)
RESET_UP = 4.0          # ...and to a spot at least this far in front of the rim (never toward the baseline)


def rim_frame(h: PlayerState) -> tuple[np.ndarray, np.ndarray]:
    """(toward the rim, to his right) unit vectors, from the handler's spot."""
    to_rim = HOOP - h.pos
    to_rim = to_rim / max(np.linalg.norm(to_rim), 1e-9)
    return to_rim, np.array([to_rim[1], -to_rim[0]])


def side_sign(side: str) -> float:
    return 1.0 if side == "right" else -1.0


def on_ball_defender(state: GameState, h: PlayerState) -> PlayerState | None:
    """His assigned defender if there is one, otherwise the nearest defender."""
    from defense import defender_of
    d = defender_of(state, h.player_id)
    if d is not None:
        return d
    defenders = [p for p in state.players if p.team is Team.DEFENSE]
    return min(defenders, key=lambda p: np.linalg.norm(p.pos - h.pos)) if defenders else None


def is_beaten(h: PlayerState, d: PlayerState | None) -> bool:
    """Past him: the defender is trailing (state.has_beaten, the same test help defense uses)."""
    return has_beaten(h, d)


def outside_hand(side: str) -> str:
    """Attack right with the ball in the right hand (the defender is on his inside)."""
    return side


def start_drive(state: GameState, h: PlayerState, side: str) -> None:
    """
    Begin attacking `side` of the defender. The hand is left to the dribble
    reflex (ball away from the defender, which on a drive is the outside hand).
    Forcing a crossover here put the ball in the defender's face on every new
    drive after a reset: 33% of isolations ended in steals (a Day 6 bug).
    """
    h.drive_side, h.counters_used, h.turned_corner = side, 0, False
    h.drive_start_tick, h.drive_best, h.drive_best_tick = state.tick, distance_to_hoop(h.pos), state.tick
    h.reset_to = None
    state.events.append(f"t={state.tick/10:.1f} {h.player_id} drives {side}")


def counter(state: GameState, h: PlayerState) -> None:
    """Change direction: cross over to the other hand and attack the other side."""
    side = "left" if h.drive_side == "right" else "right"
    h.drive_side = side
    h.counters_used += 1
    h.drive_start_tick = h.drive_best_tick = state.tick    # a counter starts a fresh attack
    start_crossover(state, h, outside_hand(side), " (counter)")


def drive_heading(h: PlayerState) -> np.ndarray:
    """Unit direction of the driving line: DRIVE_ANGLE off the line to the rim, toward drive_side."""
    to_rim, right = rim_frame(h)
    return to_rim * np.cos(DRIVE_ANGLE) + right * side_sign(h.drive_side) * np.sin(DRIVE_ANGLE)


def drive_target(state: GameState, h: PlayerState) -> np.ndarray:
    """
    The driving line. Until his hip is past the defender, run at DRIVE_ANGLE
    toward the drive side (the target is a point CARROT ft ahead on that line).
    Once past, turn the corner and go to the rim, and stay on that path even
    if the defender recovers (otherwise he'd flip back to the line and drift wide).
    """
    if h.reset_to is not None:
        return h.reset_to.copy()                  # backing out to reset
    d = on_ball_defender(state, h)
    if h.drive_side is not None and not h.turned_corner and is_beaten(h, d):
        h.turned_corner = True                     # hysteresis: once past, stay on the way to the rim
        state.events.append(f"t={state.tick/10:.1f} {h.player_id} turns the corner")
    if h.drive_side is None or h.turned_corner:
        return RIM_SPOT.copy()
    return h.pos + drive_heading(h) * CARROT


def is_cut_off(state: GameState, h: PlayerState) -> bool:
    """
    The defender beat him to the spot: he's within CUT_OFF_DISTANCE, ahead of
    the handler, and his body is on the driving line (center within
    CUT_OFF_WIDTH of it), so they'd collide.
    """
    d = on_ball_defender(state, h)
    if h.drive_side is None or d is None or h.turned_corner or is_beaten(h, d):
        return False
    rel = d.pos - h.pos
    if np.linalg.norm(rel) > CUT_OFF_DISTANCE:
        return False
    heading = drive_heading(h)
    ahead = float(rel @ heading)
    return ahead > 0 and float(np.linalg.norm(rel - heading * ahead)) < CUT_OFF_WIDTH


def track_drive(state: GameState, h: PlayerState) -> None:
    """Remember the closest he's gotten to the rim on this drive, and when (for 'stalled')."""
    dist = distance_to_hoop(h.pos)
    if dist < h.drive_best - STALL_PROGRESS:
        h.drive_best, h.drive_best_tick = dist, state.tick


def is_contained(state: GameState, h: PlayerState) -> bool:
    """
    The drive isn't working (any one):
      stalled:     defender still in front and no progress toward the rim for STALL_SECONDS
      out of room: within EDGE_ROOM of a sideline or the baseline, or the drive is
                   about to take him behind the backboard
      too long:    MAX_DRIVE_SECONDS without getting past
    Once he's past (turned the corner), the drive is working: never contained.
    """
    if h.drive_side is None or h.turned_corner or h.reset_to is not None:
        return False
    if state.tick < h.crossover_until:
        return False        # mid-crossover (a counter): let the move finish before judging the drive
    d = on_ball_defender(state, h)
    if is_beaten(h, d):
        return False
    stalled = (state.tick - h.drive_best_tick) * TICK_SECONDS >= STALL_SECONDS
    x, y = h.pos
    ahead = h.pos + drive_heading(h) * 2.0
    out_of_room = x < EDGE_ROOM or x > COURT_WIDTH - EDGE_ROOM or y < EDGE_ROOM or behind_backboard(ahead)
    too_long = (state.tick - h.drive_start_tick) * TICK_SECONDS >= MAX_DRIVE_SECONDS
    return stalled or out_of_room or too_long


def start_reset(state: GameState, h: PlayerState) -> None:
    """
    Back out toward the arc: RESET_DISTANCE ft farther from the rim along his
    angle to it, but never toward the baseline or a sideline (the spot stays
    at least RESET_UP ft in front of the rim and EDGE_ROOM + 1 ft in from the
    sidelines). Backing out "away from the rim" from the baseline used to point
    out of bounds, and he reset every tick in the corner (a Day 6 bug).
    """
    rel = h.pos - HOOP
    radius = min(float(np.linalg.norm(rel)) + RESET_DISTANCE, RESET_MAX_RADIUS)
    rel = np.array([rel[0], max(rel[1], 0.0)])               # behind the rim: keep his SIDE of the court
    # (arctan2 behind the rim on the left gave about -2.7 rad, which the clip
    # below turned into the RIGHT side: he reset across the backboard)
    theta = float(np.arctan2(rel[1], rel[0]))
    lo = float(np.arcsin(min(1.0, RESET_UP / radius)))
    theta = float(np.clip(theta, lo, np.pi - lo))            # stay in front of the rim, out toward the arc
    spot = HOOP + radius * np.array([np.cos(theta), np.sin(theta)])
    spot[0] = np.clip(spot[0], EDGE_ROOM + 1, COURT_WIDTH - EDGE_ROOM - 1)
    h.reset_to = spot
    h.drive_side, h.turned_corner = None, False
    state.events.append(f"t={state.tick/10:.1f} {h.player_id} is contained: backs out to reset")


def reset_done(h: PlayerState) -> bool:
    return h.reset_to is not None and float(np.linalg.norm(h.pos - h.reset_to)) < 1.0


def clear_drives(state: GameState) -> None:
    """A drive belongs to the ball: anyone without it isn't driving."""
    holder = state.ball.holder if isinstance(state.ball, Held) else None
    for p in state.players:
        if p.player_id != holder:
            p.drive_side, p.counters_used, p.turned_corner = None, 0, False
            p.reset_to = None
