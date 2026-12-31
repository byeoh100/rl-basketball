"""
Defensive schemes (Day 4).

Design decisions:
- Base positioning: "ball-you-man". Each defender stays between his man and
  the hoop, SHADED TOWARD THE BALL, and sags into the paint the farther his
  man is from the ball (help position).
- Three schemes, chosen at random each possession (version 1: the defense
  doesn't learn yet). The offense never sees the scheme's name, only where
  defenders stand.
      0 tight man:    stays close, denies, stays home (no sag, no help). Fights OVER screens.
      1 sagging man:  packs the paint. When a driver beats his man and gets
                      within 10 ft of the rim, the NEAREST defender helps and
                      the next nearest ROTATES to the helper's man.
                      Goes UNDER screens. Gives up threes.
      2 switch:       on a screen, the two defenders swap assignments.
- Mirroring: a defender guarding a man copies his velocity (offset pursuit),
  so he moves WITH him instead of lagging and overshooting. Speed changes
  (slowing down, stopping) are read every tick; direction changes (cuts) wait
  for his next decision. Stops are easy to see; cuts are what beat you. Off the ball he
  keeps a cushion that grows while his man is sprinting.
- Defenders steer around their own teammates (they don't screen each other).
- Closeouts: as soon as a pass is in the air, the receiver's defender heads
  for him to contest (still subject to his reaction pause).
- Every decision goes through each defender's reaction pause (physics.py):
  defenders only re-read the court every 0.3 s.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from state import (HOOP, GameState, Held, Pass, PlayerState, Team, ball_position, distance_to_hoop, guarded_man,
                   has_beaten, vlen)

SCHEME_NAMES = ["tight man", "sagging man", "switch everything", "hybrid"]
N_TRAINING_SCHEMES = 3      # the defense picks among the first 3; "hybrid" is only for robustness tests (step 6)


@dataclass
class Scheme:
    on_ball_distance: float     # ft off the ball handler, toward the hoop
    cushion: float              # ft off an off-ball man, toward the hoop
    max_sag: float              # 0 = stay on your man, 1 = all the way to the help spot
    helps: bool                 # help and rotate on drives
    screen: str                 # "over", "under", or "switch"


# Tight man's on-ball cushion, calibrated on Day 6 (after the reaction-timer
# fix): with random reaction times, 3.0 ft lets a driver with no moves get
# past a set defender 32% of the time (95% range 28-36%, drills.drive_line,
# 480 drives); target ~35%. Isolation PPP is the held-out check. (Before the
# timer fix, defenders were secretly 0.1 s slower and it took 4.45 ft.)
SCHEMES = [Scheme(3.0, 3.5, 0.0, False, "over"),    # tight man stays home: no sagging
           Scheme(5.0, 4.0, 0.70, True, "under"),
           Scheme(4.0, 3.5, 0.35, False, "switch"),
           # never seen in training (coach step 6): tight man on the ball, sagging man off it.
           # Splits the clues: the cushion says "pressure", the sag says "sagging".
           Scheme(3.0, 4.0, 0.70, True, "over")]
# Mix-and-match defenses for domain randomization (coach step 6): each setting
# drawn on its own, a little wider than the three named defenses span. The
# hybrid (3.0, 4.0, 0.70, helps, over) falls inside: randomization covers it.
RANDOM_ON_BALL = (2.5, 5.5)     # ft
RANDOM_CUSHION = (2.5, 5.0)     # ft
RANDOM_SAG = (0.0, 0.9)
RANDOM_SCREENS = ("over", "under", "switch")
CHASE_CUSHION_PER_FTS = 0.1     # extra cushion per ft/s of the man's speed...
CHASE_CUSHION_MAX = 2.0         # ...up to 2 ft more at a sprint, so a chaser has room to react

HELP_DISTANCE = 10.0        # ft from the rim: a driver this close who beat his man draws help
SCREEN_DISTANCE = 4.0       # ft: an offensive player this close to the on-ball defender is screening him
CLOSEOUT_GAP = 2.5          # ft short of the shooter, on the hoop side
SWITCH_COOLDOWN_TICKS = 15  # 1.5 s between switches


def toward(a: np.ndarray, b: np.ndarray, feet: float) -> np.ndarray:
    d = b - a
    n = vlen(d)
    return a.copy() if n < 1e-9 else a + d / n * min(feet, n)


def man_of(state: GameState, defender: PlayerState) -> PlayerState:
    return state.players[state.defense.assignments[defender.player_id]]


def defender_of(state: GameState, offensive_id: int) -> PlayerState | None:
    """The defender assigned to this offensive player (None if nobody guards him, as in drills)."""
    d = next((d for d, o in state.defense.assignments.items() if o == offensive_id), None)
    return None if d is None else state.players[d]


def active_scheme(state: GameState) -> Scheme:
    """The scheme as THIS possession plays it: the table's values, with any per-possession draws applied."""
    base = SCHEMES[state.defense.scheme_id]
    d = state.defense
    return replace(base,
                   on_ball_distance=base.on_ball_distance if d.on_ball_distance is None else d.on_ball_distance,
                   cushion=base.cushion if d.cushion is None else d.cushion,
                   max_sag=base.max_sag if d.max_sag is None else d.max_sag,
                   helps=base.helps if d.helps is None else d.helps,
                   screen=base.screen if d.screen is None else d.screen)


def ball_you_man(state: GameState, man: PlayerState, scheme: Scheme) -> np.ndarray:
    """
    Off the ball: start from a spot between the man and the hoop, shaded toward
    the ball; then sag toward a help spot in the paint (on the ball's side) in
    proportion to how far the man is from the ball.
    """
    ball = ball_position(state)
    # Stay a cushion off him toward the hoop, more while he's running (so a
    # chaser has room to react).
    chase = min(CHASE_CUSHION_MAX, CHASE_CUSHION_PER_FTS * float(vlen(man.vel)))
    # Shading scales with how far he is from the ball: a man standing next to the
    # ball (a screener) gets almost no shading, so his defender drops BEHIND the
    # screen toward the hoop instead of stepping into his own teammate.
    shade = min(2.0, 0.25 * float(vlen(ball - man.pos)))
    deny = toward(toward(man.pos, ball, shade), HOOP, scheme.cushion + chase)
    help_spot = HOOP + (ball - HOOP) * 0.3
    far = np.clip((vlen(man.pos - ball) - 10.0) / 25.0, 0.0, 1.0)
    return deny + (help_spot - deny) * far * scheme.max_sag


# ---------------------------------------------------------------------------
# Team-level updates (run every tick, before players move)
# ---------------------------------------------------------------------------

def update_help(state: GameState, scheme: Scheme) -> None:
    """
    Sagging man: if the ball handler has beaten his defender (he's closer to the
    rim) and is within HELP_DISTANCE, the nearest other defender helps and the
    next nearest to the helper's man rotates over. Help ends when the drive ends.
    """
    d = state.defense
    if not scheme.helps or not isinstance(state.ball, Held):
        d.helper = d.rotator = None
        return
    h = state.players[state.ball.holder]
    on_ball = defender_of(state, h.player_id)
    if on_ball is None:
        d.helper = d.rotator = None
        return
    beaten = has_beaten(h, on_ball)
    if not (beaten and distance_to_hoop(h.pos) <= HELP_DISTANCE):
        d.helper = d.rotator = None
        return
    if d.helper is None:
        others = [p for p in state.players if p.team is Team.DEFENSE and p is not on_ball]
        helper = min(others, key=lambda p: vlen(p.pos - h.pos))
        helpers_man = man_of(state, helper)
        rest = [p for p in others if p is not helper]
        rotator = min(rest, key=lambda p: vlen(p.pos - helpers_man.pos))
        d.helper, d.rotator = helper.player_id, rotator.player_id
        state.events.append(f"t={state.tick/10:.1f} {helper.player_id} helps on the drive, "
                            f"{rotator.player_id} rotates to {helpers_man.player_id}")


def update_screens(state: GameState, scheme: Scheme) -> None:
    """
    Detect a screen on the ball handler's defender and apply the scheme:
    over / under (a route around the screener), or switch (swap assignments).
    """
    for p in state.players:
        if p.team is Team.DEFENSE:
            p.cut_side = None
    if not isinstance(state.ball, Held):
        return
    h = state.players[state.ball.holder]
    on_ball = defender_of(state, h.player_id)
    if on_ball is None:
        return
    screener = next((o for o in state.players if o.team is Team.OFFENSE and o is not h
                     and vlen(o.pos - on_ball.pos) < SCREEN_DISTANCE), None)
    if screener is None:
        return
    if scheme.screen == "switch":
        if state.tick < state.defense.no_switch_until:
            return
        other = defender_of(state, screener.player_id)
        if other is None:
            return
        state.defense.no_switch_until = state.tick + SWITCH_COOLDOWN_TICKS
        a = state.defense.assignments
        a[on_ball.player_id], a[other.player_id] = screener.player_id, h.player_id
        state.events.append(f"t={state.tick/10:.1f} switch: {on_ball.player_id} takes {screener.player_id}, "
                            f"{other.player_id} takes {h.player_id}")
    else:
        on_ball.cut_side = scheme.screen


def defender_target(state: GameState, p: PlayerState) -> np.ndarray:
    """
    Where this defender goes at his next decision (called through the reaction
    pause). Also sets p.match_vel: guarding a man, he mirrors that man's velocity;
    helping or closing out, he sprints to a spot instead.
    """
    scheme = active_scheme(state)
    d = state.defense
    man = guarded_man(state, p)                                   # a rotator covers the helper's man
    p.match_vel = p.match_dir = None
    if d.helper == p.player_id and isinstance(state.ball, Held):
        driver = state.players[state.ball.holder]
        return toward(driver.pos, HOOP, 3.0)                     # step in front of the driver
    if isinstance(state.ball, Pass) and state.ball.target == man.player_id:
        return toward(man.pos, HOOP, CLOSEOUT_GAP)                # close out on the pass
    p.match_vel = man.vel.copy()                                  # mirror him
    speed = float(vlen(man.vel))
    p.match_dir = man.vel / speed if speed > 0.5 else None        # the direction he's committed to
    if isinstance(state.ball, Held) and state.ball.holder == man.player_id:
        return toward(man.pos, HOOP, scheme.on_ball_distance)     # on the ball
    return ball_you_man(state, man, scheme)


def defense_tick(state: GameState) -> None:
    """Team-level reads every tick: help and screens. Individual targets go through the reaction pause."""
    if state.done:
        return
    scheme = active_scheme(state)
    update_help(state, scheme)
    update_screens(state, scheme)
