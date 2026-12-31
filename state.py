"""
The simulation's state: everything needed to pause a possession and resume it
with the exact same outcome.

Design decisions (Day 1):
- Requirement: "Given how the defense is set up, which play should the offense call?"
- One step of the environment = one half-court possession. Only the shot clock matters.
- All players are identical (no height, speed or skill differences), so any
  difference in outcomes comes from the play and the defense, not the roster.
- The offensive play-caller sees player positions, not the defensive scheme's name.

CONCEPT: state vs observation vs action
- State: what changes over time and must be saved (this file).
- Observation: the part of the state an agent can see (built later, from this).
- Action: what an agent can choose (also later).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum

import math

import numpy as np

# ---------------------------------------------------------------------------
# Court geometry, in feet. Real NBA dimensions, so we can compare shot
# distances with real NBA data later (Dec 26).
# Origin (0, 0) is the corner of the baseline. x runs sideline to sideline,
# y runs from the baseline toward half court.
# ---------------------------------------------------------------------------
COURT_WIDTH = 50.0          # sideline to sideline
HALF_COURT_LENGTH = 47.0    # baseline to half court
HOOP = np.array([25.0, 5.25])   # center of the rim
THREE_POINT_RADIUS = 23.75      # arc distance from the hoop
CORNER_THREE_X = 3.0            # corner three line: 3 ft in from each sideline (22 ft from hoop)

TICK_SECONDS = 0.1          # one simulation tick
SHOT_CLOCK_SECONDS = 24.0
PLAYERS_PER_TEAM = 5          # 5-on-5 since Day 4 (was 3)


class Team(Enum):
    OFFENSE = 0
    DEFENSE = 1


@dataclass
class PlayerState:
    """
    What changes about a player from tick to tick.

    Note what is NOT here:
    - "has the ball": that lives in BallState (one source of truth, so two
      players can never both hold the ball because of a bug).
    - What they can see or decide: that's observation and action, not state.
    """
    player_id: int          # 0-2 offense, 3-5 defense
    team: Team
    pos: np.ndarray         # (x, y) in feet
    vel: np.ndarray         # (vx, vy) in feet/second. Without this, we'd know
                            # where a player is but not where they'll be next tick.
    target: np.ndarray | None = None   # the spot they're steering toward
    facing: np.ndarray | None = None   # unit vector: the way his body faces (Day 4)
    # Defenders only (Day 2 decision): ticks left until this defender looks at the
    # court again and picks a new target. This is the "reaction pause" and it's
    # part of the state: a paused sim must remember where each countdown was.
    decision_timer: int = 0
    # Defenders only (Day 3): the tick of their most recent look at the court.
    # A defender can only make a play on a pass after looking at the court
    # at least once since it was thrown (option 2b, reaction time).
    last_decision_tick: int = -1
    # Defenders only (Day 4): the velocity of the man he's guarding, as seen at
    # his last decision. He MIRRORS it ("offset pursuit"): his target moves with
    # it, and he moves with his man instead of only chasing a spot.
    match_vel: np.ndarray | None = None
    match_dir: np.ndarray | None = None   # the DIRECTION his man was going at that decision
    # Hands (Day 5). Offense: which hand the ball is in, and when a crossover
    # (switching hands, 0.3 s) finishes. During a crossover the ball travels
    # across the front of his body.
    ball_hand: str = "right"
    crossover_until: int = -1
    # Driving (Day 6): which side of his defender he's attacking ("left"/"right",
    # as seen facing the rim), and how many counters he's used on this drive.
    # None = not driving. Cleared whenever he doesn't have the ball.
    drive_side: str | None = None
    counters_used: int = 0
    turned_corner: bool = False   # once his hip is past, he goes to the rim (latched: no going back to the line)
    drive_start_tick: int = -1    # when this drive began (for "too long")
    drive_best: float = 1e9       # closest he's gotten to the rim on this drive...
    drive_best_tick: int = -1     # ...and when (for "stalled")
    reset_to: np.ndarray | None = None   # backing out to reset: where to (then he attacks again)
    planted: bool = False         # defender settled on his spot (stands still until it moves away)
    # Offense only (Day 3): which way to go around a defender in the way.
    # "inside" = the side toward the ball, "outside" = away from it,
    # None = whichever side the geometry suggests. Plays will set this (Day 4),
    # so the play-caller can LEARN which side works.
    cut_side: str | None = None


# ---------------------------------------------------------------------------
# The ball. CONCEPT: a tagged union ("make invalid states unrepresentable").
# The ball is exactly ONE of these classes, and each class has only the
# fields that mode needs. A "held ball with a pass target" can't even be
# written, so that bug can't happen.
#
# "Going through the hoop" is NOT a mode: it's an event that happens for one
# instant and ends the possession. Events go in PossessionResult.
# ---------------------------------------------------------------------------

@dataclass
class Held:
    """A player has the ball. Its position is the holder's position."""
    holder: int


@dataclass
class Pass:
    """In the air toward a teammate. Can be intercepted or deflected."""
    passer: int
    target: int
    pos: np.ndarray
    vel: np.ndarray
    thrown_tick: int = 0     # defenders must look at the court on or after this tick to react


@dataclass
class Loose:
    """Nobody has it: after a defender deflects a pass. Slows down as it rolls."""
    pos: np.ndarray
    vel: np.ndarray
    # The defender who tipped it has to react before touching it again
    # (Day 3 decision): {player_id: first tick they're allowed to touch it}.
    blocked_until: dict[int, int] = field(default_factory=dict)


# There is no Shot mode in v1: a shot ends the possession the moment it's
# released (Day 3: no rebounds), so the ball is never "in flight as a shot."
Ball = Held | Pass | Loose


@dataclass
class PlayState:
    """
    Where the offense is in its plan. Without this, you couldn't pause
    a play halfway through and resume it.
    """
    play_id: int            # which play was called
    phase: int = 0          # which step of the play we're in
    phase_time: float = 0.0 # seconds spent in the current phase
    # Who plays which part in this play, e.g. {"handler": 0, "screener": 1}.
    # Decided when the play starts; it's state because a paused play must
    # remember it.
    roles: dict[str, int] = field(default_factory=dict)
    broke_down: bool = False   # the play timed out and fell back to isolation
    # Spots a play fixes once and then sticks to, e.g. where the screen is set.
    spots: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class DefenseState:
    """
    The defense's plan. The offensive play-caller never sees scheme_id
    directly: it has to recognize the scheme from where defenders stand.
    """
    scheme_id: int
    assignments: dict[int, int]   # defender id -> offensive player they guard (switches change it)
    # This possession's own scheme settings (coach env, Dec 27): drawn around
    # the scheme's values so schemes overlap at the edges. Stored HERE, not in
    # the global SCHEMES table, so the state still fully describes the
    # possession (pause/resume and replays stay exact). None = the scheme's value.
    on_ball_distance: float | None = None
    cushion: float | None = None          # off-ball cushion
    max_sag: float | None = None
    helps: bool | None = None             # mix-and-match defenses (coach step 6): None = the scheme's value
    screen: str | None = None
    # Help defense (Day 4): who left his man to stop a drive, and who rotated
    # over to cover the helper's man. Part of the state: a paused possession
    # must remember who is helping.
    helper: int | None = None
    rotator: int | None = None
    # After a switch, no new switch until this tick: otherwise the two
    # defenders would swap back and forth every tick while the screener
    # is still standing there (the same idea as contact hysteresis).
    no_switch_until: int = -1


class Outcome(Enum):
    """Every way a possession can end (Day 3 transition table)."""
    SHOT_MADE = "shot made"
    SHOT_MISSED = "shot missed"              # a miss ends the possession (no rebounds in v1)
    STEAL = "steal"                          # defender took it from the ball handler on contact
    INTERCEPTION = "interception"            # defender caught a pass
    RECOVERY = "loose ball recovered"        # defender got to a deflected ball first
    PASS_OUT_OF_BOUNDS = "pass out of bounds"
    DEAD_BALL = "deflected out of bounds"    # real rule: offense keeps it; v1: possession ends, 0 points
    SHOT_CLOCK = "shot clock violation"


@dataclass
class PossessionResult:
    """
    How a possession ended. Two kinds of points (Day 3 decision):
    - points: what actually happened (a random draw: 0, 2 or 3). Used to report results.
    - expected_points: make probability x shot value. Used to train, because it
      judges the decision, not the dice ("a good shot is good even if it misses").
    """
    outcome: Outcome
    points: int = 0
    expected_points: float = 0.0
    shot_distance: float | None = None   # for comparing with NBA data later
    ticks: int = 0
    # Day 4: why the shot was taken. "designed" = the play's intended shot,
    # "improvised" = taken early because the shooter was completely open,
    # "forced" = the shot clock was about to run out. For credit assignment:
    # did the play work, or did an open shot rescue it?
    shot_tag: str | None = None
    # Step 3 (surrogate): what kind of shot it was (2 or 3; 0 = no shot) and its
    # make chance at the release. Recorded directly so nothing has to be guessed
    # from the distance (a 22-ft shot is a three only in the corners).
    shot_value: int = 0
    make_chance: float = 0.0


@dataclass
class ShotWindup:
    """
    A shot in progress (Day 4): the shooter has started his release and is
    committed. He can't pass or cancel, but he can still be stripped. The shot
    is decided when the release ends, so a defender who closes out during the
    release contests it.
    """
    shooter: int
    release_tick: int          # the tick the ball leaves his hands
    speed_at_start: float      # ft/s when he started the shot (the "set your feet" penalty)
    tag: str = "designed"      # designed / improvised / forced (see PossessionResult)


@dataclass
class GameState:
    """
    Everything about one possession at one instant.

    The pause/resume test: if you saved this object and loaded it later,
    would the rest of the possession play out exactly the same? Only if
    the random number generator is saved too, which is why it's here.
    """
    players: list[PlayerState]
    ball: Ball
    play: PlayState
    defense: DefenseState
    shot_clock: float = SHOT_CLOCK_SECONDS
    tick: int = 0
    # CONCEPT: the RNG is part of the state. Shots go in "randomly," but the
    # randomness comes from this generator. Same seed + same actions = same
    # result, which is what makes experiments reproducible.
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    result: PossessionResult | None = None
    shot: ShotWindup | None = None     # set while a shot is being released
    # A human-readable log of what happened, for debugging and demos.
    events: list[str] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.result is not None

    def snapshot(self) -> GameState:
        """A full copy, RNG included. Used to test pause/resume."""
        return copy.deepcopy(self)


def vlen(v) -> float:
    """
    Length of a 2-D vector (step 2, Dec 29). The same number as np.linalg.norm,
    computed with plain arithmetic: np.linalg.norm spends most of its time on
    per-call setup (type checks, dispatch), and the sim calls it ~8,000 times per
    possession; profiling showed it was 41% of the runtime.
    """
    return math.hypot(v[0], v[1])


# ---------------------------------------------------------------------------
# Hands (Day 5). A hand is a point: it rests at a shoulder and can reach out
# about 2.5 ft. Shoulders sit either side of the body, relative to facing.
# ---------------------------------------------------------------------------
SHOULDER_OFFSET = 0.9      # ft from the body's center to each shoulder
ARM_REACH = 2.5            # ft a hand can reach from its shoulder
BALL_SIDE = 1.2            # dribble: ball this far to the side of the body...
BALL_FORWARD = 0.4         # ...and a little in front (by the hip, not out toward the defender)
GATHER_FORWARD = 1.0       # shooting gather: ball centered, both hands on it


def side_vector(p: PlayerState) -> np.ndarray:
    """Unit vector pointing to the player's RIGHT, given the way he faces."""
    f = p.facing if p.facing is not None else np.array([0.0, -1.0])
    return np.array([f[1], -f[0]])


def shoulders(p: PlayerState) -> tuple[np.ndarray, np.ndarray]:
    """(left shoulder, right shoulder)."""
    r = side_vector(p)
    return p.pos - r * SHOULDER_OFFSET, p.pos + r * SHOULDER_OFFSET


def held_ball_position(state: GameState, p: PlayerState) -> np.ndarray:
    """
    Where a held ball is: in the dribble hand, out to the side and a bit in front;
    crossing the front of the body during a crossover; centered in front during
    a shot gather (both hands on it).
    """
    f = p.facing if p.facing is not None else np.array([0.0, -1.0])
    r = side_vector(p)
    if state.shot is not None and state.shot.shooter == p.player_id:
        return p.pos + f * GATHER_FORWARD
    side = 1.0 if p.ball_hand == "right" else -1.0     # ball_hand is already the NEW hand during a crossover
    if state.tick < p.crossover_until:
        # Halfway through the 0.3 s crossover the ball is right in front of him.
        left = (p.crossover_until - state.tick) / CROSSOVER_TICKS   # 1 at the start -> 0 at the end
        side = side * (1 - 2 * left)           # starts on the old side (-side), ends on the new one
    return p.pos + f * BALL_FORWARD + r * side * BALL_SIDE


CROSSOVER_TICKS = 3        # 0.3 s


def ball_position(state: GameState) -> np.ndarray:
    """
    Where the ball is. A held ball has no position of its own: it's in the
    holder's hand (one source of truth: the holder plus which hand).
    `match` picks the branch based on which of the classes the ball is.
    """
    match state.ball:
        case Held(holder=h):
            return held_ball_position(state, state.players[h])
        case Pass(pos=p) | Loose(pos=p):
            return p


# Backboard (Day 6). NBA: the board's face is 4 ft in from the baseline and 6 ft
# wide; the rim's center is 5.25 ft from the baseline. Shots from BEHIND the
# board (behind its plane, within its width plus a 1 ft margin) have to go
# over/around it and are heavily penalized in the shot model.
BACKBOARD_Y = 4.0
BACKBOARD_HALF_WIDTH = 3.0
BEHIND_BOARD_MARGIN = 1.0


def behind_backboard(pos: np.ndarray) -> bool:
    """Behind the board's plane and within its width (+ margin): the board is in the way."""
    return pos[1] < BACKBOARD_Y and abs(pos[0] - HOOP[0]) <= BACKBOARD_HALF_WIDTH + BEHIND_BOARD_MARGIN


BEATEN_MARGIN = 2.0   # ft: a driver has BEATEN his defender once he's this much closer to the rim
                      # (the defender is trailing). Side by side, hip to hip, is not beaten. (Day 6)


def guarded_man(state: "GameState", defender: PlayerState) -> PlayerState | None:
    """
    Who this defender is guarding RIGHT NOW: normally his assigned man, but a
    rotator covers the helper's man. One definition shared by defense.py and
    physics.py (they used to disagree: the rotator's target followed the
    helper's man while his facing, tracking and planting followed his own).
    """
    d = state.defense
    if d.rotator == defender.player_id and d.helper is not None:
        man_id = d.assignments.get(d.helper)
    else:
        man_id = d.assignments.get(defender.player_id)
    return None if man_id is None else state.players[man_id]


def has_beaten(driver: PlayerState, defender: PlayerState | None) -> bool:
    """The driver is past his defender: at least BEATEN_MARGIN ft closer to the rim."""
    return defender is None or distance_to_hoop(defender.pos) - distance_to_hoop(driver.pos) >= BEATEN_MARGIN


def distance_to_hoop(pos: np.ndarray) -> float:
    return float(vlen(pos - HOOP))


def is_three_pointer(pos: np.ndarray) -> bool:
    """Corners use the straight 22 ft line; everywhere else uses the 23.75 ft arc."""
    x, y = pos
    in_corner = y <= 14.0  # the straight part of the line runs 14 ft up from the baseline
    if in_corner:
        return x <= CORNER_THREE_X or x >= COURT_WIDTH - CORNER_THREE_X
    return distance_to_hoop(pos) >= THREE_POINT_RADIUS
