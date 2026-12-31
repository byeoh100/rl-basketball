"""
The play-calling coach's environment (step 1 of the coach project, Dec 27).

One episode = one possession:
    obs, info = env.reset(seed=...)     the defense sets up; the coach sees 4 clues about it
    obs, reward, terminated, truncated, info = env.step(play_id)
                                        the play runs to the end of the possession

Design decisions (made together):
  - OBSERVATION = 4 measured clues about the defense, never the scheme's name
    (the name is privileged: the sim knows it, a real coach doesn't):
        0 on_ball_cushion  ft between the ball handler and his defender
        1 off_ball_gap     average ft between each off-ball defender and his man
        2 off_ball_sag     average ft each off-ball defender sits off the line from
                           his man to the rim (sagging toward the ball/paint)
        3 help_depth       ft from the rim to the help-side defender (the off-ball
                           defender farthest from the ball)
    Measured once the defense has set up, before any play is called. Raw feet:
    scaling them is the policy's job.
  - VARIATION (so the coach can't memorize 3 setups): offensive players start up
    to 1.5 ft from their spots; each possession draws its own on-ball cushion
    (scheme +/- 0.75 ft) and off-ball sag (scheme +/- 0.15). Schemes overlap at
    the edges, so the coach sometimes has to make a real judgment call.
  - ACTION = which of the 7 plays to call (Discrete(7)).
  - REWARD = the possession's expected points (make chance at release x shot
    value; 0 for a turnover). Same average as points scored, about 1/4 of the
    noise (std 0.30 vs 1.22): about 17x fewer possessions to learn the same thing.
    No shaping.
  - TERMINATION: every possession ends inside the one step (shot, turnover, or
    shot-clock violation, all real endings of the task) -> terminated=True.
    truncated is always False: nothing cuts a possession short.
  - info carries the scheme and the drawn settings for EVALUATION AND LOGGING
    ONLY. A learner must never read them.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from defense import SCHEME_NAMES
from plays import PLAY_NAMES, PLAYS, call_play, set_up_possession
from sim import tick
from plays import run_play
from state import HOOP, GameState, Held, Team, ball_position, distance_to_hoop, guarded_man, vlen

CLUE_NAMES = ("on_ball_cushion", "off_ball_gap", "off_ball_sag", "help_depth")
POSITION_JITTER = 1.5   # ft
CUSHION_SPREAD = 0.75   # ft
SAG_SPREAD = 0.30       # widened from 0.15 (no overlap) after measuring: neighbouring schemes are 0.35 apart
OFF_BALL_SPREAD = 1.0   # ft; the off-ball cushion also differs by scheme, so it's randomized too


def distance_off_line(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Perpendicular distance from point p to the infinite line through a and b."""
    ab = b - a
    n = float(vlen(ab))
    if n < 1e-9:
        return float(vlen(p - a))
    return abs(float(ab[0] * (p - a)[1] - ab[1] * (p - a)[0])) / n


def clues(state: GameState) -> np.ndarray:
    """The 4 clues a coach can read off the floor (see module docstring)."""
    handler = state.players[state.ball.holder] if isinstance(state.ball, Held) else None
    defenders = [p for p in state.players if p.team is Team.DEFENSE]
    on_ball = next(d for d in defenders if guarded_man(state, d) is handler)
    off_ball = [d for d in defenders if d is not on_ball]
    cushion = float(vlen(on_ball.pos - handler.pos))
    gaps, sags = [], []
    for d in off_ball:
        man = guarded_man(state, d)
        gaps.append(float(vlen(d.pos - man.pos)))
        sags.append(distance_off_line(d.pos, man.pos, HOOP))
    ball = ball_position(state)
    help_side = max(off_ball, key=lambda d: float(vlen(d.pos - ball)))
    return np.array([cushion, np.mean(gaps), np.mean(sags), distance_to_hoop(help_side.pos)], dtype=np.float32)


class CoachEnv(gym.Env):
    """One possession per episode: look at the defense, call a play, get its expected points."""

    metadata = {"render_modes": []}

    def __init__(self, position_jitter: float = POSITION_JITTER, cushion_spread: float = CUSHION_SPREAD,
                 sag_spread: float = SAG_SPREAD, off_ball_spread: float = OFF_BALL_SPREAD,
                 scheme_id: int | None = None, randomize_defense: bool = False):
        super().__init__()
        self.position_jitter, self.cushion_spread, self.sag_spread = position_jitter, cushion_spread, sag_spread
        self.off_ball_spread = off_ball_spread
        self.fixed_scheme = scheme_id                  # None = the defense picks at random each possession
        self.randomize_defense = randomize_defense     # mix-and-match defenses (domain randomization, step 6)
        self.action_space = spaces.Discrete(len(PLAYS))
        self.observation_space = spaces.Box(low=0.0, high=60.0, shape=(len(CLUE_NAMES),), dtype=np.float32)
        self.state: GameState | None = None
        self._obs: np.ndarray | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)                       # seeds self.np_random
        sim_seed = int(self.np_random.integers(2**31 - 1))   # one seed -> the whole possession, reproducibly
        self.state = set_up_possession(sim_seed, self.fixed_scheme, self.position_jitter,
                                       self.cushion_spread, self.sag_spread, self.off_ball_spread,
                                       self.randomize_defense)
        self._obs = clues(self.state)
        return self._obs.copy(), self._info()

    def step(self, action):
        assert self.state is not None and not self.state.done, "call reset() before step()"
        play_id = int(action)
        call_play(self.state, play_id)
        while not self.state.done:                     # the shot clock guarantees an end
            run_play(self.state)
            if self.state.done:
                break
            tick(self.state)
        r = self.state.result
        info = self._info() | {"play": PLAY_NAMES[play_id], "outcome": r.outcome.value, "points": r.points}
        return self._obs.copy(), float(r.expected_points), True, False, info

    def _info(self) -> dict:
        d = self.state.defense
        mixed = self.randomize_defense                 # every setting drawn on its own: no named scheme applies
        return {"scheme_id": -1 if mixed else d.scheme_id, "scheme": "mix-and-match" if mixed else SCHEME_NAMES[d.scheme_id],
                "on_ball_distance": d.on_ball_distance, "cushion": d.cushion, "max_sag": d.max_sag,
                "helps": d.helps, "screen": d.screen}
