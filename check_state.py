"""
Day 1 check: build a possession's starting state and test the ideas we designed.
Run from the project folder:  python check_state.py
"""
import numpy as np

from state import (
    DefenseState, GameState, Held, Pass, PlayState, PlayerState, Team,
    ball_position, is_three_pointer,
)

# Three offensive players (ids 0-2) and three defenders (ids 3-5).
spots = [(25, 30), (8, 20), (42, 20), (25, 27), (10, 18), (40, 18)]
players = [
    PlayerState(i, Team.OFFENSE if i < 3 else Team.DEFENSE,
                pos=np.array(s, dtype=float), vel=np.zeros(2))
    for i, s in enumerate(spots)
]

state = GameState(
    players=players,
    ball=Held(holder=0),
    play=PlayState(play_id=0),
    defense=DefenseState(scheme_id=0, assignments={3: 0, 4: 1, 5: 2}),
    rng=np.random.default_rng(seed=42),
)

# 1. One source of truth: the ball's position comes from its holder.
print("Ball is at", ball_position(state), "(same as player 0:", players[0].pos, ")")

# 2. Pause/resume: a snapshot includes the RNG, so both draw the same "random" number.
saved = state.snapshot()
print("Original draws:", state.rng.random())
print("Snapshot draws:", saved.rng.random(), " <- identical, so the possession is reproducible")

# 3. Tagged union: a pass has a target; a held ball has no field for one.
state.ball = Pass(passer=0, target=1, pos=players[0].pos.copy(), vel=np.array([-30.0, -18.0]))
print("Ball is now:", type(state.ball).__name__, "toward player", state.ball.target)

# 4. Court geometry.
print("Corner shot (1, 5) is a three?", is_three_pointer(np.array([1.0, 5.0])))
print("Top of the key (25, 20) is a three?", is_three_pointer(np.array([25.0, 20.0])))
