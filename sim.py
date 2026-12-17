"""
One full simulation tick, in order. Keeping the order in one place matters:
the same steps in a different order give different results.
"""
from ball import ball_tick, set_loose_ball_chasers
from physics import physics_tick
from state import GameState


def tick(state: GameState, collisions: bool = True) -> None:
    """
    Before calling: the offense (a play, Day 4) has set its players' targets
    and may have passed or shot.
    1. If the ball is loose, the nearest player on each team chases it.
    2. Players move (defenders react after their pause), and collide.
    3. The ball moves and we check catches, interceptions, deflections,
       steals, out of bounds, and the shot clock.
    """
    if state.done:
        return
    set_loose_ball_chasers(state)
    physics_tick(state, collisions=collisions)
    ball_tick(state)
