"""
One full simulation tick, in order. Keeping the order in one place matters:
the same steps in a different order give different results.
"""
from ball import ball_tick, set_loose_ball_chasers
from physics import physics_tick
from shot import hold_shooter, shot_tick
from state import GameState


def tick(state: GameState, collisions: bool = True) -> None:
    """
    Before calling: the offense (a play) has set its players' targets and may
    have passed or started a shot.
    1. A shooter in his release stays put (he's committed).
    2. If the ball is loose, the nearest player on each team chases it.
    3. Players move (defenders react after their pause), and collide.
    4. The ball moves and we check catches, interceptions, deflections,
       steals, out of bounds, and the shot clock.
    5. If a shot's release time has come, the ball leaves his hands.
    """
    if state.done:
        return
    hold_shooter(state)
    set_loose_ball_chasers(state)
    physics_tick(state, collisions=collisions)
    ball_tick(state)
    shot_tick(state)
