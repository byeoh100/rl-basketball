"""
One full simulation tick, in order. Keeping the order in one place matters:
the same steps in a different order give different results.
"""
from ball import ball_tick, meet_the_pass, set_loose_ball_chasers, update_dribble
from moves import clear_drives
from defense import defender_target, defense_tick
from physics import physics_tick
from shot import hold_shooter, shot_tick
from state import GameState


def tick(state: GameState, collisions: bool = True) -> None:
    """
    Before calling: the offense (a play) has set its players' targets and may
    have passed or started a shot.
    1. A shooter in his release stays put (he's committed).
    2. The defense reads the court as a team: help on drives, screens.
    3. A receiver moves to meet a pass in the air; if the ball is loose, the
       nearest player on each team chases it.
    4. Players move (each defender re-reads his own target after his reaction
       pause, using the scheme), and collide.
    5. The ball handler keeps the ball away from his defender (crossover
       reflex). The ball moves and we check catches, interceptions,
       deflections, steals (hand to ball), out of bounds, and the shot clock.
       Anyone who no longer has the ball stops "driving".
    6. If a shot's release time has come, the ball leaves his hands.
    """
    if state.done:
        return
    hold_shooter(state)
    defense_tick(state)
    meet_the_pass(state)
    set_loose_ball_chasers(state)
    physics_tick(state, collisions=collisions, choose_target=defender_target)
    update_dribble(state)
    ball_tick(state)
    clear_drives(state)
    shot_tick(state)
