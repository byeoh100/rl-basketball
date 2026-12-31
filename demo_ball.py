"""
Day 3 demo: a lead pass to a cutter, through a defender's reach.

- Player 0 has the ball at the top. Player 1 cuts from the left wing toward the basket.
- At t = 0.8 s, player 0 leads a pass, either to player 1 (cutting to the basket)
  or to player 2 (drifting to the corner).
- Whatever happens next follows the rules: a catch, interception, or deflection
  (then a loose-ball chase).

Run:  python demo_ball.py
Runs two versions (a pass to each teammate) with 500 seeds
each, counts outcomes, and saves a GIF of one seed for each.
"""
from collections import Counter

import numpy as np

from ball import throw_pass
from shot import start_shot
from physics import stagger_reactions
from sim import tick
from state import DefenseState, GameState, Held, PlayState, PlayerState, Team, ball_position
from paths import out



def starting_state(seed: int) -> GameState:
    spots = {0: (25, 26), 1: (9, 19), 2: (41, 20),
             3: (25, 22), 4: (12.5, 16.5), 5: (38, 17)}
    players = [PlayerState(i, Team.OFFENSE if i < 3 else Team.DEFENSE,
                           pos=np.array(s, dtype=float), vel=np.zeros(2))
               for i, s in spots.items()]
    state = GameState(players=players, ball=Held(holder=0), play=PlayState(0),
                      defense=DefenseState(0, {3: 0, 4: 1, 5: 2}),
                      rng=np.random.default_rng(seed))
    stagger_reactions(state)
    return state


def offense_script(state: GameState, receiver: int, cut_side: str | None = None) -> None:
    """
    A tiny hand-written play. Real plays come on Day 4.
    receiver=1: player 1 cuts to the basket, through traffic.
    receiver=2: player 2 drifts from the wing to the corner.
    Whoever has the ball at t = 2.0 s shoots.
    """
    t = round(state.tick * 0.1, 1)
    for p in state.players[:3]:
        p.target = p.pos.copy()
    state.players[1].cut_side = cut_side
    if t >= 0.3:
        state.players[1].target = np.array([21.0, 8.0])   # cut to the basket
        state.players[2].target = np.array([46.0, 5.0])   # drift to the corner
    if t == 0.8 and isinstance(state.ball, Held) and state.ball.holder == 0:
        throw_pass(state, receiver=receiver)
    if t >= 2.0 and isinstance(state.ball, Held) and state.shot is None:
        start_shot(state)


def run(seed: int, receiver: int = 1, cut_side: str | None = None):
    state = starting_state(seed)
    frames = []
    while not state.done:                 # the shot clock guarantees this ends
        offense_script(state, receiver, cut_side)
        if state.done:
            break
        tick(state)
        mode = type(state.ball).__name__
        if state.shot is not None:
            mode = f"shooting ({state.shot.release_tick - state.tick} ticks to release)"
        elif state.done and state.result.shot_distance is not None:
            mode = f"{state.result.outcome.value} from {state.result.shot_distance:.1f} ft"
        frames.append((np.array([p.pos for p in state.players]),
                       ball_position(state).copy(), mode))
    return state, frames


def draw_gif(frames, path: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Arc, Circle

    fig, ax = plt.subplots(figsize=(5, 4.9))
    ax.set_xlim(0, 50); ax.set_ylim(0, 47); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=9)
    ax.plot([0, 50, 50, 0, 0], [0, 0, 47, 47, 0], color="0.6", lw=1)
    ax.plot([3, 3], [0, 14.2], color="0.6", lw=1); ax.plot([47, 47], [0, 14.2], color="0.6", lw=1)
    ax.add_patch(Arc((25, 5.25), 47.5, 47.5, theta1=22, theta2=158, color="0.6", lw=1))
    ax.add_patch(Circle((25, 5.25), 0.75, fill=False, color="#D85A30", lw=1.5))
    colors = ["#7F77DD"] * 3 + ["#D85A30"] * 3
    reach = [Circle((0, 0), 3.0, fill=False, ls=":", lw=0.6, color="#D85A30") for _ in range(3)]
    dots = [Circle((0, 0), 1.0, color=c) for c in colors]
    for r in reach + dots:
        ax.add_patch(r)
    labels = [ax.text(0, 0, str(i), ha="center", va="center", color="white", fontsize=7) for i in range(6)]
    ball = Circle((0, 0), 0.6, color="#EF9F27", zorder=5)
    ax.add_patch(ball)
    info = ax.text(1, 45, "", fontsize=8)

    def update(k):
        pos, bpos, mode = frames[k]
        for i, d in enumerate(dots):
            d.center = pos[i]; labels[i].set_position(pos[i])
        for j, r in enumerate(reach):
            r.center = pos[3 + j]
        ball.center = bpos
        info.set_text(f"t = {(k + 1) * 0.1:.1f} s   ball: {mode}")
        return dots + labels + reach + [ball, info]

    FuncAnimation(fig, update, frames=len(frames), interval=100).save(out(path), writer=PillowWriter(fps=10))
    plt.close(fig)


if __name__ == "__main__":
    scenarios = [(2, None, "pass to player 2 drifting to the corner", "media/ball_receiver2.gif"),
                 (1, None, "cutter goes around defender 4 on the far side", "media/ball_cut_outside.gif"),
                 (1, "inside", "cutter goes around defender 4 on the ball side", "media/ball_cut_inside.gif")]
    for receiver, cut_side, name, path in scenarios:
        results = {seed: run(seed, receiver, cut_side) for seed in range(500)}
        counts = Counter(s.result.outcome.value for s, _ in results.values())
        print(f"\n=== {name} (500 seeds) ===")
        for outcome, n in counts.most_common():
            print(f"  {outcome:28s} {n:4d}  ({n / 5:.0f}%)")
        pts = [s.result.points for s, _ in results.values()]
        exp = [s.result.expected_points for s, _ in results.values()]
        print(f"  average points: {np.mean(pts):.3f} sampled, {np.mean(exp):.3f} expected")
        print(f"  spread (std):   {np.std(pts):.3f} sampled, {np.std(exp):.3f} expected")

        seed, (state, frames) = next(iter(results.items()))
        print(f"  seed {seed} play-by-play:")
        for e in state.events:
            print("    ", e)
        draw_gif(frames, path, f"{name} (seed {seed}): {state.result.outcome.value}")
        print(f"  saved {path}")
