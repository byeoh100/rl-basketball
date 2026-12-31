"""
Day 2 demo: a screen and a backdoor cut, run twice, with and without collisions.

- Player 0 stands still at the top of the key as a screener.
- Player 2 runs from the right wing to the left wing, right past the screener.
  Defender 5 chases him and should get stuck on player 0 (only if collisions are on).
- Player 1 makes a backdoor cut toward the basket. Defender 4 reacts after a pause.

Run:  python demo_movement.py
Makes media/movement.gif and prints how much space the screen created.
"""
import numpy as np

from physics import physics_tick, stagger_reactions
from state import DefenseState, GameState, Held, PlayState, PlayerState, Team
from paths import out

SECONDS = 4.0


def starting_state() -> GameState:
    spots = {0: (25, 20.4), 1: (8, 20), 2: (40, 24),      # offense
             3: (25, 17.5), 4: (10, 16), 5: (38.5, 20.3)}  # defense
    players = [PlayerState(i, Team.OFFENSE if i < 3 else Team.DEFENSE,
                           pos=np.array(s, dtype=float), vel=np.zeros(2))
               for i, s in spots.items()]
    state = GameState(players=players, ball=Held(holder=0), play=PlayState(0),
                      defense=DefenseState(0, {3: 0, 4: 1, 5: 2}),
                      rng=np.random.default_rng(0))
    stagger_reactions(state)
    return state


def set_offense_targets(state: GameState) -> None:
    """A tiny hand-written 'play'. Real plays come on Day 4."""
    t = state.tick * 0.1
    p0, p1, p2 = state.players[0], state.players[1], state.players[2]
    p0.target = p0.pos.copy() if t > 0 else np.array([25, 20.4])  # screener holds his spot
    p2.target = np.array([12.0, 24.0]) if t >= 0.5 else None        # runs off the screen
    p1.target = np.array([20.0, 7.0]) if t >= 1.0 else None         # backdoor cut


def run(collisions: bool) -> tuple[list[np.ndarray], list[float]]:
    state = starting_state()
    frames, separation = [], []
    for _ in range(int(SECONDS / 0.1)):
        set_offense_targets(state)
        physics_tick(state, collisions=collisions)
        frames.append(np.array([p.pos for p in state.players]))
        separation.append(float(np.linalg.norm(state.players[2].pos - state.players[5].pos)))
    return frames, separation


def draw_gif(frames: list[np.ndarray], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Arc, Circle

    fig, ax = plt.subplots(figsize=(5, 4.7))
    ax.set_xlim(0, 50); ax.set_ylim(0, 47); ax.set_aspect("equal"); ax.axis("off")
    ax.plot([0, 50, 50, 0, 0], [0, 0, 47, 47, 0], color="0.6", lw=1)
    ax.plot([3, 3], [0, 14.2], color="0.6", lw=1); ax.plot([47, 47], [0, 14.2], color="0.6", lw=1)
    ax.add_patch(Arc((25, 5.25), 47.5, 47.5, theta1=22, theta2=158, color="0.6", lw=1))
    ax.add_patch(Circle((25, 5.25), 0.75, fill=False, color="#D85A30", lw=1.5))

    colors = ["#7F77DD"] * 3 + ["#D85A30"] * 3
    dots = [Circle((0, 0), 1.0, color=c) for c in colors]   # drawn at true body size
    for d in dots:
        ax.add_patch(d)
    labels = [ax.text(0, 0, str(i), ha="center", va="center", color="white", fontsize=7) for i in range(6)]
    trail, = ax.plot([], [], color="#D85A30", lw=1, alpha=0.5)
    clock = ax.text(1, 45, "", fontsize=9)

    def update(k):
        for i, d in enumerate(dots):
            d.center = frames[k][i]
            labels[i].set_position(frames[k][i])
        trail.set_data([f[5][0] for f in frames[:k + 1]], [f[5][1] for f in frames[:k + 1]])
        clock.set_text(f"t = {k * 0.1:.1f} s")
        return dots + labels + [trail, clock]

    FuncAnimation(fig, update, frames=len(frames), interval=100).save(out(path), writer=PillowWriter(fps=10))
    plt.close(fig)


if __name__ == "__main__":
    with_c, sep_with = run(collisions=True)
    without_c, sep_without = run(collisions=False)
    print("Distance between player 2 and his defender (5), in feet:")
    print(f"  with collisions:    {sep_with[-1]:.1f} at the end, {max(sep_with):.1f} at most")
    print(f"  without collisions: {sep_without[-1]:.1f} at the end, {max(sep_without):.1f} at most")
    gaps = [np.linalg.norm(f[i] - f[j]) for f in with_c for i in range(6) for j in range(i + 1, 6)]
    print(f"Closest any two players got (collisions on): {min(gaps):.2f} ft (body width is 2.0 ft)")
    draw_gif(with_c, "media/movement.gif")
    print("Saved media/movement.gif")
