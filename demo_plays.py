"""
Day 4 demo: every play against every defensive scheme, 5-on-5.

Run:  python demo_plays.py [possessions_per_cell]
Prints a table of expected points (play x scheme), how each play's shots were
taken (designed / improvised / forced), and saves a GIF of one possession.
"""
import sys
from collections import Counter

import numpy as np

from defense import SCHEME_NAMES
from plays import PLAY_NAMES, play_possession


def draw_gif(frames, path: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Arc, Circle

    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.set_xlim(0, 50); ax.set_ylim(0, 47); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=9)
    ax.plot([0, 50, 50, 0, 0], [0, 0, 47, 47, 0], color="0.6", lw=1)
    ax.plot([3, 3], [0, 14.2], color="0.6", lw=1); ax.plot([47, 47], [0, 14.2], color="0.6", lw=1)
    ax.add_patch(Arc((25, 5.25), 47.5, 47.5, theta1=22, theta2=158, color="0.6", lw=1))
    ax.add_patch(Circle((25, 5.25), 0.75, fill=False, color="#D85A30", lw=1.5))
    n = len(frames[0][0])
    colors = ["#7F77DD"] * (n // 2) + ["#D85A30"] * (n // 2)
    dots = [Circle((0, 0), 1.0, color=c) for c in colors]
    for d in dots:
        ax.add_patch(d)
    labels = [ax.text(0, 0, str(i), ha="center", va="center", color="white", fontsize=6) for i in range(n)]
    ball = Circle((0, 0), 0.6, color="#EF9F27", zorder=5)
    ax.add_patch(ball)
    info = ax.text(1, 45, "", fontsize=8)

    def update(k):
        pos, bpos, mode = frames[k]
        for i, d in enumerate(dots):
            d.center = pos[i]; labels[i].set_position(pos[i])
        ball.center = bpos
        info.set_text(f"t = {(k + 1) * 0.1:.1f} s   ball: {mode}")
        return dots + labels + [ball, info]

    FuncAnimation(fig, update, frames=len(frames), interval=100).save(path, writer=PillowWriter(fps=10))
    plt.close(fig)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    print(f"Expected points per possession ({n} possessions per cell)\n")
    print(f"{'':22s}" + "".join(f"{s:>19s}" for s in SCHEME_NAMES))
    results = {}
    for pid, name in enumerate(PLAY_NAMES):
        cells = []
        for sid in range(len(SCHEME_NAMES)):
            results[pid, sid] = [play_possession(pid, seed, sid) for seed in range(n)]
            cells.append(np.mean([r.result.expected_points for r in results[pid, sid]]))
        print(f"{name:22s}" + "".join(f"{c:19.2f}" for c in cells))

    print("\nHow each play's shots were taken (all schemes):")
    for pid, name in enumerate(PLAY_NAMES):
        rs = [r for sid in range(len(SCHEME_NAMES)) for r in results[pid, sid]]
        tags = Counter(r.result.shot_tag for r in rs if r.result.shot_tag)
        shots = sum(tags.values()) or 1
        turnovers = sum(r.result.points == 0 and r.result.shot_tag is None for r in rs)
        print(f"  {name:22s} designed {tags['designed'] / shots:4.0%}  improvised {tags['improvised'] / shots:4.0%}"
              f"  forced {tags['forced'] / shots:4.0%}  | turnovers {turnovers / len(rs):4.0%}")

    state, frames = play_possession(0, seed=1, scheme_id=0, record=True)
    print("\nPick and roll left vs tight man (seed 1):")
    for e in state.events:
        print("  ", e)
    draw_gif(frames, "play_pnr_vs_tight.gif", f"pick and roll left vs tight man: {state.result.outcome.value}")
    print("Saved play_pnr_vs_tight.gif")
