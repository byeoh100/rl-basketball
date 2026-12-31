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
    """frames: render.Pose list from play_possession(record=True)."""
    from render import animate
    from state import PLAYERS_PER_TEAM, Team
    animate(frames, [Team.OFFENSE] * PLAYERS_PER_TEAM + [Team.DEFENSE] * PLAYERS_PER_TEAM, path, title)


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
    draw_gif(frames, "media/play_pnr_vs_tight.gif", f"pick and roll left vs tight man: {state.result.outcome.value}")
    print("Saved media/play_pnr_vs_tight.gif")
