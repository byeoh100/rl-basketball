"""
GIFs of the movement drills, to check them by eye next to the numbers.
Run:  python drill_gifs.py   (writes drill_*.gif)
"""
import numpy as np

import drills
from ball import throw_pass
from physics import integrate
from sim import tick
from state import HOOP, Team, ball_position


def draw(frames, teams, path, title, lane_drill=False, trails=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Arc, Circle, Rectangle

    fig, ax = plt.subplots(figsize=(5.0, 4.8))
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=9)
    if lane_drill:
        ax.set_xlim(-6, 22); ax.set_ylim(-23, 4)
        ax.add_patch(Rectangle((0, -19), 16, 19, fill=False, color="0.6", lw=1))
        for c in [(0, -19), (16, -19), (16, 0), (0, 0)]:
            ax.plot(*c, marker="^", color="#BA7517", ms=7)
    else:
        ax.set_xlim(0, 50); ax.set_ylim(0, 47)
        ax.plot([0, 50, 50, 0, 0], [0, 0, 47, 47, 0], color="0.6", lw=1)
        ax.plot([3, 3], [0, 14.2], color="0.6", lw=1); ax.plot([47, 47], [0, 14.2], color="0.6", lw=1)
        ax.add_patch(Arc((25, 5.25), 47.5, 47.5, theta1=22, theta2=158, color="0.6", lw=1))
        ax.add_patch(Circle((25, 5.25), 0.75, fill=False, color="#D85A30", lw=1.5))
    colors = ["#7F77DD" if t is Team.OFFENSE else "#D85A30" for t in teams]
    dots = [Circle((0, 0), 1.0, color=c, zorder=3) for c in colors]
    for d in dots:
        ax.add_patch(d)
    labels = [ax.text(0, 0, str(i), ha="center", va="center", color="white", fontsize=6, zorder=4)
              for i in range(len(teams))]
    trail_lines = {i: ax.plot([], [], color=colors[i], lw=1, alpha=0.5)[0] for i in trails}
    ball = Circle((0, 0), 0.6, color="#EF9F27", zorder=5, visible=False)
    ax.add_patch(ball)
    info = ax.text(0.02, 0.97, "", fontsize=8, transform=ax.transAxes, va="top")

    def update(k):
        pos, bpos, text = frames[k]
        for i, d in enumerate(dots):
            d.center = pos[i]; labels[i].set_position(pos[i])
        for i, line in trail_lines.items():
            line.set_data([f[0][i][0] for f in frames[:k + 1]], [f[0][i][1] for f in frames[:k + 1]])
        if bpos is not None:
            ball.set_visible(True); ball.center = bpos
        info.set_text(f"t = {(k + 1) * 0.1:.1f} s   {text}")
        return dots + labels + list(trail_lines.values()) + [ball, info]

    FuncAnimation(fig, update, frames=len(frames), interval=100).save(path, writer=PillowWriter(fps=10))
    plt.close(fig)


def record(s, steps, before_tick=None):
    frames = []
    for k in range(steps):
        if before_tick:
            before_tick(s, k)
        if s.done:
            break
        tick(s)
        frames.append((np.array([p.pos for p in s.players]), ball_position(s).copy(),
                       f"speed of 1: {np.linalg.norm(s.players[1].vel):.1f} ft/s" if len(s.players) > 1 else ""))
    return frames


def lane_agility_gif():
    w, h = 16.0, 19.0
    cones = [(0, -h), (w, -h), (w, 0), (0, 0), (w, 0), (w, -h), (0, -h), (0, 0)]
    moves = ["sprint", "slide", "backpedal", "slide", "slide", "sprint", "slide", "backpedal"]
    p, frames, t = drills.solo((0, 0), facing=(0, -1)), [], 0.0
    for cone, move in zip(cones, moves):
        p.target = np.array(cone, float)
        while np.linalg.norm(p.pos - p.target) > 0.5:
            integrate(p); t += 0.1
            frames.append((np.array([p.pos]), None, f"{move}, {np.linalg.norm(p.vel):.1f} ft/s"))
    draw(frames, [Team.OFFENSE], "drill_lane_agility.gif", f"Lane agility: {t:.1f} s (NBA combine: 11.0-11.5 s)",
         lane_drill=True, trails=[0])


def slide_gif():
    s = drills.mini_game({0: (25, 30)}, {5: ((25, 27), 0)}, holder=0, scheme=0)
    def move(s, k):
        s.players[0].target = np.array([15.0 if (k // 15) % 2 == 0 else 35.0, 30.0])
    frames = record(s, 60, move)
    frames = [(f[0], f[1], f"sideways gap {abs(f[0][1][0] - f[0][0][0]):.1f} ft") for f in frames]
    draw(frames, [Team.OFFENSE, Team.DEFENSE], "drill_defensive_slide.gif",
         "Defensive slide: ball handler 0 goes side to side, defender 1 mirrors", trails=[1])


def closeout_gif():
    s = drills.mini_game({0: (25, 31), 1: (7, 22)}, {5: ((19, 12), 1)}, holder=0)
    throw_pass(s, 1)
    frames = []
    for k in range(20):
        tick(s)
        gap = np.linalg.norm(s.players[2].pos - s.players[1].pos)
        frames.append((np.array([p.pos for p in s.players]), ball_position(s).copy(), f"defender gap {gap:.1f} ft"))
    draw(frames, [Team.OFFENSE, Team.OFFENSE, Team.DEFENSE], "drill_closeout.gif",
         "Closeout: defender 2 runs from the paint as the pass goes to 1", trails=[2])


def screen_gif(scheme, name):
    s = drills.mini_game({0: (25, 31), 1: (22.4, 28.0)}, {5: ((25, 28), 0), 6: ((23, 24), 1)}, holder=0, scheme=scheme)
    frames = []
    for k in range(18):
        s.players[0].target = np.array([15.0, 20.0])
        s.players[1].target = s.players[1].pos.copy()
        tick(s)
        gap = np.linalg.norm(s.players[2].pos - s.players[0].pos)
        frames.append((np.array([p.pos for p in s.players]), ball_position(s).copy(), f"defender 2's gap {gap:.1f} ft"))
    draw(frames, [Team.OFFENSE, Team.OFFENSE, Team.DEFENSE, Team.DEFENSE], f"drill_screen_{name}.gif",
         f"Screen, defender 2 goes {name}: handler 0 comes off screener 1", trails=[0, 2])


def drive_gif():
    start = HOOP + 26 * np.array([np.sin(np.radians(-20)), np.cos(np.radians(-20))])
    s = drills.mini_game({0: tuple(start)}, {5: (tuple(start + (HOOP - start) / 26 * 3.5), 0)}, holder=0)
    frames = []
    for k in range(30):
        s.players[0].target = HOOP + np.array([0.0, 1.5])
        tick(s)
        frames.append((np.array([p.pos for p in s.players]), ball_position(s).copy(),
                       f"handler {np.linalg.norm(s.players[0].vel):.1f} ft/s, defender {np.linalg.norm(s.players[1].vel):.1f} ft/s"))
        if np.linalg.norm(s.players[0].pos - HOOP) < 5:
            break
    draw(frames, [Team.OFFENSE, Team.DEFENSE], "drill_drive.gif",
         "Straight-line drive: defender 1 backpedals and stays in front", trails=[0, 1])


if __name__ == "__main__":
    lane_agility_gif(); slide_gif(); closeout_gif(); screen_gif(0, "over"); screen_gif(1, "under"); drive_gif()
    print("saved drill_lane_agility.gif, drill_defensive_slide.gif, drill_closeout.gif, "
          "drill_screen_over.gif, drill_screen_under.gif, drill_drive.gif")
