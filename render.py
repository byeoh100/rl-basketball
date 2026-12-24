"""
Drawing the sim (Day 5): bodies, arms and the ball, shared by every GIF.

Nothing here changes the simulation. The arms are partly real and partly
cosmetic:
  - REAL: where the ball handler's ball is (held_ball_position), which hand
    it's in, the crossover, and how far a defender's shoulders are from the
    ball. Those decide steals.
  - COSMETIC: the running arm swing, defenders' arms out in a stance, a
    defender's hand reaching toward a ball he could get to, and the ball
    growing and shrinking as it's dribbled (bigger = higher, near the hand).
    A dribbled ball is drawn under the bodies. On a crossover it shrinks toward
    the midpoint (the bounce) as it passes under him, drawn just far enough
    forward to peek out the front of his body, then grows into the new hand.
"""
from dataclasses import dataclass

import numpy as np

from physics import PLAYER_RADIUS
from state import (ARM_REACH, CROSSOVER_TICKS, Held, Loose, Pass, Team, held_ball_position,
                   shoulders, side_vector)

SWING = 0.7              # ft the hands swing forward/back when running
STRIDE = 4.5             # ft per full arm-swing cycle
DRIBBLE_PERIOD = 5       # ticks per bounce (0.5 s)
BALL_R = 0.6             # drawn ball radius at hand height (passes, shots)
DRIBBLE_R = 0.48         # a bit smaller while dribbling, so it reads as "low, by the hip"


@dataclass
class Pose:
    """Everything needed to draw one frame."""
    pos: np.ndarray          # (n, 2) body centers
    shoulders: np.ndarray    # (n, 2, 2) left, right
    hands: np.ndarray        # (n, 2, 2) left, right
    ball: np.ndarray | None  # (2,)
    ball_r: float
    label: str
    ball_under: bool = False   # drawn UNDER the bodies (dribbling): his body clips over it


def facing_of(p) -> np.ndarray:
    return p.facing if p.facing is not None else np.array([0.0, -1.0])


class Poser:
    """
    Turns sim state into Poses. It keeps one thing of its own across frames:
    each player's arm-swing phase, which advances with distance run (so the
    arms swing faster when he runs faster). That's drawing-only state, so it
    lives here and not in GameState.
    """

    def __init__(self):
        self.phase: dict[int, float] = {}

    def __call__(self, players, state=None, label: str = "") -> Pose:
        pos = np.array([p.pos for p in players])
        sh = np.array([shoulders(p) for p in players])
        hands = sh.copy()
        ball = None if state is None else self.ball_pos(state)

        for i, p in enumerate(players):
            f, r = facing_of(p), side_vector(p)
            speed = float(np.linalg.norm(p.vel))
            self.phase[p.player_id] = self.phase.get(p.player_id, 0.0) + speed * 0.1 / STRIDE * 2 * np.pi
            ph = self.phase[p.player_id]
            left, right = sh[i]

            holder = state is not None and isinstance(state.ball, Held) and state.ball.holder == p.player_id
            if holder:
                shooting = state.shot is not None and state.shot.shooter == p.player_id
                if shooting:                                # gather: both hands on the ball
                    hands[i] = [ball - r * 0.35, ball + r * 0.35]
                else:
                    ball_on_right = (p.ball_hand == "right") != (state.tick < p.crossover_until
                                                                and (p.crossover_until - state.tick) > 1.5)
                    # dribble hand on the ball, the other one out front as an arm bar
                    guard = (left if ball_on_right else right) + f * 0.9
                    hands[i] = [guard, ball] if ball_on_right else [ball, guard]
            elif speed > 8:                                 # running: arms swing opposite each other
                hands[i] = [left + f * SWING * np.sin(ph), right - f * SWING * np.sin(ph)]
            elif p.team is Team.DEFENSE:                   # stance: arms out wide and forward
                hands[i] = [left - r * 0.9 + f * 0.6, right + r * 0.9 + f * 0.6]
            else:                                           # standing: hands relaxed in front
                hands[i] = [left + f * 0.4, right + f * 0.4]

            # A defender whose hand can get to the ball reaches for it.
            if p.team is Team.DEFENSE and ball is not None and state is not None and not holder:
                for k, s in enumerate(sh[i]):
                    to_ball = ball - s
                    d = float(np.linalg.norm(to_ball))
                    if d < ARM_REACH * 1.3:
                        hands[i][k] = s + to_ball / max(d, 1e-9) * min(d, ARM_REACH)
                        break

        under = state is not None and isinstance(state.ball, Held) and state.shot is None
        radius = self.ball_radius(state)
        if under and state.tick < state.players[state.ball.holder].crossover_until:
            ball = self.peek_out_front(state.players[state.ball.holder], ball, radius)
            h = state.ball.holder
            hands[h] = [ball if np.allclose(hd, self.ball_pos(state)) else hd for hd in hands[h]]
        return Pose(pos, sh, hands, ball, radius, label, under)

    @staticmethod
    def peek_out_front(p, ball, radius, peek=0.3):
        """
        DRAWING ONLY. Mid-crossover the sim's ball is inside his body outline,
        so it would vanish under him. Push the drawn ball forward just enough
        that its front edge peeks `peek` ft past his body. (Steals still use
        the sim's position, which this does not change.)
        """
        f = facing_of(p)
        rel = ball - p.pos
        lateral = rel - f * float(np.dot(rel, f))
        need = (PLAYER_RADIUS + peek - radius) ** 2 - float(np.dot(lateral, lateral))
        forward = max(float(np.dot(rel, f)), np.sqrt(max(need, 0.0)))
        return p.pos + lateral + f * forward

    @staticmethod
    def ball_pos(state):
        if isinstance(state.ball, Held):
            return held_ball_position(state, state.players[state.ball.holder]).copy()
        return state.ball.pos.copy()

    @staticmethod
    def ball_radius(state) -> float:
        if state is None:
            return BALL_R
        if isinstance(state.ball, Held):
            if state.shot is not None:
                return BALL_R * 1.1                         # held up in the gather
            h = state.players[state.ball.holder]
            if state.tick < h.crossover_until:
                # Crossover: one hard bounce in the middle. The ball shrinks to the
                # floor at the midpoint (under his body) and grows into the new hand.
                progress = 1 - (h.crossover_until - state.tick) / CROSSOVER_TICKS   # 0 -> 1
                return DRIBBLE_R * (0.6 + 0.4 * abs(1 - 2 * progress))
            k = (state.tick % DRIBBLE_PERIOD) / DRIBBLE_PERIOD
            return DRIBBLE_R * (0.7 + 0.3 * abs(np.cos(np.pi * k)))   # floor -> hand -> floor
        if isinstance(state.ball, Pass):
            return BALL_R
        if isinstance(state.ball, Loose):
            return BALL_R * 0.8
        return BALL_R


def draw_court(ax):
    from matplotlib.patches import Arc, Circle
    ax.set_xlim(0, 50); ax.set_ylim(0, 47)
    ax.plot([0, 50, 50, 0, 0], [0, 0, 47, 47, 0], color="0.6", lw=1)
    ax.plot([3, 3], [0, 14.2], color="0.6", lw=1); ax.plot([47, 47], [0, 14.2], color="0.6", lw=1)
    ax.add_patch(Arc((25, 5.25), 47.5, 47.5, theta1=22, theta2=158, color="0.6", lw=1))
    ax.add_patch(Circle((25, 5.25), 0.75, fill=False, color="#D85A30", lw=1.5))


def animate(poses: list[Pose], teams, path: str, title: str, court=draw_court, trails=(), figsize=(5.2, 5.0),
            fps: int = 10, zoom=None):
    """Save a GIF: bodies (numbered), arms, the ball, and optional trails."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=9)
    court(ax)
    if zoom is not None:                      # (x0, x1, y0, y1): close-up for hand-level detail
        ax.set_xlim(*zoom[:2]); ax.set_ylim(*zoom[2:])
    colors = ["#7F77DD" if t is Team.OFFENSE else "#D85A30" for t in teams]
    n = len(teams)
    arms = [[ax.plot([], [], color=colors[i], lw=1.6, solid_capstyle="round", zorder=2)[0] for _ in range(2)]
            for i in range(n)]
    hand_dots = [[Circle((0, 0), 0.28, color=colors[i], zorder=2.4) for _ in range(2)] for i in range(n)]  # under the ball
    for pair in hand_dots:
        for h in pair:
            ax.add_patch(h)
    bodies = [Circle((0, 0), 1.0, color=c, zorder=3) for c in colors]
    for b in bodies:
        ax.add_patch(b)
    labels = [ax.text(0, 0, str(i), ha="center", va="center", color="white", fontsize=6, zorder=4) for i in range(n)]
    trail_lines = {i: ax.plot([], [], color=colors[i], lw=1, alpha=0.4, zorder=1)[0] for i in trails}
    ball = Circle((0, 0), BALL_R, color="#EF9F27", ec="#8a5a12", lw=0.6, zorder=6, visible=False)
    ax.add_patch(ball)
    info = ax.text(0.02, 0.98, "", fontsize=8, transform=ax.transAxes, va="top")

    def update(k):
        pz = poses[k]
        for i in range(n):
            bodies[i].center = pz.pos[i]; labels[i].set_position(pz.pos[i])
            for s in range(2):
                arms[i][s].set_data([pz.shoulders[i][s][0], pz.hands[i][s][0]],
                                    [pz.shoulders[i][s][1], pz.hands[i][s][1]])
                hand_dots[i][s].center = pz.hands[i][s]
        for i, line in trail_lines.items():
            line.set_data([q.pos[i][0] for q in poses[:k + 1]], [q.pos[i][1] for q in poses[:k + 1]])
        if pz.ball is not None:
            ball.set_visible(True); ball.center = pz.ball; ball.set_radius(pz.ball_r)
            ball.set_zorder(2.5 if pz.ball_under else 6)   # dribbled ball goes under the body
        info.set_text(f"t = {(k + 1) * 0.1:.1f} s   {pz.label}")
        return []

    FuncAnimation(fig, update, frames=len(poses), interval=1000 // fps).save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
