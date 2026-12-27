"""
GIFs of the movement drills, to check them by eye next to the numbers.
Run:  python drill_gifs.py   (writes drill_*.gif)
"""
import numpy as np

import drills
from ball import check_steals, hand_to_ball, throw_pass, update_dribble
from physics import integrate
from sim import tick
from render import Poser, animate
from state import HOOP, Held, Loose, Team, ball_position, distance_to_hoop


def lane_court(ax):
    from matplotlib.patches import Rectangle
    ax.set_xlim(-6, 22); ax.set_ylim(-23, 4)
    ax.add_patch(Rectangle((0, -19), 16, 19, fill=False, color="0.6", lw=1))
    for c in [(0, -19), (16, -19), (16, 0), (0, 0)]:
        ax.plot(*c, marker="^", color="#BA7517", ms=7)


def record(s, steps, before_tick=None, label=lambda s: ""):
    """Tick the sim and pose every frame (bodies, arms, ball)."""
    poser, frames = Poser(), []
    for k in range(steps):
        if before_tick:
            before_tick(s, k)
        if s.done:
            break
        tick(s)
        frames.append(poser(s.players, s, label(s)))
    if frames:
        frames += poser.shot_flight(s, frames[-1])            # ball flight if it ended in a shot
    return frames


def teams_of(s):
    return [p.team for p in s.players]


def lane_agility_gif():
    w, h = 16.0, 19.0
    cones = [(0, -h), (w, -h), (w, 0), (0, 0), (w, 0), (w, -h), (0, -h), (0, 0)]
    moves = ["sprint", "slide", "backpedal", "slide", "slide", "sprint", "slide", "backpedal"]
    p, frames, t, poser = drills.solo((0, 0), facing=(0, -1)), [], 0.0, Poser()
    for cone, move in zip(cones, moves):
        p.target = np.array(cone, float)
        while np.linalg.norm(p.pos - p.target) > 0.5:
            integrate(p); t += 0.1
            frames.append(poser([p], None, f"{move}, {np.linalg.norm(p.vel):.1f} ft/s"))
    animate(frames, [Team.OFFENSE], "drill_lane_agility.gif", f"Lane agility: {t:.1f} s (NBA combine: 11.0-11.5 s)",
            court=lane_court, trails=[0], figsize=(5.0, 4.8))


def slide_gif():
    s = drills.mini_game({0: (25, 30)}, {5: ((25, 27), 0)}, holder=0, scheme=0)
    def move(s, k):
        s.players[0].target = np.array([15.0 if (k // 15) % 2 == 0 else 35.0, 30.0])
    frames = record(s, 60, move, lambda s: f"sideways gap {abs(s.players[1].pos[0] - s.players[0].pos[0]):.1f} ft")
    animate(frames, teams_of(s), "drill_defensive_slide.gif",
            "Defensive slide: ball handler 0 goes side to side, defender 1 mirrors", trails=[1])


def closeout_gif():
    s = drills.mini_game({0: (25, 31), 1: (7, 22)}, {5: ((19, 12), 1)}, holder=0)
    throw_pass(s, 1)
    frames = record(s, 20, label=lambda s: f"defender gap {np.linalg.norm(s.players[2].pos - s.players[1].pos):.1f} ft")
    animate(frames, teams_of(s), "drill_closeout.gif",
            "Closeout: defender 2 runs from the paint as the pass goes to 1", trails=[2])


def screen_gif(scheme, name):
    s = drills.mini_game({0: (25, 31), 1: (22.4, 28.0)}, {5: ((25, 28), 0), 6: ((23, 24), 1)}, holder=0, scheme=scheme)
    def move(s, k):
        s.players[0].target = np.array([15.0, 20.0])
        s.players[1].target = s.players[1].pos.copy()
    frames = record(s, 18, move, lambda s: f"defender 2's gap {np.linalg.norm(s.players[2].pos - s.players[0].pos):.1f} ft")
    animate(frames, teams_of(s), f"drill_screen_{name}.gif",
            f"Screen, defender 2 goes {name}: handler 0 comes off screener 1", trails=[0, 2])


def drive_gif():
    start = HOOP + 26 * np.array([np.sin(np.radians(-20)), np.cos(np.radians(-20))])
    s = drills.mini_game({0: tuple(start)}, {5: (tuple(start + (HOOP - start) / 26 * 3.5), 0)}, holder=0)
    def move(s, k):
        s.players[0].target = HOOP + np.array([0.0, 1.5])
    poser, frames = Poser(), []
    for k in range(30):
        move(s, k)
        if s.done or np.linalg.norm(s.players[0].pos - HOOP) < 5:
            break
        tick(s)
        frames.append(poser(s.players, s, f"handler {np.linalg.norm(s.players[0].vel):.1f} ft/s, "
                                          f"defender {np.linalg.norm(s.players[1].vel):.1f} ft/s, ball in {s.players[0].ball_hand} hand"))
    end = "stripped by 1" if s.done else "reached the paint"
    animate(frames, teams_of(s), "drill_drive.gif",
            f"Straight-line drive into defender 1 (no dribble moves yet): {end}", trails=[0, 1])


# ---------------------------------------------------------------------------
# Ball handling (Day 5): close-ups at half speed so the hands are visible
# ---------------------------------------------------------------------------

def protection_gif():
    """Handler goes side to side against tight man; the reflex keeps the ball away from the defender."""
    s = drills.mini_game({0: (25, 30)}, {5: ((25, 27), 0)}, holder=0, scheme=0, seed=3)
    def move(s, k):
        s.players[0].target = np.array([15.0 if (k // 15) % 2 == 0 else 35.0, 30.0])
    def label(s):
        h, d = s.players
        x = " CROSSOVER" if s.tick < h.crossover_until else ""
        return f"ball in {h.ball_hand} hand{x}, defender's reach to ball {hand_to_ball(d, ball_position(s)):.1f} ft"
    frames = record(s, 45, move, label)
    animate(frames, teams_of(s), "drill_ball_protection.gif",
            "Ball protection: ball stays in the hand away from defender 1", trails=[0],
            fps=5, zoom=(10, 40, 18, 40))


def crossover_gif(gap, name, seed_wanted_stripped):
    """The reflex crossover, with space vs in the defender's face (nobody moves; only the ball does)."""
    for seed in range(200):
        s = drills.protect_setup((25 - gap * 0.55, 30 - gap * 0.835), "right", seed)
        poser, frames = Poser(), []
        frames.append(poser(s.players, s, "ball in right hand, defender on that side"))
        update_dribble(s)
        for _ in range(5):
            frames.append(poser(s.players, s, f"crossover -> left hand, reach {hand_to_ball(s.players[1], ball_position(s)):.1f} ft"))
            check_steals(s)
            if s.done:
                frames += [poser(s.players, s, "STRIPPED by his hand")] * 3
                break
            s.tick += 1
        if s.done == seed_wanted_stripped:
            break
    frames += [frames[-1]] * 3
    animate(frames, teams_of(s), f"drill_crossover_{name}.gif",
            f"Crossover {name.replace('_', ' ')} ({gap} ft): {'stripped' if s.done else 'safe'}",
            fps=4, zoom=(15, 35, 20, 38))


def pass_by_defender_gif():
    """A pass 1.3 ft from a defender's line: his hand gets a piece of it."""
    from ball import ball_tick
    for seed in range(100):
        s = drills.mini_game({0: (25, 30), 1: (5, 30)}, {5: ((15, 40), 1)}, holder=0, seed=seed)
        s.players[0].facing = np.array([-1.0, 0.0]); s.players[0].ball_hand = "left"
        y = ball_position(s)[1]
        s.players[1].pos[1] = y; s.players[1].facing = np.array([1.0, 0.0])
        d = s.players[2]; d.pos = np.array([15.0, y + 1.3]); d.facing = np.array([0.0, -1.0]); d.last_decision_tick = 0
        poser, frames = Poser(), []
        frames.append(poser(s.players, s, "pass thrown"))
        throw_pass(s, 1)
        for _ in range(8):
            ball_tick(s); s.tick += 1
            frames.append(poser(s.players, s, type(s.ball).__name__ if not s.done else s.result.outcome.value))
            if s.done or isinstance(s.ball, Held):
                break
        if isinstance(s.ball, Loose):
            break
    frames += [frames[-1]] * 4
    animate(frames, teams_of(s), "drill_pass_deflection.gif",
            f"Pass 1.3 ft from defender 2's line: tipped by his hand, {s.result.outcome.value if s.done else 'still loose'}",
            fps=5, zoom=(2, 28, 20, 40))


# ---------------------------------------------------------------------------
# Dribble moves (Day 6)
# ---------------------------------------------------------------------------

def scripted_drive_gif(path, title, side, counter_at=None, seed=6):
    """Same setup as drills.drive_line / counter_timing, recorded."""
    from moves import counter, drive_target, is_beaten, start_drive
    s, h, d = drills.drive_setup(seed, 12)
    start_drive(s, h, side)
    poser, frames, beat = Poser(), [], None
    for k in range(40):
        t = k * 0.1
        if counter_at is not None and abs(t - counter_at) < 0.05 and not is_beaten(h, d):
            counter(s, h)
        h.target = drive_target(s, h)
        tick(s)
        if beat is None and is_beaten(h, d):
            beat = t + 0.1
        status = "STRIPPED" if s.done else f"past him at {beat:.1f} s" if beat else f"attacking {h.drive_side}"
        frames.append(poser(s.players, s, f"{status}, ball in {h.ball_hand} hand"))
        if s.done or distance_to_hoop(h.pos) < 6:
            break
    frames += [frames[-1]] * 5
    end = "stripped" if s.done else f"got past at {beat:.1f} s" if beat else "defender stayed in front"
    animate(frames, teams_of(s), path, f"{title}: {end}", trails=[0, 1], fps=5, zoom=(5, 45, 0, 34))


def drive_line_gif():
    """Two drives from the drill: one that gets past, one where the defender stays in front."""
    scripted_drive_gif("drill_drive_line.gif", "Driving line (45 degrees, then the rim)", "right", seed=pick_seed(True))
    scripted_drive_gif("drill_drive_line_contained.gif", "Driving line, defender contains", "right", seed=pick_seed(False))


def pick_seed(want_beat: bool) -> int:
    """First drill seed (driving right, no counter) that ends the way we want to show."""
    for seed in range(40):
        s, h, _ = drills.drive_setup(seed, 12)
        out, _ = drills.run_drive(s, h, "right")
        if (out == "beat him") == want_beat and out != "stripped":
            return seed
    return 0


def counter_gif():
    scripted_drive_gif("drill_counter.gif", "Counter: drive right, cross over at 0.6 s", "right", counter_at=0.6)


def contained_choice_gif():
    """A contained drive and the driver's instinct (pull-up / pass / reset), with two corner shooters."""
    from plays import attack
    want = None
    for seed in range(60):                     # show one that passes out after being contained
        s, h = drills.contained_setup(seed)
        choice, info = drills.contained_possession(s, h)
        if choice == "pass" and info == "completed":
            want = seed
            break
    s, h = drills.contained_setup(want if want is not None else 0)
    poser, frames, last = Poser(), [], ""
    for _ in range(45):
        if s.done:
            break
        if isinstance(s.ball, Held) and s.ball.holder == h.player_id:
            attack(s, h)
        tick(s)
        for e in s.events[-2:]:
            if "contained" in e or "drives" in e or "caught" in e:
                last = e.split(" ", 1)[1]
        frames.append(poser(s.players, s, last))
        if isinstance(s.ball, Held) and s.ball.holder != h.player_id:
            frames += [poser(s.players, s, last)] * 6
            break
    animate(frames, teams_of(s), "drill_contained_choice.gif",
            "Contained drive: the driver's instinct (pull up / pass / reset)", trails=[0, 3], fps=5)


def behind_backboard_gif():
    """Corner baseline drive: the backboard (thick line) and no shots from behind it."""
    poser, frames, final = Poser(), [], {}
    def rec(s):
        final["s"] = s
        last = next((e.split(" ", 1)[1] for e in reversed(s.events) if "contained" in e or "starts" in e
                     or "release" in e or "drives" in e), "")
        frames.append(poser(s.players, s, last[:70]))
    shot_behind, _, result = drills.baseline_drive(2, record=rec)
    frames += poser.shot_flight(final["s"], frames[-1]) or [frames[-1]] * 6
    end = result.outcome.value if result else "no shot"
    animate(frames, [Team.OFFENSE, Team.DEFENSE], "drill_behind_backboard.gif",
            f"Baseline drive vs the backboard (8 s clock): {end}", trails=[0, 1], fps=5, zoom=(15, 50, 0, 25))


if __name__ == "__main__":
    lane_agility_gif(); slide_gif(); closeout_gif(); screen_gif(0, "over"); screen_gif(1, "under"); drive_gif()
    protection_gif(); crossover_gif(5.5, "with_space", False); crossover_gif(2.4, "in_his_face", True)
    pass_by_defender_gif(); drive_line_gif(); counter_gif(); contained_choice_gif(); behind_backboard_gif()
    print("saved drill_lane_agility.gif, drill_defensive_slide.gif, drill_closeout.gif, "
          "drill_screen_over.gif, drill_screen_under.gif, drill_drive.gif,\n      drill_ball_protection.gif, "
          "drill_crossover_with_space.gif, drill_crossover_in_his_face.gif, drill_pass_deflection.gif,\n      "
          "drill_drive_line.gif, drill_drive_line_contained.gif, drill_counter.gif,\n      "
          "drill_contained_choice.gif, drill_behind_backboard.gif")
