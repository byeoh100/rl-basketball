"""
Movement and skill drills (movement polish session).

Each drill isolates ONE skill with one to three players, measures it, and
compares it with an NBA benchmark where one exists. They work like unit tests
for movement: rerun them after every physics change.

Motion metrics recorded for every drill (see track()):
    top speed, peak acceleration, direction reversals (vibration), time.

Benchmarks (real NBA numbers, looked up Dec 23):
    3/4-court sprint (75 ft):     ~3.3 s for drafted players (combine)
    lane agility (around the key): ~11.0-11.5 s for most combine players
    catch-and-shoot 3P%:          37.4% league average (2024-25)
    pull-up 3P%:                  33.3% league average (2022-23)
    drives ending in a pass:      roughly 43-51% by team (2025-26)
Drills with no published benchmark are reported for plausibility.

Run:  python drills.py
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ball import throw_pass
from physics import MAX_SPEED, integrate, stagger_reactions
from shot import contest_gap, make_probability, start_shot
from sim import tick
from state import (HOOP, DefenseState, GameState, Held, Pass, PlayState, PlayerState, Team,
                   distance_to_hoop, is_three_pointer)

BENCHMARKS = {
    "3/4-court sprint (s)": (3.3, "NBA combine, drafted players: 3.3 +/- 0.1 s"),
    "lane agility (s)": (11.25, "NBA combine: most players 11.0-11.5 s"),
    "catch-and-shoot 3P%": (37.4, "NBA 2024-25 league average"),
    "pull-up 3P%": (33.3, "NBA 2022-23 league average"),
    "drives ending in a pass %": (47.0, "NBA teams 2025-26: roughly 43-51%"),
}


# ---------------------------------------------------------------------------
# Motion metrics
# ---------------------------------------------------------------------------

@dataclass
class Track:
    speeds: list[float] = field(default_factory=list)
    accels: list[float] = field(default_factory=list)
    reversals: int = 0
    _last_vel: np.ndarray | None = None

    def record(self, p: PlayerState, dt: float = 0.1) -> None:
        s = float(np.linalg.norm(p.vel))
        if self._last_vel is not None:
            self.accels.append(float(np.linalg.norm(p.vel - self._last_vel)) / dt)
            if s > 0.3 and np.linalg.norm(self._last_vel) > 0.3 and np.dot(p.vel, self._last_vel) < 0:
                self.reversals += 1
        self.speeds.append(s)
        self._last_vel = p.vel.copy()

    def summary(self) -> str:
        return (f"top speed {max(self.speeds, default=0):.1f} ft/s, peak accel "
                f"{max(self.accels, default=0):.0f} ft/s^2, reversals {self.reversals}")


def solo(pos, target=None, facing=None) -> PlayerState:
    p = PlayerState(0, Team.OFFENSE, np.array(pos, float), np.zeros(2),
                    target=None if target is None else np.array(target, float))
    p.facing = None if facing is None else np.array(facing, float)
    return p


def mini_game(offense: dict, defense: dict, holder: int, scheme: int = 0, seed: int = 0) -> GameState:
    """
    A tiny possession: offense {id: (x, y)}, defense {id: ((x, y), guards_id)}.
    Players are renumbered 0, 1, 2... (offense first, in id order) because the
    sim looks players up by position in the list.
    """
    off_ids = sorted(offense)
    new_id = {old: i for i, old in enumerate(off_ids)}
    players = [PlayerState(new_id[o], Team.OFFENSE, np.array(offense[o], float), np.zeros(2)) for o in off_ids]
    assignments = {}
    for k, d_id in enumerate(sorted(defense)):
        xy, guards = defense[d_id]
        pid = len(off_ids) + k
        players.append(PlayerState(pid, Team.DEFENSE, np.array(xy, float), np.zeros(2)))
        assignments[pid] = new_id[guards]
    s = GameState(players, Held(new_id[holder]), PlayState(0), DefenseState(scheme, assignments),
                  rng=np.random.default_rng(seed))
    for p in players:
        p.target = p.pos.copy()
    stagger_reactions(s)
    return s


# ---------------------------------------------------------------------------
# Movement drills
# ---------------------------------------------------------------------------

def sprint_75ft() -> dict:
    """Combine 3/4-court sprint: 75 ft from a standing start (open space, no court lines)."""
    p, t, tr = solo((0, 0), target=(500, 0)), 0.0, Track()
    while p.pos[0] < 75:
        integrate(p); tr.record(p); t += 0.1
    return {"3/4-court sprint (s)": round(t, 1), "motion": tr.summary()}


def sprint_and_stop() -> dict:
    """Sprint 30 ft to a spot and stop on it: overshoot and vibration check."""
    p, tr, overshoot = solo((0, 0), target=(30, 0)), Track(), 0.0
    for _ in range(40):
        integrate(p); tr.record(p)
        overshoot = max(overshoot, p.pos[0] - 30)
    return {"stop error (ft)": round(abs(p.pos[0] - 30), 2), "overshoot (ft)": round(overshoot, 2),
            "motion": tr.summary()}


def lane_agility() -> dict:
    """
    Combine lane agility, around the 16 x 19 ft key, always facing the baseline:
    sprint forward, slide across, backpedal, slide back, then the same in reverse.
    Each cone must be reached (within 0.5 ft) before heading to the next.
    """
    w, h = 16.0, 19.0
    cones = [(0, -h), (w, -h), (w, 0), (0, 0), (w, 0), (w, -h), (0, -h), (0, 0)]
    p, tr, t = solo((0, 0), facing=(0, -1)), Track(), 0.0
    for cone in cones:
        p.target = np.array(cone, float)
        while np.linalg.norm(p.pos - p.target) > 0.5 and t < 40:
            integrate(p); tr.record(p); t += 0.1
    return {"lane agility (s)": round(t, 1), "motion": tr.summary()}


def defensive_slide() -> dict:
    """A ball handler moves side to side across the top; his defender (tight man) mirrors him."""
    s = mini_game({0: (25, 30)}, {5: ((25, 27), 0)}, holder=0, scheme=0)
    handler, d = s.players[0], s.players[1]
    tr, lags = Track(), []
    for k in range(60):
        handler.target = np.array([15.0 if (k // 15) % 2 == 0 else 35.0, 30.0])
        tick(s); tr.record(d)
        lags.append(abs(d.pos[0] - handler.pos[0]))
    return {"avg sideways lag (ft)": round(float(np.mean(lags)), 1), "worst lag (ft)": round(max(lags), 1),
            "defender motion": tr.summary()}


def drive_vs_defender(n: int = 40) -> dict:
    """Handler drives from the arc at different angles against a set defender. How often is he beaten?"""
    beaten = 0
    for seed in range(n):
        angle = np.radians(-40 + 80 * seed / max(n - 1, 1))
        start = HOOP + 26 * np.array([np.sin(angle), np.cos(angle)])
        s = mini_game({0: tuple(start)}, {5: (tuple(start + (HOOP - start) / 26 * 3.5), 0)}, holder=0, seed=seed)
        h, d = s.players[0], s.players[1]
        for _ in range(40):
            h.target = HOOP + np.array([0.0, 1.5])
            tick(s)
            if distance_to_hoop(h.pos) < 8:
                break
        beaten += distance_to_hoop(h.pos) < distance_to_hoop(d.pos)
    return {"drives where the defender got beaten %": round(100 * beaten / n)}


def closeout() -> dict:
    """Defender starts in the paint; a pass goes to a shooter at the wing. How fast can he contest?"""
    s = mini_game({0: (25, 31), 1: (7, 22)}, {5: ((19, 12), 1)}, holder=0)
    throw_pass(s, 1)
    d, shooter = s.players[2], s.players[1]
    t6 = t4 = None
    tr = Track()
    for k in range(30):
        tick(s); tr.record(d)
        gap = float(np.linalg.norm(d.pos - shooter.pos))
        t6 = t6 or (gap <= 6 and round((k + 1) * 0.1, 1))
        t4 = t4 or (gap <= 4 and round((k + 1) * 0.1, 1))
    return {"start gap (ft)": round(float(np.linalg.norm(np.array([19, 12]) - np.array([7, 22]))), 1),
            "time to within 6 ft (s)": t6, "time to within 4 ft (s)": t4, "defender motion": tr.summary()}


def screen_navigation() -> dict:
    """Handler comes off a set screen; how far behind does his defender end up, going over vs under?"""
    out = {}
    for scheme, name in [(0, "over"), (1, "under")]:
        s = mini_game({0: (25, 31), 1: (22.4, 28.0)}, {5: ((25, 28), 0), 6: ((23, 24), 1)}, holder=0, scheme=scheme)
        h, d = s.players[0], s.players[2]
        for _ in range(15):
            h.target = np.array([15.0, 20.0])
            s.players[1].target = s.players[1].pos.copy()
            tick(s)
        out[f"defender gap after 1.5 s, {name} (ft)"] = round(float(np.linalg.norm(d.pos - h.pos)), 1)
    return out


# ---------------------------------------------------------------------------
# Shooting drills (expected FG% from the shot model, with real release times)
# ---------------------------------------------------------------------------

def shooting_drill(kind: str, n: int = 60) -> float:
    """
    A shooter catches at the arc (24 ft) and shoots; a defender closes out from
    a random 6-14 ft away (a typical mix from open to contested). Returns the
    average make chance in percent.
        stationary: already set on his spot
        sidestep:   slides 4 ft to his spot as the pass arrives
        run:        runs 15 ft to his spot and catches on arrival
        pullup:     dribbles at the arc and pulls up (no pass)
    """
    rng = np.random.default_rng(7)
    probs = []
    spot = HOOP + 24.5 * np.array([-np.sin(np.radians(35)), np.cos(np.radians(35))])
    for seed in range(n):
        start = {"stationary": spot, "sidestep": spot + np.array([4.0, 0.0]),
                 "run": spot + np.array([10.0, 11.0]), "pullup": spot + np.array([9.0, 4.0])}[kind]
        gap = rng.uniform(6, 14)
        dpos = spot + (HOOP - spot) / np.linalg.norm(HOOP - spot) * gap
        s = mini_game({0: (25, 33), 1: tuple(start)}, {5: (tuple(dpos), 1)}, holder=0 if kind != "pullup" else 1, seed=seed)
        shooter = s.players[1]
        shooter.target = spot.copy()
        if kind == "pullup":
            for _ in range(8):                     # dribble toward the spot, then pull up on the move
                tick(s)
            start_shot(s, tag="designed")
        else:
            if kind != "stationary":
                for _ in range(4 if kind == "sidestep" else 6):
                    tick(s)
            throw_pass(s, 1)
            while isinstance(s.ball, Pass) and not s.done:
                tick(s)
            if s.done or not isinstance(s.ball, Held):
                continue
            start_shot(s, tag="designed")
        while not s.done:
            shooter.target = shooter.pos.copy()
            tick(s)
        if s.result.shot_distance is not None:
            value = 3 if s.result.shot_distance >= 22 else 2
            probs.append(100 * s.result.expected_points / value)
    return round(float(np.mean(probs)), 1)


# ---------------------------------------------------------------------------
# Passing drills
# ---------------------------------------------------------------------------

def drive_pass_rate(n: int = 120) -> float:
    """Isolation possessions against all three schemes: of the drives, how many end in a pass?"""
    from plays import play_possession
    drives = passes = 0
    for seed in range(n):
        s = play_possession(6, seed, scheme_id=seed % 3)
        drove = any("help" in e or "pass" in e or "starts a layup" in e for e in s.events)
        if drove:
            drives += 1
            passes += any(e.split(" ", 1)[1].startswith("pass 0") for e in s.events)
    return round(100 * passes / max(drives, 1))


def closeout_decision(n: int = 60) -> dict:
    """A shooter catches as his defender closes out hard. What does the decision rule choose?"""
    from decisions import decide_shot
    choices = {"shoot": 0, "keep playing (drive/pass)": 0}
    for seed in range(n):
        gap = 4 + 8 * seed / n
        s = mini_game({0: (25, 31), 1: (7, 22)}, {5: ((7 + gap * 0.7, 22 - gap * 0.7), 1)}, holder=1, seed=seed)
        choices["shoot" if decide_shot(s) else "keep playing (drive/pass)"] += 1
    return {k: f"{100 * v // n}%" for k, v in choices.items()}


if __name__ == "__main__":
    rows = []
    print("MOVEMENT")
    for fn in (sprint_75ft, sprint_and_stop, lane_agility, defensive_slide, drive_vs_defender, closeout,
               screen_navigation):
        print(f"  {fn.__name__}: {fn()}")
    print("\nSHOOTING (average make chance, defender closing out from 6-14 ft)")
    shooting = {k: shooting_drill(k) for k in ("stationary", "sidestep", "run", "pullup")}
    for k, v in shooting.items():
        print(f"  {k:10s} {v:5.1f}%")
    print("\nPASSING")
    print(f"  drives ending in a pass: {drive_pass_rate()}%")
    print(f"  closeout decision: {closeout_decision()}")
    print("\nBENCHMARKS")
    for k, (v, src) in BENCHMARKS.items():
        print(f"  {k:28s} {v:6.1f}   ({src})")
