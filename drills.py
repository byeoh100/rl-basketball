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
    steals per 100 possessions:   ~8 (about half strips, half pass steals)
Drills with no published benchmark are reported for plausibility.

Run:  python drills.py
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ball import STEAL_HAZARD_MAX, STEAL_CURVE, check_steals, hand_to_ball, throw_pass, update_dribble
from physics import MAX_SPEED, integrate, stagger_reactions
from shot import contest_gap, make_probability, start_shot
from sim import tick
from state import (ARM_REACH, HOOP, DefenseState, GameState, Held, Loose, Pass, PlayState, PlayerState,
                   Team, ball_position, distance_to_hoop, is_three_pointer)

BENCHMARKS = {
    "3/4-court sprint (s)": (3.3, "NBA combine, drafted players: 3.3 +/- 0.1 s"),
    "lane agility (s)": (11.25, "NBA combine: most players 11.0-11.5 s"),
    "catch-and-shoot 3P%": (37.4, "NBA 2024-25 league average"),
    "pull-up 3P%": (33.3, "NBA 2022-23 league average"),
    "drives ending in a pass %": (47.0, "NBA teams 2025-26: roughly 43-51%"),
    "steals per 100 possessions": (8.0, "NBA league average, roughly half on the dribble"),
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
    beaten = stripped = 0
    for seed in range(n):
        angle = np.radians(-40 + 80 * seed / max(n - 1, 1))
        start = HOOP + 26 * np.array([np.sin(angle), np.cos(angle)])
        s = mini_game({0: tuple(start)}, {5: (tuple(start + (HOOP - start) / 26 * 3.5), 0)}, holder=0, seed=seed)
        h, d = s.players[0], s.players[1]
        for _ in range(40):
            h.target = HOOP + np.array([0.0, 1.5])
            tick(s)
            if s.done or distance_to_hoop(h.pos) < 8:
                break
        stripped += s.done
        beaten += not s.done and distance_to_hoop(h.pos) < distance_to_hoop(d.pos)
    return {"drives where the defender got beaten %": round(100 * beaten / n),
            "drives stripped %": round(100 * stripped / n)}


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


# ---------------------------------------------------------------------------
# Ball handling drills (Day 5: hands)
# ---------------------------------------------------------------------------

def steal_curve() -> dict:
    """The model itself: strip chance per second by how far the defender's hand has to reach."""
    return {f"{r:.1f} ft": f"{100 * (1 - np.exp(-STEAL_HAZARD_MAX * max(0, 1 - r / ARM_REACH) ** STEAL_CURVE)):.0f}%"
            for r in (0.5, 1.0, 1.5, 2.0, 2.5)}


def protect_setup(defender_xy, ball_hand, seed):
    """Handler at (25, 30) facing the hoop; one defender facing him. Nobody moves."""
    s = mini_game({0: (25, 30)}, {5: (defender_xy, 0)}, holder=0, seed=seed)
    s.players[0].facing = np.array([0.0, -1.0])
    s.players[0].ball_hand = ball_hand
    d = s.players[1]
    d.facing = (s.players[0].pos - d.pos) / np.linalg.norm(s.players[0].pos - d.pos)
    return s


def ball_protection(n: int = 400, seconds: float = 2.0) -> dict:
    """
    A defender stands at arm's length off the handler's right hip for 2 s.
    Ball in the right hand (exposed) vs the left (his body is in between).
    The body-between-ball-and-defender rule should make a big difference.
    """
    out = {}
    for hand, label in (("right", "ball on the defender's side"), ("left", "body between (other hand)")):
        stolen = 0
        for seed in range(n):
            s = protect_setup((22.5, 29.0), hand, seed)
            for _ in range(int(seconds * 10)):
                check_steals(s)
                if s.done:
                    stolen += 1
                    break
        reach = hand_to_ball(protect_setup((22.5, 29.0), hand, 0).players[1],
                             ball_position(protect_setup((22.5, 29.0), hand, 0)))
        out[label] = f"{100 * stolen / n:.0f}% stripped in {seconds:.0f} s (reach {reach:.1f} ft)"
    return out


def crossover_risk(n: int = 400) -> dict:
    """
    The defender is over on the ball side, so the reflex crosses over (0.3 s with
    the ball in front). Crossing with space is safe; crossing in his face is not.
    """
    out = {}
    for gap, label in ((5.5, "with space (5.5 ft)"), (2.4, "in his face (2.4 ft)")):
        stolen = 0
        for seed in range(n):
            xy = (25 - gap * 0.55, 30 - gap * 0.835)       # in front, shaded to the handler's right (ball side)
            s = protect_setup(xy, "right", seed)
            update_dribble(s)
            for _ in range(4):                               # through the crossover
                check_steals(s)
                if s.done:
                    stolen += 1
                    break
                s.tick += 1
        out[label] = f"{100 * stolen / n:.0f}% stripped during the crossover"
    return out


def handler_vs_pressure(n: int = 60) -> dict:
    """Handler goes side to side for 6 s against tight man: crossovers and strips."""
    stripped = crossovers = 0
    for seed in range(n):
        s = mini_game({0: (25, 30)}, {5: ((25, 27), 0)}, holder=0, scheme=0, seed=seed)
        for k in range(60):
            s.players[0].target = np.array([15.0 if (k // 15) % 2 == 0 else 35.0, 30.0])
            tick(s)
            if s.done:
                break
        stripped += s.done
        crossovers += sum("crosses over" in e for e in s.events)
    return {"crossovers per 6 s": round(crossovers / n, 1), "stripped %": round(100 * stripped / n)}


def pass_by_defender(n: int = 600) -> dict:
    """A pass flies past a defender standing still at different distances from its line (his hands decide)."""
    out = {}
    for off in (1.3, 1.8, 2.4, 3.6):
        res = {"through": 0, "deflected": 0, "intercepted": 0}
        for seed in range(n):
            s = mini_game({0: (25, 30), 1: (5, 30)}, {5: ((15, 40), 1)}, holder=0, seed=seed)
            s.players[0].facing = np.array([-1.0, 0.0])
            s.players[0].ball_hand = "left"                  # facing left, left hand is toward the hoop side
            line_y = ball_position(s)[1]
            s.players[1].pos[1] = line_y
            d = s.players[2]
            d.pos = np.array([15.0, line_y + off]); d.facing = np.array([0.0, -1.0])
            d.last_decision_tick = 0                         # he saw it coming
            throw_pass(s, 1)
            from ball import ball_tick
            for _ in range(8):
                ball_tick(s)
                if s.done or not isinstance(s.ball, Pass):
                    break
            key = "intercepted" if s.done else "deflected" if isinstance(s.ball, Loose) else "through"
            res[key] += 1
        out[f"{off} ft off the line"] = ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in res.items())
    return out


# ---------------------------------------------------------------------------
# Dribble moves (Day 6). The moves are called directly with scripted timing,
# so these measure the MOVES, not the placeholder rules in decisions.py.
# ---------------------------------------------------------------------------

def drive_setup(seed: int, n: int):
    """Handler on the arc at one of n angles; tight-man defender settled at the scheme's cushion, toward the rim."""
    angle = np.radians(-40 + 80 * (seed % n) / max(n - 1, 1))
    start = HOOP + 26 * np.array([np.sin(angle), np.cos(angle)])
    from defense import SCHEMES
    cushion = SCHEMES[0].on_ball_distance        # start settled at the scheme's cushion, like a real possession
    s = mini_game({0: tuple(start)}, {5: (tuple(start + (HOOP - start) / 26 * cushion), 0)}, holder=0, seed=seed)
    return s, s.players[0], s.players[1]


def run_drive(s, h, side, counter_at=None, seconds=4.0):
    """
    Script one drive: attack `side`, optionally counter at `counter_at` seconds.
    Returns (outcome, seconds until his hip was past the defender or None).
    """
    from moves import counter, drive_target, is_beaten, start_drive
    start_drive(s, h, side)
    beat_time = None
    for k in range(int(seconds * 10)):
        t = k * 0.1
        if counter_at is not None and abs(t - counter_at) < 0.05 and h.counters_used == 0 \
                and not is_beaten(h, s.players[1]):
            counter(s, h)
        h.target = drive_target(s, h)
        tick(s)
        if s.done:
            return "stripped", beat_time
        if beat_time is None and is_beaten(h, s.players[1]):
            beat_time = t + 0.1
        if distance_to_hoop(h.pos) < 6:
            break
    return ("beat him" if beat_time is not None else "stayed in front"), beat_time


def drive_line(n: int = 60) -> dict:
    """The driving line alone (no counter), alternating sides, vs a set tight-man defender."""
    res, times = {"beat him": 0, "stayed in front": 0, "stripped": 0}, []
    for seed in range(n):
        s, h, _ = drive_setup(seed, 12)
        out, t = run_drive(s, h, "left" if seed % 2 else "right")
        res[out] += 1
        if t is not None:
            times.append(t)
    out = {k: f"{100 * v / n:.0f}%" for k, v in res.items()}
    out["time to get past (s)"] = round(float(np.mean(times)), 2) if times else None
    return out


def counter_timing(n: int = 60) -> dict:
    """Drive one side, then counter at a scripted time. Earlier = defender closer = riskier crossover?"""
    out = {}
    for at in (None, 0.2, 0.4, 0.6, 0.8):
        res = {"beat him": 0, "stayed in front": 0, "stripped": 0}
        for seed in range(n):
            s, h, _ = drive_setup(seed, 12)
            o, _ = run_drive(s, h, "left" if seed % 2 else "right", counter_at=at)
            res[o] += 1
        out["no counter" if at is None else f"counter at {at:.1f} s"] = \
            ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in res.items())
    return out


def contained_setup(seed: int):
    """Handler on the arc vs a set tight-man defender, two shooters in the corners (guarded)."""
    angle = np.radians(-30 + 60 * (seed % 7) / 6)
    start = HOOP + 26 * np.array([np.sin(angle), np.cos(angle)])
    s = mini_game({0: tuple(start), 1: (1.5, 4.0), 2: (48.5, 4.0)},
                  {5: (tuple(start + (HOOP - start) / 26 * 4.45), 0), 6: ((5.0, 6.0), 1), 7: ((45.0, 6.0), 2)},
                  holder=0, seed=seed)
    return s, s.players[0]


def contained_possession(s, h, seconds=6.0):
    """Run the driver's instinct (plays.attack) until his first contained choice plays out."""
    from plays import attack
    for _ in range(int(seconds * 10)):
        if s.done:
            break
        if isinstance(s.ball, Held) and s.ball.holder == h.player_id:
            attack(s, h)
        before = len(s.events)
        tick(s)
        new = " ".join(s.events[before - 3:])
        if "backs out to reset" in new:
            return "reset", None
        if isinstance(s.ball, Held) and s.ball.holder != h.player_id:
            return "pass", "completed"
    if not s.done:
        return "none", None
    if s.result.outcome.name in ("INTERCEPTION", "RECOVERY"):
        return "pass", "turned over"
    if s.result.shot_tag is not None:
        return "pull-up" if s.result.shot_tag == "improvised" else "finish", s.result.expected_points
    return "stripped", None


def contained_choice(n: int = 140) -> dict:
    """
    How the driver's instinct (decisions.contained_choice) handles a contained
    drive: how often each choice, what the pull-ups are worth, how often the
    pass gets through. Drives that get past and finish are counted separately.
    """
    from collections import Counter
    c, pull_ep, passes = Counter(), [], Counter()
    for seed in range(n):
        s, h = contained_setup(seed)
        choice, info = contained_possession(s, h)
        c[choice] += 1
        if choice == "pull-up":
            pull_ep.append(info)
        if choice == "pass":
            passes[info] += 1
    out = {k: f"{100 * v / n:.0f}%" for k, v in c.most_common()}
    if pull_ep:
        out["pull-up expected points"] = round(float(np.mean(pull_ep)), 2)
    if passes:
        out["passes completed"] = f"{passes['completed']}/{sum(passes.values())}"
    return out


def baseline_drive(seed: int, record=None):
    """
    Corner baseline drive against a defender, 8 s on the shot clock so it must
    end in a shot. Runs the driver's instinct (plays.attack) and the forced-shot
    rule. Returns (shot taken from behind the board?, ticks he held the ball
    behind the board, result).
    """
    from decisions import decide_shot
    from plays import attack
    from shot import start_shot
    from state import behind_backboard
    s = mini_game({0: (44.0, 8.0)}, {5: ((41.0, 9.0), 0)}, holder=0, seed=seed)
    s.shot_clock = 8.0
    h, behind_ticks, shot_behind = s.players[0], 0, None
    for _ in range(100):
        if s.done:
            break
        if isinstance(s.ball, Held) and s.shot is None:
            if decide_shot(s) == "forced":
                start_shot(s, tag="forced")
            else:
                attack(s, h)
        if s.shot is not None and shot_behind is None:
            shot_behind = behind_backboard(h.pos)
        tick(s)
        if isinstance(s.ball, Held) and behind_backboard(h.pos):
            behind_ticks += 1
        if record is not None:
            record(s)
    return shot_behind, behind_ticks, s.result


def behind_backboard_drill(n: int = 60) -> dict:
    """
    Layups in front of vs behind the board (the model), and corner baseline
    drives: does the driver ever take a shot from behind the board?
    """
    from shot import make_probability
    out = {"layup in front (2.75 ft)": f"{100 * make_probability(2.75, 10, 0):.0f}%",
           "layup behind the board (2.75 ft)": f"{100 * make_probability(2.75, 10, 0, behind_board=True):.0f}%"}
    behind = shots = ticks = 0
    ep = []
    for seed in range(n):
        shot_behind, t, result = baseline_drive(seed)
        ticks += t
        if shot_behind is not None:
            shots += 1
            behind += shot_behind
        if result is not None:
            ep.append(result.expected_points)
    out["baseline drives: shots from behind the board"] = f"{behind}/{shots}"
    out["seconds holding the ball behind the board (avg)"] = round(ticks / n / 10, 2)
    out["expected points per baseline drive"] = round(float(np.mean(ep)), 2) if ep else None
    return out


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
    print("\nBALL HANDLING (hands)")
    for fn in (steal_curve, ball_protection, crossover_risk, handler_vs_pressure, pass_by_defender):
        print(f"  {fn.__name__}: {fn()}")
    print("\nDRIBBLE MOVES (scripted)")
    for fn in (drive_line, counter_timing, contained_choice, behind_backboard_drill):
        print(f"  {fn.__name__}: {fn()}")
    print("\nBENCHMARKS")
    for k, (v, src) in BENCHMARKS.items():
        print(f"  {k:28s} {v:6.1f}   ({src})")
