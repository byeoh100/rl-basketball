"""
Plays (Day 4), 5-on-5. A play is a STATE MACHINE: a list of phases. Each phase
sets where the offense goes and what it does, and has a TRIGGER that moves it to
the next phase, plus a time limit so a play can't wait forever.

Design decisions:
- 5-out neutral formation: top, two wings, two corners. Every play starts from
  it, so the formation doesn't give the play away. The defense sets up first.
- The menu (7 choices for the play-caller):
      0 pick and roll, left       1 pick and roll, right
      2 pick and pop, left        3 pick and pop, right
      4 give and go, inside cut   5 give and go, outside cut
      6 isolation (one driver, four shooters)
- Pick plays: the wing on that side comes up to screen. The handler can pass to
  the roller/popper, kick out to an open shooter when help comes, or finish.
- Give and go: pass to the most open teammate, cut, and a teammate fills the top.
- Triggers are events with a time limit. A timed-out play breaks down and falls
  back to isolation.
- Screens are legal: the screener picks his spot once, with a small gap, stops,
  and stays set. Contact comes from the defender running into him.
- Shots: each play aims for its designed shot; whoever has the ball also takes
  an improvised shot when completely open (a layup or a three), but only once
  the play's key action has had its chance; and a forced shot when the shot
  clock is nearly out. Every shot is tagged.
- All choices with the ball go through decisions.py (decision points), so a
  learned policy can replace those rules later.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ball import throw_pass
from decisions import (contained_choice, decide_shot, lane_is_open, pick_drive_side, pick_open_shooter,
                       should_counter)
from defense import (N_TRAINING_SCHEMES, RANDOM_CUSHION, RANDOM_ON_BALL, RANDOM_SAG, RANDOM_SCREENS, SCHEMES,
                     defender_of, defender_target)
from moves import counter, drive_target, is_contained, reset_done, start_drive, start_reset, track_drive
from physics import PLAYER_RADIUS, stagger_reactions

MIN_CUSHION = 2 * PLAYER_RADIUS + 0.1   # ft between a defender's and his man's centers at setup (audit, Dec 31)
from shot import LAYUP_RANGE, nearest_defender_gap, start_shot
from state import (COURT_WIDTH, HALF_COURT_LENGTH, HOOP, PLAYERS_PER_TEAM, TICK_SECONDS, DefenseState, GameState,
                   Held, PlayState, PlayerState, Team, behind_backboard, distance_to_hoop, is_three_pointer, vlen)

PLAY_NAMES = ["pick and roll left", "pick and roll right", "pick and pop left", "pick and pop right",
              "give and go inside", "give and go outside", "isolation"]

# 5-out: 0 top, 1 left wing, 2 right wing, 3 left corner, 4 right corner (all behind the arc)
FORMATION = {0: (25.0, 31.0), 1: (7.0, 22.0), 2: (43.0, 22.0), 3: (1.5, 4.0), 4: (48.5, 4.0)}
TOP = np.array(FORMATION[0])
SCREEN_GAP = 2.6        # ft center to center: bodies are 2 ft wide, so ~0.6 ft of space
GO_WINDOW = 1.5         # s: the give-and-go cutter's window before improvised shots are allowed


# ---------------------------------------------------------------------------
# Setting up a possession
# ---------------------------------------------------------------------------

def set_up_possession(seed: int, scheme_id: int | None = None, position_jitter: float = 0.0,
                      cushion_spread: float = 0.0, sag_spread: float = 0.0,
                      off_ball_spread: float = 0.0, randomize_defense: bool = False) -> GameState:
    """
    Neutral formation; the defense picks a scheme and sets up. No play yet:
    the coach environment looks at this state BEFORE it calls the play.
    Variation (coach env, Dec 27; all off by default, so old seeds replay exactly):
      position_jitter  each offensive player starts up to this many ft from his spot
      cushion_spread   this possession's on-ball cushion = scheme value +/- this (uniform)
      sag_spread       this possession's off-ball sag = scheme value +/- this, kept in [0, 1]
      off_ball_spread  this possession's off-ball cushion = scheme value +/- this ft
      randomize_defense  mix-and-match (coach step 6): every defense setting drawn on its own
                       from the RANDOM_* ranges in defense.py, ignoring the scheme's values
    """
    rng = np.random.default_rng(seed)
    if scheme_id is None:
        scheme_id = int(rng.integers(N_TRAINING_SCHEMES))   # the defense picks at random (never the hybrid)
    spots = [np.array(FORMATION[i], dtype=float) for i in range(PLAYERS_PER_TEAM)]
    if position_jitter > 0:
        for i, spot in enumerate(spots):
            angle, r = rng.uniform(0, 2 * np.pi), position_jitter * np.sqrt(rng.uniform())   # uniform in a disc
            spots[i] = np.clip(spot + r * np.array([np.cos(angle), np.sin(angle)]),
                               [1.0, 1.0], [COURT_WIDTH - 1.0, HALF_COURT_LENGTH - 1.0])
    players = [PlayerState(i, Team.OFFENSE, spots[i], np.zeros(2)) for i in range(PLAYERS_PER_TEAM)]
    assignments = {PLAYERS_PER_TEAM + i: i for i in range(PLAYERS_PER_TEAM)}
    players += [PlayerState(d, Team.DEFENSE, players[o].pos.copy(), np.zeros(2)) for d, o in assignments.items()]
    defense = DefenseState(scheme_id=scheme_id, assignments=assignments)
    if randomize_defense:
        defense.on_ball_distance = float(rng.uniform(*RANDOM_ON_BALL))
        defense.cushion = float(rng.uniform(*RANDOM_CUSHION))
        defense.max_sag = float(rng.uniform(*RANDOM_SAG))
        defense.helps = bool(rng.integers(2))
        defense.screen = str(RANDOM_SCREENS[rng.integers(len(RANDOM_SCREENS))])
    elif cushion_spread > 0 or sag_spread > 0 or off_ball_spread > 0:
        base = SCHEMES[scheme_id]
        # at least MIN_CUSHION: two bodies need 2 x PLAYER_RADIUS = 2.0 ft, so a closer draw would start the
        # defender inside his man (only the wide spreads of the noisier robustness world reach that low)
        defense.on_ball_distance = float(max(MIN_CUSHION, base.on_ball_distance + rng.uniform(-cushion_spread, cushion_spread)))
        defense.max_sag = float(np.clip(base.max_sag + rng.uniform(-sag_spread, sag_spread), 0.0, 1.0))
        defense.cushion = float(max(MIN_CUSHION, base.cushion + rng.uniform(-off_ball_spread, off_ball_spread)))
    state = GameState(players=players, ball=Held(holder=0), play=PlayState(-1),
                      defense=defense, rng=rng)
    for p in players:
        if p.team is Team.DEFENSE:
            p.pos = defender_target(state, p)     # the defense sets up before the play is called
        p.target = p.pos.copy()
    stagger_reactions(state)
    return state


def call_play(state: GameState, play_id: int) -> None:
    """The coach's decision: start play `play_id` on a possession that's set up."""
    state.play = PlayState(play_id)
    PLAYS[play_id].start(state)


def new_possession(play_id: int, seed: int, scheme_id: int | None = None) -> GameState:
    """A possession with the play already called (drills, demos, tests)."""
    state = set_up_possession(seed, scheme_id)
    call_play(state, play_id)
    return state


# ---------------------------------------------------------------------------
# Helpers the plays share
# ---------------------------------------------------------------------------

def P(state: GameState, role: str) -> PlayerState:
    return state.players[state.play.roles[role]]


def holder(state: GameState) -> PlayerState | None:
    return state.players[state.ball.holder] if isinstance(state.ball, Held) else None


def drive(p: PlayerState) -> None:
    """Off the ball (a cutter): head for the rim, stopping just short of it."""
    p.target = HOOP + np.array([0.0, 1.5])


def attack(state: GameState, h: PlayerState) -> None:
    """
    With the ball (Day 6): drive on a line past his defender. The choices
    (which side, when to counter, what to do when contained) are decision
    points; the moves are skills.
    """
    if state.shot is not None:
        return                                                     # he's shooting: no drive
    if h.reset_to is not None:                                     # backing out to reset
        if reset_done(h):
            h.reset_to = None
        else:
            h.target = drive_target(state, h)
            return
    if h.drive_side is None:
        start_drive(state, h, pick_drive_side(state, h))          # decision point: which side
    else:
        track_drive(state, h)
        if should_counter(state, h):                               # decision point: change direction?
            counter(state, h)
        elif is_contained(state, h):                               # decision point: contained, now what?
            choice, receiver = contained_choice(state, h)
            if choice == "pull-up":
                start_shot(state, tag="improvised")
                return
            if choice == "pass":
                state.events.append(f"t={state.tick/10:.1f} {h.player_id} is contained: passes out")
                throw_pass(state, receiver.player_id)
                state.play.broke_down = True                       # whoever catches it runs isolation
                return
            start_reset(state, h)
    h.target = drive_target(state, h)


def hold_spots(state: GameState, *exclude: PlayerState) -> None:
    """Everyone not busy in the play holds (or returns to) his 5-out spot."""
    for p in state.players:
        if p.team is Team.OFFENSE and p not in exclude:
            p.target = np.array(FORMATION[p.player_id])


def finish_at_rim(state: GameState, p: PlayerState) -> bool:
    """The designed finish: a layup once he's in layup range, in FRONT of the backboard."""
    if holder(state) is p and state.shot is None and distance_to_hoop(p.pos) <= LAYUP_RANGE \
            and not behind_backboard(p.pos):
        start_shot(state, tag="designed")
        return True
    return False


def kick_out(state: GameState, h: PlayerState) -> bool:
    """Decision point: kick to an open shooter. The catcher's shot counts as designed."""
    if state.shot is not None:
        return False
    s = pick_open_shooter(state, h)
    if s is None:
        return False
    state.play.roles["kick"] = s.player_id
    throw_pass(state, s.player_id)
    return True


def catch_and_shoot(state: GameState) -> bool:
    """A player who caught a designed pass at the arc (kick-out, pop) shoots it."""
    h = holder(state)
    if h is None or state.shot is not None or state.play.roles.get("kick") != h.player_id:
        return False
    start_shot(state, tag="designed")
    return True


# ---------------------------------------------------------------------------
# The play machinery
# ---------------------------------------------------------------------------

@dataclass
class Phase:
    name: str
    act: Callable[[GameState], None]        # set targets, maybe pass or shoot
    done: Callable[[GameState], bool]       # the trigger to move on
    limit: float                            # seconds before the play breaks down


@dataclass
class Play:
    name: str
    setup: Callable[[GameState], None]      # assign roles
    phases: list[Phase]
    # Improvised (open) shots only once the play's key action has had its chance
    # (Day 4). Default: once the last phase is reached.
    key_action_done: Callable[[GameState], bool] | None = None

    def improvising_allowed(self, state: GameState) -> bool:
        if state.play.broke_down:
            return True
        if self.key_action_done is not None:
            return self.key_action_done(state)
        return state.play.phase == len(self.phases) - 1

    def start(self, state: GameState) -> None:
        self.setup(state)
        state.events.append(f"t=0.0 play called: {self.name} (roles {state.play.roles})")


def run_play(state: GameState) -> None:
    """Called every tick before the simulation steps: run the current phase, then the shot decision point."""
    if state.done:
        return
    play = state.play
    if catch_and_shoot(state):
        return
    if play.broke_down:
        isolation_fallback(state)
    else:
        phases = PLAYS[play.play_id].phases
        phase = phases[play.phase]
        phase.act(state)
        if not state.done and phase.done(state):
            if play.phase + 1 < len(phases):
                play.phase += 1
                play.phase_time = 0.0
                state.events.append(f"t={state.tick/10:.1f} phase -> {phases[play.phase].name}")
        elif play.phase_time >= phase.limit:
            play.broke_down = True
            state.events.append(f"t={state.tick/10:.1f} play broke down in '{phase.name}': isolation")
        play.phase_time += TICK_SECONDS
    if not state.done and state.shot is None:
        tag = decide_shot(state)
        if tag == "improvised" and not PLAYS[play.play_id].improvising_allowed(state):
            tag = None                     # let the play's key action have its chance first
        if tag:
            start_shot(state, tag=tag)


def isolation_fallback(state: GameState) -> None:
    """Whoever has the ball drives; everyone else spaces to his spot; kick if a shooter is open."""
    h = holder(state)
    if h is None:
        return
    hold_spots(state, h)
    if finish_at_rim(state, h) or kick_out(state, h):
        return
    attack(state, h)


# ---------------------------------------------------------------------------
# Pick and roll / pick and pop
# ---------------------------------------------------------------------------

def pick_play(side: str, finish: str) -> Play:
    """finish = 'roll' (the screener dives to the rim) or 'pop' (he steps back out for a three)."""
    screener_id = 1 if side == "left" else 2
    elbow = np.array([17.0, 19.0]) if side == "left" else np.array([33.0, 19.0])
    roll_spot = HOOP + np.array([-2.0 if side == "left" else 2.0, 2.0])
    pop_spot = np.array(FORMATION[screener_id])

    def setup(state):
        state.play.roles = {"handler": 0, "screener": screener_id}

    def screen_spot(state):
        """
        A legal screen: the spot is chosen ONCE, beside the handler's defender on the
        side the handler will drive, with a small gap (SCREEN_GAP center to center,
        about half a foot of space). The screener stops there and stays set; contact
        only happens when the defender moves into him.
        """
        if "screen" not in state.play.spots:
            h, d = P(state, "handler"), defender_of(state, 0)
            to_hoop = (HOOP - h.pos) / vlen(HOOP - h.pos)
            perp = np.array([to_hoop[1], -to_hoop[0]])          # sideways, relative to the drive
            if (perp[0] < 0) != (side == "left"):
                perp = -perp
            state.play.spots["screen"] = d.pos + perp * SCREEN_GAP
        return state.play.spots["screen"]

    def set_screen(state):
        hold_spots(state, P(state, "screener"), P(state, "handler"))
        P(state, "screener").target = screen_spot(state)
        P(state, "handler").target = P(state, "handler").pos.copy()

    def screen_is_set(state):
        if state.tick < state.defense.no_switch_until:
            return True                    # the defense already switched it: the screen did its job
        s = P(state, "screener")
        return vlen(s.pos - screen_spot(state)) < 0.5 and vlen(s.vel) < 1.0

    def use_screen(state):
        P(state, "screener").target = P(state, "screener").pos.copy()     # stays set
        P(state, "handler").target = elbow

    def finish_phase(state):
        h, s = P(state, "handler"), P(state, "screener")
        hold_spots(state, h, s)
        s.target = roll_spot if finish == "roll" else pop_spot
        if holder(state) is h and state.shot is None:            # mid-shot: no passing (Dec 27 bug)
            if finish_at_rim(state, h):
                return
            ready = distance_to_hoop(s.pos) < 8 if finish == "roll" else is_three_pointer(s.pos)
            if ready and lane_is_open(state, h, s):                # decision point: hit the screener
                if finish == "pop":
                    state.play.roles["kick"] = s.player_id
                throw_pass(state, s.player_id)
                return
            if kick_out(state, h):                                # decision point: kick out
                return
            attack(state, h)
        elif holder(state) is s and finish == "roll":
            finish_at_rim(state, s) or attack(state, s)

    return Play(f"pick and {finish} {side}", setup, [
        Phase("set screen", set_screen, screen_is_set, limit=3.0),
        Phase("use screen", use_screen, lambda st: st.play.phase_time >= 0.6, limit=1.0),
        Phase(finish, finish_phase, lambda st: False, limit=6.0),
    ], key_action_done=lambda st: st.play.phase >= 1)      # open shots allowed coming off the screen


# ---------------------------------------------------------------------------
# Give and go (with cut and fill)
# ---------------------------------------------------------------------------

def give_and_go(cut_side: str) -> Play:
    def setup(state):
        state.play.roles = {"cutter": 0}

    def give(state):
        """Decision point: give it to the most open teammate whose passing lane is clear (wait if none)."""
        c = P(state, "cutter")
        hold_spots(state, c)
        if holder(state) is not c or "receiver" in state.play.roles:
            return
        if state.shot is not None:
            return                                                # mid-shot: no passing
        mates = [p for p in state.players if p.team is Team.OFFENSE and p is not c]
        options = [p for p in mates if lane_is_open(state, c, p)]
        if not options:
            return
        receiver = max(options, key=lambda p: nearest_defender_gap(state, p.pos))
        fillers = [p for p in mates if p is not receiver]
        filler = min(fillers, key=lambda p: vlen(p.pos - TOP))
        state.play.roles.update(receiver=receiver.player_id, filler=filler.player_id)
        throw_pass(state, receiver.player_id)

    def go(state):
        c, r, f = P(state, "cutter"), P(state, "receiver"), P(state, "filler")
        hold_spots(state, c, r, f)
        c.cut_side = cut_side
        drive(c)
        f.target = TOP                                            # cut and fill: keep a safe outlet up top
        r.target = r.pos.copy()
        if holder(state) is r and state.shot is None:            # mid-shot: no passing
            d = defender_of(state, c.player_id)
            past = distance_to_hoop(c.pos) < distance_to_hoop(d.pos) or distance_to_hoop(c.pos) < 12
            if past and distance_to_hoop(c.pos) < 15 and lane_is_open(state, r, c):   # decision point
                throw_pass(state, c.player_id)
        elif holder(state) is c:
            finish_at_rim(state, c) or attack(state, c)

    def cutter_had_his_chance(state):
        return state.play.phase == 1 and (state.play.phase_time >= GO_WINDOW or holder(state) is P(state, "cutter"))

    return Play(f"give and go {cut_side}", setup, [
        Phase("give", give, lambda st: "receiver" in st.play.roles and holder(st) is P(st, "receiver"),
              limit=2.0),
        Phase("go", go, lambda st: False, limit=4.0),
    ], key_action_done=cutter_had_his_chance)


# ---------------------------------------------------------------------------
# Isolation: one driver, four shooters
# ---------------------------------------------------------------------------

def isolation() -> Play:
    def setup(state):
        state.play.roles = {"driver": 0}

    def drive_and_kick(state):
        d = P(state, "driver")
        hold_spots(state, d)
        if holder(state) is d and not (finish_at_rim(state, d) or kick_out(state, d)):
            attack(state, d)

    return Play("isolation", setup, [Phase("drive and kick", drive_and_kick, lambda st: False, limit=8.0)])


PLAYS = [pick_play("left", "roll"), pick_play("right", "roll"),
         pick_play("left", "pop"), pick_play("right", "pop"),
         give_and_go("inside"), give_and_go("outside"), isolation()]
assert [p.name for p in PLAYS] == PLAY_NAMES


def play_possession(play_id: int, seed: int, scheme_id: int | None = None, record: bool = False):
    """Run one full possession. Returns the final state (and frames if record=True)."""
    from sim import tick
    from render import Poser
    state = new_possession(play_id, seed, scheme_id)
    frames, poser = [], Poser()
    while not state.done:
        run_play(state)
        if state.done:
            break
        tick(state)
        if record:
            label = "shooting" if state.shot is not None else type(state.ball).__name__
            frames.append(poser(state.players, state, f"ball: {label}"))
    if record and frames:
        frames += poser.shot_flight(state, frames[-1])        # drawing only: the ball's flight to the rim
    return (state, frames) if record else state
