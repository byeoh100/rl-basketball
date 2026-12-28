"""
Movement physics (Day 2).

Design decisions:
- Players are circles with position, velocity and acceleration, all as (x, y) vectors.
- Every player has the same top speed and acceleration limit (identical players).
- Players collide and can't overlap. Collisions are what make screens work.
- Offensive players curve around people in their path (a reflex, not learned):
  1.5 ft clearance from defenders, 0.5 ft from teammates. Defenders don't.
- A "set" player (slower than SET_SPEED) can't be pushed: screeners hold their
  ground, and a planted defender stops a drive, like taking a charge.
  Two moving players, or two set players, split the push evenly.
- Defenders react after a pause: every REACTION_TICKS they look at the court
  as it is now and pick a new target. In between, they follow their last decision.
- The ball (next module) gets its speed all at once at release, then flies
  at constant velocity, so it needs no acceleration limit.

- Movement polish (Day 4): defenders face their man, so sliding sideways
  (70%) and backpedaling (60%) are slower than running forward; braking is
  stronger than accelerating (30 vs 20 ft/s^2); a dribbler tops out at 85%.

CONCEPT: Euler integration. Each tick of length dt:
    velocity += acceleration * dt
    position += velocity * dt
"""

from __future__ import annotations

import numpy as np

from state import (COURT_WIDTH, HALF_COURT_LENGTH, HOOP, TICK_SECONDS, GameState, Held, Loose,
                   PlayerState, Team, ball_position, guarded_man)

# ---------------------------------------------------------------------------
# Tunable numbers. Grouped here so experiments can change them in one place
# (they'll move into a config file on Dec 23).
# ---------------------------------------------------------------------------
# Calibrated (movement polish) so the combine drills match real NBA numbers:
# 3/4-court sprint 3.3 s (combine: 3.3 +/- 0.1 s for drafted players) and
# lane agility 11.1 s (combine: most players 11.0-11.5 s). These are
# max-effort limits; in games players are usually well below them.
MAX_SPEED = 26.0          # ft/s (~17.7 mph)
MAX_ACCEL = 28.0          # ft/s^2: about 0.9 s to reach full speed
MAX_DECEL = 42.0          # ft/s^2: players stop and plant harder than they speed up (1.5x)
DRIBBLE_SPEED_FACTOR = 0.85   # a ball handler is slower than the same player without the ball
# Direction-dependent speed for defenders, relative to the way they FACE:
# full speed running forward, slower sliding sideways, slowest backpedaling.
# Rough starting numbers, to be measured from real tracking data later.
LATERAL_SPEED_FACTOR = 0.70
BACKPEDAL_SPEED_FACTOR = 0.60
TURN_AND_RUN_DISTANCE = 6.0   # ft: a defender this far from his spot turns and sprints instead
MIRROR_GAIN = 4.0         # 1/s: a mirroring defender closes 4 ft/s per ft he's off his spot
ARRIVE_MARGIN = 0.8       # arrive a bit under the max-braking speed, so players stop cleanly
PLAYER_RADIUS = 1.0       # ft: body size, used for collisions
LOOKAHEAD_SECONDS = 0.5   # avoidance: how far ahead (in travel time) offense checks for people
LOOKAHEAD_MIN = 5.0       # ft: but always at least this far, so a player starting a cut
                          # right next to a defender still sees him
AVOID_CLEARANCE_DEFENDER = 1.5   # ft of space offense tries to leave around defenders
AVOID_CLEARANCE_TEAMMATE = 0.5   # ft around teammates: tight enough to rub off a screen
SET_SPEED = 2.0           # ft/s: slower than this counts as "set" and can't be pushed
# "Close enough" zone (Day 6): a defender within PLANT_ENTER of his spot, whose
# man is barely moving, plants and stands still; he moves again once the spot is
# more than PLANT_RELEASE away or his man moves. Hysteresis, like contacts and
# switches. Without it defenders crept at 0.3-3 ft/s 45% of the time (slide-y).
PLANT_ENTER = 0.5         # ft
PLANT_RELEASE = 1.0       # ft
PLANT_MAN_SPEED = 1.0     # ft/s: his man must be slower than this
REACH = 3.0              # ft: catching/steal reach (used by the ball module)
REACTION_TICKS = 2        # 0.2 s: the AVERAGE time between a defender's reads of the court
# Day 6: each read's wait is random (0.1 / 0.2 / 0.3 s, mean 0.2 s), drawn from
# the game's RNG so runs stay reproducible. Real reactions vary read to read;
# without this, a drive is a deterministic race and every outcome flips at once
# when a parameter moves (a cliff), so rates can't be calibrated.
REACTION_CHOICES = (1, 2, 3)          # ticks
REACTION_WEIGHTS = (0.25, 0.5, 0.25)
GUARD_DISTANCE = 4.0      # ft: how far a defender stays off their player, toward the hoop


def clamp_length(v: np.ndarray, max_len: float) -> np.ndarray:
    """Shorten a vector to max_len if it's longer, keeping its direction."""
    length = np.linalg.norm(v)
    if length > max_len:
        return v / length * max_len
    return v


def avoidance_velocity(p: PlayerState, players: list[PlayerState],
                       ball_pos: np.ndarray | None = None) -> np.ndarray:
    """
    CONCEPT: obstacle avoidance (Craig Reynolds), the offense's built-in reflex.
    1. Look ahead along the direction of travel, LOOKAHEAD_SECONDS of travel
       (about 11 ft at a sprint), but never less than LOOKAHEAD_MIN (5 ft):
       a slow player just starting a cut still needs to see a defender
       standing right in front of him.
    2. Find the nearest player inside that corridor. The corridor is wide enough
       for two bodies plus a clearance: 1.5 ft for defenders, only 0.5 ft for
       teammates, so cutters still run tight off their screeners.
    3. Return a sideways velocity away from them, stronger the closer they are.
    Defenders don't do this (Day 2/3 decision): they push straight at their
    spot and get caught on screens, UNLESS their scheme tells them how to get
    around one (Day 4): cut_side "over" (go around the screener on the side away
    from the hoop, staying attached) or "under" (go around on the hoop side,
    giving up space). Defenders always steer around their own teammates.
    """
    defender_route = p.team is Team.DEFENSE and p.cut_side in ("over", "under")
    speed = np.linalg.norm(p.vel)
    if speed < 0.5:
        return np.zeros(2)                 # standing still: nothing to avoid
    heading = p.vel / speed
    lookahead = max(speed * LOOKAHEAD_SECONDS, LOOKAHEAD_MIN)

    nearest, nearest_ahead, nearest_side = None, np.inf, 0.0
    for o in players:
        if o is p:
            continue
        # Defenders steer around their own teammates (so they don't screen each
        # other), but around offensive players only when their scheme gives
        # them a route over/under a screen. Otherwise screens couldn't work.
        if p.team is Team.DEFENSE and o.team is Team.OFFENSE and not defender_route:
            continue
        rel = o.pos - p.pos
        ahead = float(np.dot(rel, heading))                      # distance along my path
        side = float(heading[0] * rel[1] - heading[1] * rel[0])  # cross product: + left, - right
        clearance = AVOID_CLEARANCE_TEAMMATE if o.team is p.team else AVOID_CLEARANCE_DEFENDER
        half_width = 2 * PLAYER_RADIUS + clearance
        # Don't avoid someone you're arriving AT (a screener walking up to the
        # defender he's screening): only people clearly before the target count.
        if p.target is not None and ahead >= np.linalg.norm(p.target - p.pos) - PLAYER_RADIUS:
            continue
        if 0 < ahead < lookahead and abs(side) < half_width and ahead < nearest_ahead:
            nearest, nearest_ahead, nearest_side = o, ahead, side
    if nearest is None:
        return np.zeros(2)

    # Steer away from the side the obstacle is on. Dead ahead: pick left,
    # so the result stays deterministic.
    away = -1.0 if nearest_side > 0 else 1.0
    # A play can override the side: "inside" goes around on the ball side,
    # "outside" on the far side. (Only for defenders in the way; teammates
    # are always passed on whichever side is clearer.)
    # (Not when this player has the ball himself: then there's no "ball side".)
    if (p.cut_side and ball_pos is not None and nearest.team is Team.DEFENSE
            and np.linalg.norm(ball_pos - p.pos) > 1e-6):
        rel_ball = ball_pos - p.pos
        ball_side = 1.0 if heading[0] * rel_ball[1] - heading[1] * rel_ball[0] > 0 else -1.0
        away = ball_side if p.cut_side == "inside" else -ball_side
    if defender_route and nearest.team is Team.OFFENSE:
        rel_hoop = HOOP - p.pos
        hoop_side = 1.0 if heading[0] * rel_hoop[1] - heading[1] * rel_hoop[0] > 0 else -1.0
        away = -hoop_side if p.cut_side == "over" else hoop_side
    perpendicular = np.array([-heading[1], heading[0]]) * away
    urgency = 1.0 - nearest_ahead / lookahead          # 0 = far away, 1 = about to touch
    return perpendicular * MAX_SPEED * urgency


def steering_acceleration(p: PlayerState, players: list[PlayerState] | None = None,
                          ball_pos: np.ndarray | None = None) -> np.ndarray:
    """
    CONCEPT: steering (Craig Reynolds).
    1. Desired velocity: point at the target at top speed, slowing down
       in time to stop at it (v^2 = 2*a*d) so the player doesn't overshoot.
       Offensive players add a sideways avoidance velocity (above).
    2. Steering = desired velocity - current velocity (the correction needed).
    3. Turn that correction into an acceleration, capped at MAX_ACCEL,
       so turns and stops take time. Avoidance shares the same cap, so
       players curve around people instead of jumping sideways.
    """
    if p.target is None:
        desired = np.zeros(2)                         # no target: try to stop
    else:
        to_target = p.target - p.pos
        dist = np.linalg.norm(to_target)
        if dist < 1e-6:
            desired = np.zeros(2)
        else:
            # "Arrive": never go faster than you can stop in the distance left.
            # From v^2 = 2*a*d, the fastest speed that can still stop in time is
            # sqrt(2 * MAX_ACCEL * dist). (A fixed slow-down radius made fast
            # players overshoot: from 22 ft/s you need ~12 ft to stop.)
            speed = min(MAX_SPEED, ARRIVE_MARGIN * np.sqrt(2 * MAX_DECEL * dist))
            # ...and never faster than covers the remaining distance in ONE tick.
            # Without this, a player 0.07 ft from his spot moves 0.14 ft per tick,
            # overshoots, turns around, overshoots again: he vibrates in place.
            speed = min(speed, dist / TICK_SECONDS)
            desired = to_target / dist * speed
    if p.match_vel is not None and p.target is not None:
        # CONCEPT: feed-forward plus a gentle correction. A mirroring defender
        # moves WITH his man (copying his predicted velocity) plus a correction
        # proportional to how far he is from his spot. At the right spot the
        # correction is zero and he simply mirrors. (Using the full "arrive"
        # speed here on top of the copied velocity made defenders overshoot.)
        correction = clamp_length(MIRROR_GAIN * (p.target - p.pos), MAX_SPEED)
        desired = clamp_length(p.match_vel + correction, MAX_SPEED)
    if players is not None and p.target is not None:
        desired = clamp_length(desired + avoidance_velocity(p, players, ball_pos), MAX_SPEED)
    # The acceleration that would fix the velocity in one tick, then capped.
    needed = (desired - p.vel) / TICK_SECONDS
    # Braking (the part of the correction that slows him down along his
    # direction of travel) gets the stronger MAX_DECEL; everything else
    # (speeding up, turning) is limited to MAX_ACCEL.
    speed = np.linalg.norm(p.vel)
    if speed > 1e-6:
        heading = p.vel / speed
        along = float(np.dot(needed, heading))
        if along < 0:
            brake = heading * along
            return clamp_length(brake, MAX_DECEL) + clamp_length(needed - brake, MAX_ACCEL)
    return clamp_length(needed, MAX_ACCEL)


def direction_factor(p: PlayerState, vel: np.ndarray) -> float:
    """
    How much of his top speed a player can use moving in direction `vel`,
    given the way he's facing: 1.0 forward, 0.7 sideways, 0.6 backpedaling,
    blended smoothly in between.
    """
    if p.facing is None:
        return 1.0
    speed = np.linalg.norm(vel)
    if speed < 1e-6:
        return 1.0
    c = float(np.dot(vel / speed, p.facing))            # 1 forward, 0 sideways, -1 backward
    if c >= 0:
        return LATERAL_SPEED_FACTOR + (1 - LATERAL_SPEED_FACTOR) * c
    return LATERAL_SPEED_FACTOR + (LATERAL_SPEED_FACTOR - BACKPEDAL_SPEED_FACTOR) * c


def integrate(p: PlayerState, players: list[PlayerState] | None = None,
              ball_pos: np.ndarray | None = None, top_speed: float | None = None) -> None:
    """Euler integration for one player, one tick. Pass `players` to turn on avoidance."""
    top_speed = MAX_SPEED if top_speed is None else top_speed
    acc = steering_acceleration(p, players, ball_pos)
    vel = p.vel + acc * TICK_SECONDS
    p.vel = clamp_length(vel, top_speed * direction_factor(p, vel))
    p.pos = p.pos + p.vel * TICK_SECONDS


def update_facing(state: GameState) -> None:
    """
    Offense faces the way it's running (so it always moves at full speed).
    A defender in his stance faces the man he's guarding, so moving sideways
    or backward is slower. If he's far from his spot, or sprinting to help or
    close out, he turns and runs (faces where he's going).
    """
    for p in state.players:
        speed = np.linalg.norm(p.vel)
        running = p.vel / speed if speed > 0.5 else p.facing
        if p.team is Team.OFFENSE:
            p.facing = running
            shooting = state.shot is not None and state.shot.shooter == p.player_id
            if shooting or p.reset_to is not None:
                # A shooter squares up to the rim; a ball handler backing out to
                # reset keeps facing the rim too (a retreat dribble), instead of
                # turning his back on his defender (Day 6).
                to_hoop = HOOP - p.pos
                p.facing = to_hoop / max(float(np.linalg.norm(to_hoop)), 1e-9)
            continue
        far = p.target is not None and np.linalg.norm(p.target - p.pos) > TURN_AND_RUN_DISTANCE
        if p.match_vel is None or far:
            to_target = None if p.target is None else p.target - p.pos
            if to_target is not None and np.linalg.norm(to_target) > 0.5:
                p.facing = to_target / np.linalg.norm(to_target)
            else:
                p.facing = running
        else:
            man = guarded_man(state, p)
            d = man.pos - p.pos
            p.facing = d / np.linalg.norm(d) if np.linalg.norm(d) > 1e-6 else p.facing


def is_set(p: PlayerState) -> bool:
    """A player who is nearly stopped is 'set': a screener, or a planted defender."""
    return np.linalg.norm(p.vel) < SET_SPEED


def inverse_mass(p: PlayerState) -> float:
    """
    CONCEPT: mass in collisions. Each body is pushed in proportion to
    1 / mass. A set player has infinite mass (1/mass = 0), so they don't
    move and the other player takes the whole push. Moving players have
    equal mass, so they split it.
    """
    return 0.0 if is_set(p) else 1.0


def resolve_collisions(players: list[PlayerState]) -> None:
    """
    Players can't overlap. For every overlapping pair:
    1. Push them apart along the line between their centers. Each one's share
       of the push is proportional to its inverse mass, so a set player
       (screener or planted defender) doesn't move at all.
    2. Cancel the part of their velocity heading into each other, shared
       the same way (so they don't keep pushing on the next tick).

    CONCEPT: this checks every pair, so the work grows with n^2.
    6 players = 15 pairs, trivial. 100,000 agents = ~5 billion pairs per tick.
    At that scale you'd use a grid and only check nearby cells (spatial hashing).
    """
    min_dist = 2 * PLAYER_RADIUS
    for i in range(len(players)):
        for j in range(i + 1, len(players)):
            a, b = players[i], players[j]
            delta = b.pos - a.pos
            dist = np.linalg.norm(delta)
            if dist >= min_dist:
                continue
            # Direction from a to b. If they're exactly on top of each other,
            # pick a fixed direction so the result stays deterministic.
            normal = delta / dist if dist > 1e-9 else np.array([1.0, 0.0])
            overlap = min_dist - dist

            wa, wb = inverse_mass(a), inverse_mass(b)
            if wa + wb == 0:          # both set: neither is "heavier", so split evenly
                wa = wb = 1.0
            share_a, share_b = wa / (wa + wb), wb / (wa + wb)

            a.pos = a.pos - normal * overlap * share_a
            b.pos = b.pos + normal * overlap * share_b
            # Relative speed along the normal; negative means approaching.
            approach = np.dot(b.vel - a.vel, normal)
            if approach < 0:
                a.vel = a.vel + normal * approach * share_a
                b.vel = b.vel - normal * approach * share_b


def keep_in_bounds(p: PlayerState) -> None:
    """Players stay on the half court. Hitting a line stops motion into it."""
    lo = np.array([PLAYER_RADIUS, PLAYER_RADIUS])
    hi = np.array([COURT_WIDTH - PLAYER_RADIUS, HALF_COURT_LENGTH - PLAYER_RADIUS])
    clamped = np.clip(p.pos, lo, hi)
    hit = clamped != p.pos
    p.vel = np.where(hit, 0.0, p.vel)
    p.pos = clamped


def guard_spot(offensive_player: PlayerState) -> np.ndarray:
    """A spot between the player and the hoop, GUARD_DISTANCE off the player."""
    to_hoop = HOOP - offensive_player.pos
    dist = np.linalg.norm(to_hoop)
    if dist < 1e-6:
        return offensive_player.pos.copy()
    return offensive_player.pos + to_hoop / dist * min(GUARD_DISTANCE, dist)


def default_defender_target(state: GameState, p: PlayerState) -> np.ndarray:
    """The simplest rule: stand at the guard spot of your assigned player (no mirroring)."""
    p.match_vel = None
    return guard_spot(state.players[state.defense.assignments[p.player_id]])


def update_defender_targets(state: GameState, choose_target=None) -> None:
    """
    The reaction pause. Each defender counts down; at zero they read the court
    as it is NOW, pick a new target, and restart the countdown. Between
    decisions they keep heading toward the old target, so a sudden cut
    isn't answered until their next decision.
    choose_target(state, defender) decides WHERE to go; the defensive schemes
    (defense.py) pass their own. Default: the plain guard spot.
    """
    choose_target = choose_target or default_defender_target
    if isinstance(state.ball, Loose):
        return   # during a loose ball, ball.py decides where everyone goes
    for p in state.players:
        if p.team is not Team.DEFENSE:
            continue
        if p.decision_timer > 0:
            p.decision_timer -= 1
            if p.match_vel is not None and p.target is not None:
                # Between decisions, a defender keeps the DIRECTION he last saw, but
                # reads his man's SPEED along it every tick: a man slowing down or
                # stopping is easy to see; a change of direction (a cut) still has
                # to wait for the next decision.
                man = guarded_man(state, p)
                if p.match_dir is not None:
                    p.match_vel = p.match_dir * max(0.0, float(np.dot(man.vel, p.match_dir)))
                p.target = p.target + p.match_vel * TICK_SECONDS   # his spot moves with his man
            continue
        p.target = choose_target(state, p)
        # The countdown runs on the ticks BETWEEN reads, so a draw of n ticks
        # means waiting n - 1 more ticks. (Setting it to n was an off-by-one
        # from Day 3: reads really came every 0.3 s on average, not 0.2.)
        p.decision_timer = next_reaction(state) - 1
        p.last_decision_tick = state.tick


def next_reaction(state: GameState) -> int:
    """How many ticks until this defender's next read (random, mean REACTION_TICKS)."""
    return int(state.rng.choice(REACTION_CHOICES, p=REACTION_WEIGHTS))


def stagger_reactions(state: GameState) -> None:
    """Start defenders at different points in their countdown, so they don't all react on the same tick."""
    defenders = [p for p in state.players if p.team is Team.DEFENSE]
    for k, p in enumerate(defenders):
        p.decision_timer = k % (REACTION_TICKS + 1)


def update_planted(state: GameState) -> None:
    """The close-enough zone for defenders (see PLANT_ENTER / PLANT_RELEASE)."""
    if isinstance(state.ball, Loose):
        for p in state.players:
            p.planted = False
        return
    for p in state.players:
        if p.team is not Team.DEFENSE or p.target is None:
            p.planted = False
            continue
        man = guarded_man(state, p)
        man_speed = float(np.linalg.norm(man.vel)) if man is not None else 0.0
        off_spot = float(np.linalg.norm(p.target - p.pos))
        if p.planted:
            if off_spot > PLANT_RELEASE or man_speed >= PLANT_MAN_SPEED:
                p.planted = False
        elif off_spot < PLANT_ENTER and man_speed < PLANT_MAN_SPEED:
            p.planted = True


def physics_tick(state: GameState, collisions: bool = True, choose_target=None) -> None:
    """Advance every player by one tick. Offense targets are set elsewhere (plays, Day 4)."""
    update_defender_targets(state, choose_target)
    update_facing(state)
    holder = state.ball.holder if isinstance(state.ball, Held) else None
    update_planted(state)
    for p in state.players:
        top = MAX_SPEED * (DRIBBLE_SPEED_FACTOR if p.player_id == holder else 1.0)
        if p.planted:
            target, match = p.target, p.match_vel           # stand still this tick...
            p.target, p.match_vel = p.pos.copy(), None
            integrate(p, state.players, ball_position(state), top_speed=top)
            p.target, p.match_vel = target, match           # ...but keep his real spot
        else:
            integrate(p, state.players, ball_position(state), top_speed=top)
    if collisions:
        resolve_collisions(state.players)
    for p in state.players:
        keep_in_bounds(p)
    state.tick += 1
    state.shot_clock = round(state.shot_clock - TICK_SECONDS, 6)   # round: avoid 0.1 float drift
