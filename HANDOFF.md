# HANDOFF: rl-basketball (compressed context for an LLM)

## Who / why
User: traditional SWE student prepping for Helm (visithelm.com, SF seed startup, agentic "flight simulator for strategic decisions") SWE-intern system-design interviews, early Jan 2027. Topics: inference, RL environments, pre/post-training, ML eng architecture, physical applications. Learning vehicle: 5v5 NBA-dimension basketball sim -> future RL env. Long-term (post-interview): ingest SportVU tracking data, predict plays.

## Working rules (follow strictly)
- Design together; YOU write code. Teach each concept first (short explanation + references), ask ONE question at a time, give a recommendation, push back when warranted.
- NO code before the user agrees to the design. If tests reveal a flaw in an agreed design, stop, show evidence + proposed fix, ask.
- User makes decisions, reads all code. Don't over-plan; planning is part of the practice.
- NEVER commit. Validate against the repo; deliver a zip of only changed/new files, tested on a clean checkout. User commits.
- Every new drill gets a GIF. Check GIFs visually (contact sheets). Plain-language explanations.
- Priority: reliable movement/dribbling/physics before learning; plays should come from training later.

## Repo
github.com/byeoh100/rl-basketball, flat layout (all .py in root). main @ db492f6 (Day 5). Day 6 work NOT committed: zip of 37 files, 64 tests pass. Commits so far: state, movement/collisions, ball physics, shooting, physics fixes, drills (d478f28), hands (db492f6).

## Files
state.py (constants, PlayerState, Ball = Held|Pass|Loose, GameState w/ RNG, hands geometry, backboard, has_beaten) | physics.py (steering, avoidance, integrate, facing, collisions, random reaction, close-enough zone) | ball.py (passes, catches, deflect/intercept hazard, loose balls, steals, dribble reflex, start_crossover) | shot.py (logistic model, release, contest, shot_value_now) | defense.py (3 schemes, help/rotation, screens) | moves.py (SKILLS: drive line, counter, contained, reset) | decisions.py (PLACEHOLDER decision rules) | plays.py (5-out, 7 plays as state machines, attack(), play_possession(record)) | sim.py (tick order) | render.py (poses, arms, feet, backboard, shot-flight anim) | drills.py (+NBA benchmarks) | drill_gifs.py | scenario_gifs.py | demo_plays.py (play x scheme EP matrix) | test_{physics,ball,shot,plays,drills,moves}.py.
Tick: hold_shooter, defense_tick, meet_the_pass, set_loose_ball_chasers, physics_tick, update_dribble, ball_tick, clear_drives, shot_tick (run_play/attack before each tick).

## Model (key numbers)
- Court 50x47 ft, hoop (25,5.25), arc 23.75 (corners 22), tick 0.1 s, shot clock 24. Backboard y=4, x 22-28; behind-board zone y<4, |x-25|<=4.
- Speed 26, accel 28, decel 42 ft/s^2 (combine: sprint 3.3 s, agility 11.1 s). Dribble 0.85x, lateral 0.70x, backpedal 0.60x (top-speed caps only). Arrive v=min(max, 0.8*sqrt(2*decel*d), d/tick). Inverse-mass collisions; set (<2 ft/s) immovable.
- Defender reads: random 1/2/3 ticks (p .25/.5/.25). Between reads: extrapolate man's speed along prior direction. Mirroring: v = man_v + 4*err. Close-enough zone: plant <0.5 ft from spot if man <1 ft/s; release >1 ft or man moves.
- Hands: shoulders +-0.9 ft, reach 2.5. Dribble ball 1.2 side, 0.4 front. Steal rate 3.5*(1-reach/2.5)^2 /s from nearest shoulder; none during shots. Reflex: ball away from defender; 0.3 s crossover (exposed) when defender >1 ft on ball side; 0.5 s pause after.
- Passes 40 ft/s from hand, lead receiver; in-reach hazard 8/s (25% INT / 75% deflect) after defender reacted; contested catch by hands.
- Shot logit: 0.095 - 0.184 ln d + 0.786[d<=4] - 0.08 max(0,6-gap) - 0.02 speed - 3.0[behind board]. Release: layup 0, set 0.5, pull-up 1.0 s. Contest = body distance. Record expected points.
- Defense: tight man on-ball 4.45 ft (calibrated), sagging 5 ft (help, under screens), switch 4 ft. Help when driver has_beaten his man within 10 ft.
- Moves: 45 deg fixed driving line (carrot 12 ft); has_beaten = driver >=2 ft closer to rim; turn corner latched; cut off = defender <3 ft ahead, <2 ft from line; contained = stalled 0.5 s / within 3 ft of sideline-baseline or heading behind board / 1.5 s; reset = back out 5 ft toward arc (<=30 ft, never toward baseline), face rim.
- Placeholders (decisions.py): drive open side (defender shading >0.3 ft) else ball hand; counter when cut off, once; contained: pull-up if EV>=0.85 else pass to most open w/ open lane (play -> broke_down) else reset; pass lane open iff no defender shoulder within 2.5 ft of pass path and receiver space >=3 ft; forced shot at 1.5 s; improvised if >6 ft open at layup (front of board) or 3.

## Current results
Sprint 3.3 s, agility 11.1. C&S 35.4% (NBA 37.4), pull-up 29.7% (33.3). Drive-line drill vs set defender: past 42% (target ~35), stripped 5%. Counters hurt (0-8% past). Contained: 100% reset. Behind-board shots 0/43. Matrix EP (tight/sag/switch): PnR ~0.81/1.04/0.6; pop 0.78-0.93/1.04/0.6; give-go 0.55/1.05/0.79; iso 0.44/1.09/0.68. Outcomes: made 34%, missed 54%, steal 7%, INT 4%. Iso PPP held-out ~0.86 vs NBA ~0.92 (at calibration).

## Open issues / next
1. NEXT: stage 2 = hesitation (defender relaxes when man slows -> slower next read). Stage 3 = fakes (defender reads intent cue -> wrong-way momentum).
2. Iso vs tight low (0.44): contained drivers reset repeatedly; no open lanes, no pull-up >=0.85. Option: lower pull-up bar.
3. Sag-man iso always kicks out (can't benchmark). Drives pass 89% (NBA ~47%). Shooting 2-4 pts low (wait for fitting shot model to data). Jagged over-screen route. Closeout decision ignores closing speed.
Roadmap: env wrapper (reset/step/obs/reward) -> bandit play-caller -> policy net + REINFORCE -> imitation (SFT analog) -> RL fine-tune -> batched sim (inference) -> configs/logging/eval -> fit shot model to NBA data -> surrogate + Generative Agents paper -> README -> mocks. V2: learning defense/self-play; hand decision points to the learner.

## Lessons to keep
Hysteresis for anything that flip-flops. Calibrate one knob to one target, validate on a held-out benchmark; watch confounding, identifiability, cliffs (deterministic sims need variation), metric-definition mismatches. Fixing bugs can invalidate calibration. Speed caps don't bind in short moves; accel/reaction do. Skills vs decisions; keep placeholders plain. GIFs catch bugs numbers miss.
