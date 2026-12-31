# HANDOFF: rl-basketball (compressed context for an LLM)

## Who / why
User: traditional SWE student prepping for Helm (visithelm.com, SF seed startup, agentic "flight simulator for strategic decisions") SWE-intern system-design interviews, early Jan 2027. Topics: inference, RL environments, pre/post-training, ML eng architecture, physical applications. Learning vehicle: 5v5 NBA-dimension basketball sim. Long-term (post-interview): ingest SportVU tracking data, predict plays.

## Working rules (follow strictly)
- Design together; YOU write code. Teach each concept first (short explanation + references), ask ONE question at a time, give a recommendation, push back when warranted.
- NO code before the user agrees to the design. If tests reveal a flaw in an agreed design, stop, show evidence + proposed fix, ask.
- User makes decisions, reads all code. Don't over-plan; planning is part of the practice.
- NEVER commit. Validate against the repo; deliver a zip of only changed/new files, tested on a clean checkout. User commits.
- Every new drill gets a GIF. Check GIFs visually (contact sheets). Plain-language explanations. Report uncertainty (95% ranges).

## Status (Dec 27)
Repo github.com/byeoh100/rl-basketball, flat layout. main @ db492f6 (Day 5, hands). NOT committed: Day 6 (dribble moves, calibration, backboard, contained instinct, shot animation, feet) + fixes for 6 serious bugs from an outside audit. 70 tests pass.
PIVOT (Dec 26): physics frozen (hesitation/fakes deferred). Remaining time = interview topics via the "play-calling coach" project (below).

## Files
state.py (constants, PlayerState, Ball = Held|Pass|Loose, GameState w/ RNG, hands, backboard, has_beaten, guarded_man) | physics.py (steering, avoidance, integrate, facing, collisions, random reaction, close-enough zone) | ball.py (passes, catches, deflect/intercept hazard, loose balls, steals, dribble reflex, start_crossover) | shot.py (logistic model, release, contest, shot_value_now) | defense.py (3 schemes, help/rotation, screens) | moves.py (SKILLS: drive line, counter, contained, reset) | decisions.py (PLACEHOLDER decision rules) | plays.py (5-out, 7 plays as state machines, attack(), play_possession(record)) | sim.py | render.py (poses, arms, feet, backboard, shot-flight anim) | drills.py (+NBA benchmarks) | drill_gifs.py | scenario_gifs.py | demo_plays.py | test_{physics,ball,shot,plays,drills,moves}.py.
Tick: hold_shooter, defense_tick, meet_the_pass, set_loose_ball_chasers, physics_tick, update_dribble, ball_tick, clear_drives, shot_tick (run_play/attack before each tick). play_possession(play, seed, scheme) runs a full possession (~25 ms, ~40/s/core, 2 cores).

## Model (key numbers)
- Court 50x47 ft, hoop (25,5.25), arc 23.75 (corners 22), tick 0.1 s, shot clock 24. Backboard y=4, x 22-28; behind-board zone y<4, |x-25|<=4 (shot logit -3.0; no layups from there).
- Speed 26, accel 28, decel 42 ft/s^2 (combine: sprint 3.3 s, agility 11.1 s). Dribble 0.85x, lateral 0.70x, backpedal 0.60x (top-speed caps only). Arrive v=min(max, 0.8*sqrt(2*decel*d), d/tick). Inverse-mass collisions; set (<2 ft/s) immovable.
- Defender reads: random 1/2/3 ticks (p .25/.5/.25, mean 0.2 s); timer = draw-1 (off-by-one fixed Dec 26; mean had really been 0.3 s since Day 3). Between reads: extrapolate man's speed along prior direction. Mirroring v = man_v + 4*err. Close-enough zone: plant <0.5 ft from spot if man <1 ft/s; release >1 ft or man moves. guarded_man(state, d) = who d guards (rotator -> helper's man), used everywhere.
- Hands: shoulders +-0.9 ft, reach 2.5. Dribble ball 1.2 side, 0.4 front. Steal rate 3.5*(1-reach/2.5)^2 /s from nearest shoulder; none during shots. Reflex: ball away from defender; 0.3 s crossover (exposed) when defender >1 ft on ball side; 0.5 s pause after.
- Passes 40 ft/s, leave from AND aimed from the hand, lead receiver; in-reach hazard 8/s (25% INT / 75% deflect) after defender reacted; contested catch by hands.
- Shot logit: 0.095 - 0.184 ln d + 0.786[d<=4] - 0.08 max(0,6-gap) - 0.02 speed - 3.0[behind board]. Release: layup 0, set 0.5, pull-up 1.0 s. Contest = body distance. Record expected points.
- Defense: tight man on-ball 3.0 ft (recalibrated after timer fix: 32% get-past, 95% CI 28-36; the earlier 4.45 had masked the bug), sagging 5 ft (help, under screens), switch 4 ft. Help when driver has_beaten his man within 10 ft.
- Moves: fixed 45 deg driving line (carrot 12 ft); has_beaten = driver >=2 ft closer to rim; turn corner latched; cut off = defender <3 ft ahead, <2 ft from line; counter restarts drive clocks, contained check waits for crossover; contained = stalled 0.5 s / within 3 ft of sideline-baseline or heading behind board / 1.5 s; reset = back out 5 ft toward arc on his own side (<=30 ft), face rim.
- Placeholders (decisions.py): drive open side (defender shading >0.3 ft) else ball hand; counter when cut off, once; contained: pull-up if EV>=0.85 else pass to most open w/ open lane (play -> broke_down) else reset; pass lane open iff no defender shoulder in front of the release within 2.5 ft of the hand-to-aim path and receiver space >=3 ft; forced shot at 1.5 s; improvised if >6 ft open at layup (front of board) or 3.

## Current results (after audit fixes)
Sprint 3.3 s, agility 11.1. C&S 33.5% (NBA 37.4), pull-up 27.3% (33.3). Drive-line drill: past 35%, stripped 15%. Contained: reset 89%. Behind-board shots 0/49. Matrix EP (150/cell, tight/sag/switch): PnR/pop ~0.87-0.89 / 1.05 / ~0.6; give-go 0.69 / 1.05 / 0.93; iso 0.54 / 1.09 / 1.02. Many cells +/-0.00 (identical starts -> identical shots). Outcomes: missed 62%, made 32%, steal 5%, INT 1%. Held-out iso (driver finishes) vs tight: 0.56 PPP (NBA ~0.92), 48% turnovers (68/70 strips during reflex crossovers).

## Coach step 1 DONE (Dec 27)
coach_env.py: CoachEnv(gym.Env), Discrete(7) plays, obs Box(4) = [on_ball_cushion, off_ball_gap, off_ball_sag (off man-rim line), help_depth (help-side defender to rim)], raw ft. Variation stored in DefenseState (on_ball_distance, cushion, max_sag; None = scheme default): jitter 1.5 ft, cushion +-0.75, off-ball +-1.0, sag +-0.3 -> scheme 91% identifiable by kNN (first try +-0.15 sag gave 100%). Reward = expected points; terminated always, truncated never; info has scheme (eval only). plays.set_up_possession/call_play split (old seeds identical, checksum verified). 77 tests.
VALUE CHECK (coach_value_check.py, 1,200 starts x 7 plays, common random numbers, 400 held out): best single play 0.859; scheme-name oracle +0.026+-0.029; kNN on clues +0.064+-0.030 -> real signal, env kept as is. Clues beat the privileged label (within tight man, cushion flips best play). Fixed: pass attempts while handler mid-shot (finish/give/go phases). 2-core rollouts ~74 poss/s. 78 tests.

## Coach step 2 DONE (Dec 29)
Profile: np.linalg.norm on 2-vectors = 41% of time -> state.vlen (math.hypot) in sim code: 26.4 -> 38.1 poss/s. Determinism: last-bit differences flipped 3% of possessions, stats unchanged (+0.000+-0.002) -> new baseline accepted (calibration still 32%). rollout_bench.py: serial 36/s, SyncVectorEnv 36/s, AsyncVectorEnv 2 procs 65/s (1.8x), 4 procs 66/s; SAME_STEP autoreset (one-step episodes). batching_experiment.py/batching_curve.png: policy net plateaus ~batch 128 at 1.7M decisions/s (23x); batched hypot ~512 at 139M/s (130x norm loop). Policy ~25,000x faster than sim -> sim is the bottleneck (reverse at Helm). 81 tests.

## Coach step 3 DONE (Dec 30)
surrogate.py (PyTorch): clues(standardized)+one-hot play -> 64-64 MLP -> softmax(two/three/turnover) + sigmoid make chance (2/3); EP derived. Make chance trained on make_chance at release (soft BCE), type on outcome (CE). PossessionResult now has shot_value, make_chance. 2,000 starts x 7 plays, split by start 60/20/20, early stop. Test: RMSE 0.296 (mean baseline 0.328), calibration error ~2 pts, surrogate coach +0.059+-0.034 over best single play, 0.53 us/prediction batched vs ~8 ms/possession. Gradient check by hand = autograd. 85 tests. torch from PyPI (CPU index blocked).

## Coach step 4 DONE (Dec 30)
imitation.py: rulebook expert (sag>3.5 or cushion>4.5 -> pick and pop left; cushion<3.5 -> give and go inside; else isolation), from coaching sources, not from results. Student policy 4-64-64-7, CE + label smoothing 0.2 (82% on expert's play; entropy 0.79 vs 0.02 plain; was 0.1 before step 5). 99.8% agreement, same points as expert (0.809). Expert < always pick and roll left (0.878): backdoor vs tight man turns over 38% (our tight man doesn't overplay the lane). Surrogate coach 0.939. Step 5 starts RL from imitation_policy.pt. 89 tests.

## Coach step 5 DONE (Dec 30)
rl.py: GRPO-style REINFORCE from imitation_policy.pt: groups of 8 sampled plays per start, same seed, distinct plays simulated once, adv = r - group mean (no std), + beta*KL(pi||imitation), no clipping, real-sim reward, 20k possessions/run. Held-out (eval_table.npz): student 0.819; beta 0 0.918 (KL 2.77; dropped backdoor vs tight man, isolation vs sagging); beta 0.05 0.862; beta 0.5 0.823. Surrogate coach 0.939, always PnR left 0.878. 94 tests.

## Coach step 6 parts 1,2,4 DONE (Dec 30)
robustness.py. RLConfig + runs/*.json logs (git version). beta 0 x5 seeds: 0.918-0.922 (seed 0 reproduced exactly). Unseen "hybrid" defense (scheme 3, never drawn in training). Noisier world (2x spreads): RL beta 0 0.836 = fixed play; surrogate coach 0.900. Hybrid: RL beta 0 worst 0.791 (isolation 93%), beta 0.05 0.841, rulebook 0.847. The KL anchor bought robustness. Part 3 (domain randomization) next. 98 tests.

## Coach step 6 part 3 DONE (Dec 31)
domain_randomization.py: RL on mix-and-match defenses (CoachEnv(randomize_defense=True); every defense setting drawn independently). beta 0: training world 0.919 (no cost), noisier 0.838 (no gain: noisier world reaches outside the ranges), hybrid 0.793 -> 0.878 (covered, best coach there). 100 tests. Step 6 complete; next: Jan 4 discussions (LLM agents at scale, chaining simulators), then mocks.

## Explorer + README DONE (Dec 31)
explorer/ (index.html + coach_explorer_data.json from export_explorer.py): pick a defense or random, live coach probabilities (MLPs in JS), clue sliders, replays of all 7 plays from 200 recorded starts. README rewritten for the resume. Next: Jan 4 discussions, mocks.

## Next: play-calling coach (interview-topic project)
Episode = 1 possession; obs = clues about the defense (not the scheme id); action = 1 of 7 plays; reward = expected points. Steps:
1. Env wrapper reset/step [RL envs]. MUST add start-position / defense-parameter variation: only 3 unique starts now -> a learner memorizes a 3-row table.
2. Parallel rollouts + batched decisions, measure throughput [inference].
3. Imitation of a hand-written expert coach [SFT analog].
4. REINFORCE + KL penalty to the imitation policy [RLHF structure]; then a group baseline from the same start with different seeds [GRPO idea].
5. Config, logging, held-out eval; robustness under randomized defender parameters [MLE; domain randomization / sim-to-real].
Teach each concept first; one question at a time; ask an interview-style question after each step. Physics stays frozen.

## Known sim issues (frozen, not fixing)
Iso strips during reflex crossovers; 0.85 pull-up bar unreachable for mid-range 2s; shot-model steps at 4 ft and 2 ft/s; contested 3s (0.82-0.92 EP) beat our plays (offense scores too little); play-state leaks (kick role, cut_side, unassigned recoverer stall, phase_time starts at 0.1); unbounded interception ray; drill-metric bugs (22-ft three rule, text-matched drive pass rate); right-hand/stagger L-R asymmetry; corner line 14.0 vs 14.2; stale docstrings; shooting 4-6 pts low.

## Lessons to keep
Hysteresis for anything that flip-flops. Calibrate one knob to one target, validate on a held-out benchmark; watch confounding, identifiability, cliffs (deterministic sims need variation), metric-definition mismatches. Fixing bugs can invalidate calibration, and calibration can hide bugs (the 4.45 ft cushion masked the timer off-by-one). Report 95% ranges. Speed caps don't bind in short moves; accel/reaction do. Skills vs decisions; keep placeholders plain. GIFs catch bugs numbers miss.
