# rl-basketball: project notes

Last updated Dec 31, 2026. Repo: https://github.com/byeoh100/rl-basketball
- **Status:** the play-calling coach is complete (steps 1-6), plus the browser explorer, a resume-ready README, and the fixes from a second outside audit (Dec 31). 106 tests.
- **Layout:** code at the top level; trained models in `models/`, held-out evaluation tables in `eval/`, charts and GIFs in `media/`, run logs in `runs/`, the explorer in `explorer/`.
- **Pivot (Dec 26):** physics is frozen. The remaining time went to the interview topics, through the coach project (section 7). Next: discussion topics (LLM agents at scale, chaining simulators), then mock interviews.

Study plan doc: https://claude.ai/artifact/1ZBrL6M3yrbzv5USyzUiF2

---

## 1. Why this project exists

- **Goal:** prepare for Helm's technical (system design) interviews for the SWE intern role, expected after the first week of January. Helm (visithelm.com) is an SF seed-stage startup, founded 2024, building an agentic "flight simulator for strategic decision making."
- **Interview topics:** inference, RL environments, pre/post-training, ML engineering architecture, physical applications.
- **Approach:** learn by building a 5-on-5 basketball simulation that will become an RL environment. The project is for learning and interview prep first; it is not built around the resume.
- **Long-term vision (after the interview):** ingest real tracking data (public 2015-16 SportVU, 631 games), map real plays and defenses into the sim, and predict plays. This is why the sim uses NBA court dimensions and 5-on-5.

## 2. How we work

- We design together and Claude writes the code, like the workflow at Helm.
- Claude teaches each concept first (explanation plus material), asks one question at a time, and pushes back. **No code until the design is agreed.** If testing turns up a problem with an agreed design, Claude stops and brings the evidence and a proposed fix before changing it.
- The user makes the design decisions and reads all the code. Planning is part of the system design practice, so we don't pre-plan everything.
- **Claude never commits.** Claude validates against the repo and hands over files (a zip of only the changed files, tested on a clean copy of the repo); the user commits.
- Every new drill gets a GIF. Visual checks are part of validation.
- Current priority, in the user's words: plays should come from training, but movement, dribbling and physics have to be reliable first so later work isn't wasted.

## 3. Commit history

| Commit | Date | What |
|---|---|---|
| `3d781c3`, `8ef182d`, `ab8c1b4` | Dec 15 | Initial commit, game state, state tests |
| `db8c93a` | Dec 16 | Player movement and collisions |
| `d2c57a7` | Dec 17 | Ball physics (passes, deflections, loose balls) |
| `7999a3d` | Dec 22 | Physics tests |
| `3317665` | Dec 22 | Shooting mechanics |
| `4fd9697` | Dec 23 | Physics fixes (vibration, defender overshoot, mirroring) |
| `d478f28` | Dec 24 | Skill drills; movement calibrated to the NBA combine (45 tests) |
| `db492f6` | Dec 24 | Hands, hand-to-ball steals, crossovers, arm rendering (48 tests) |
| *(pending)* | Dec 24 | Day 6: dribble moves, calibration, backboard, contained instinct, shot animation, feet (64 tests) |

## 4. Architecture

Flat layout: every `.py` file is in the repo root.

| File | Role |
|---|---|
| `state.py` | All game state: court constants, backboard, `PlayerState`, the ball union, `GameState`, hands geometry, `ball_position`, `has_beaten` |
| `physics.py` | Steering, avoidance, integration, facing, collisions, defender reaction timing (random), the close-enough zone |
| `ball.py` | Passes, catches, interceptions, deflections, loose balls, steals, dribble reflex, `start_crossover` |
| `shot.py` | Logistic make-probability model (with the backboard penalty), release timing, contest, `shot_value_now` |
| `defense.py` | Defensive schemes, on-ball/off-ball positioning, help and rotation, screen handling |
| `moves.py` | **Day 6.** Dribble moves as *skills*: driving line, counter, contained check, reset. No decisions in here. |
| `decisions.py` | Hand-written decision points (placeholders, to be replaced by learning): shoot, pass lanes, kick-out, drive side, counter, contained choice |
| `plays.py` | 5-out formation, 7 plays as state machines, `attack()` (drive with the ball), `new_possession`, `play_possession` |
| `sim.py` | `tick()`: one 0.1 s step in a fixed order |
| `render.py` | Poses (bodies, arms, feet, ball), backboard, shot flight animation, GIF animation |
| `drills.py` | Skill drills with NBA benchmarks; run after every physics change |
| `drill_gifs.py` | One GIF per drill |
| `scenario_gifs.py` | **Day 6.** Finds full possessions matching a description and records them |
| `demo_plays.py` | Play x scheme expected-points matrix plus a possession GIF |
| `demo_ball.py`, `demo_movement.py`, `check_state.py` | Older demos (their own drawing code, no arms) |
| `test_*.py` | physics, ball, shot, plays, drills, moves (64 tests) |

**Tick order (`sim.tick`):** hold_shooter, then defense_tick, meet_the_pass, set_loose_ball_chasers, physics_tick (defender targets, facing, close-enough zone, steering, integration, collisions), update_dribble, ball_tick, clear_drives, shot_tick. `run_play` (which calls `attack()` for the ball handler) runs before each tick.

**Key state design:**
- The ball is a tagged union, `Held(holder) | Pass(...) | Loose(...)`, so invalid states can't be represented.
- A held ball has no position of its own. Its position is derived from the holder: hand, facing, crossover progress, shot gather.
- The RNG lives in the state, so runs are reproducible (including the random reaction times).
- Drive state lives in `PlayerState` (Markov): `drive_side`, `counters_used`, `turned_corner`, `drive_start_tick`, `drive_best`, `drive_best_tick`, `reset_to`; plus `planted` for defenders.
- The possession ends with a `PossessionResult`: outcome, points, expected points, shot distance and shot tag.

**Skills vs. decisions (Day 6 principle):** a *skill* is how to do something (moves.py, physics, the dribble reflex). A *decision* is a choice with a trade-off (decisions.py). Decisions get plain placeholder rules today and become the learner's actions later. Drills call skills directly with scripted timing, so they measure the skill, not the placeholder.

## 5. What the sim does now

**Court and time:** NBA half court 50 x 47 ft, hoop at (25, 5.25), 3-pt arc 23.75 ft (corners 22 ft), tick 0.1 s, 24 s shot clock, 5-on-5.

**Backboard (Day 6):** the face is 4 ft in from the baseline (y = 4) and 6 ft wide (x 22-28), drawn as a thick line. "Behind the backboard" = behind that line and within its width plus 1 ft. Shots from there get −3.0 on the logistic scale (an open layup drops from 67% to 9%). Layups only go up in front of the board.

**Movement (`physics.py`):**
- Max speed 26 ft/s, acceleration 28 ft/s², deceleration 42 ft/s². Calibrated to the NBA combine: 3/4-court sprint 3.3 s, lane agility 11.1 s.
- Dribbling caps speed at 0.85x. Sideways movement is 0.70x and backpedaling 0.60x. These cap *top speed only*, not acceleration, so short moves (lane agility slides, the first second of a drive) never reach them.
- "Arrive" steering: speed = min(max, 0.8·√(2·decel·d), d/tick). The last term stops the vibration.
- Avoidance looks 0.5 s ahead (at least 5 ft). Offense avoids everyone; defenders avoid teammates, and avoid offense only when going over or under a screen.
- Collisions use inverse mass; a set player (under 2 ft/s) is immovable.
- **Reaction time (Day 6, random):** each time a defender re-reads the court, his next read comes after 0.1, 0.2 or 0.3 s (chances 25/50/25%, mean 0.2 s), drawn from the game's RNG. In between he keeps tracking his man's speed along his current direction; a cut waits for the next read. (An off-by-one from Day 3 made every read one tick late, so the real mean was 0.3 s until the audit fix.)
- Mirroring: desired velocity = the man's velocity plus a correction of 4 times the position error.
- **Close-enough zone (Day 6):** a defender within 0.5 ft of his spot, whose man is under 1 ft/s, plants and stands still; he moves again once the spot is more than 1 ft away or his man moves.
- Facing: offense faces where it's running; a shooter, or a handler backing out to reset, faces the rim; a defender in his stance faces his man; a sprinting defender faces his target.

**Hands (`state.py`, Day 5):**
- Shoulders sit ±0.9 ft to each side of the body, and each hand reaches 2.5 ft.
- The dribbled ball is 1.2 ft to the side and 0.4 ft in front (by the hip). The shot gather is centered 1 ft in front.

**Ball (`ball.py`):**
- Passes travel at 40 ft/s, leave from the passer's hand and are aimed from it, and lead the receiver (8 iterations, never past his target).
- Hazard rate while the ball is within a defender's hands: 8 touches per second of exposure, split 25% interceptions / 75% deflections, and only after the defender has reacted. A pass thrown straight into a body is always intercepted.
- Contested catch: a reacted defender's hand can reach the catch point.
- A deflection keeps half the speed and turns up to ±60°. The deflector is blocked for the reaction time. Loose-ball friction is 15 ft/s².
- **Steals:** rate = 3.5·(1 − reach/2.5)² per second, measured from the defender's nearest shoulder to the ball. No strips during a shot. Body contact only blocks.
- **Dribble reflex:** the ball goes in the hand away from the nearest defender; when he gets more than 1 ft over to the ball side, the handler does a 0.3 s crossover (ball exposed across the front). It stays on during drives. After a crossover it waits 0.5 s before crossing again.

**Shots (`shot.py`):**
- Logistic model: 0.095 − 0.184·ln(distance) + 0.786 (inside 4 ft) − 0.08·max(0, 6 − contest gap) − 0.02·speed − 3.0 (behind the backboard).
- Release time: layup immediate, set shot 0.5 s, pull-up 1.0 s (when speed is 2 ft/s or more).
- Measured at release. The contest uses **body** distance; a teammate's body within 1.2 ft of the line screens the defender off.
- Expected points are recorded as well as sampled points (variance reduction).

**Defense (`defense.py`):** three schemes.
- Tight man: **3.0 ft on-ball cushion** (recalibrated after the timer fix: 32% get-past, 95% range 28-36%; it had been inflated to 4.45 ft to compensate for the slow defenders), no sag, goes over screens.
- Sagging man: 5 ft cushion, sags 0.7 toward help, helps, goes under screens.
- Switch everything: 4 ft cushion, 0.35 sag, switches with a 1.5 s cooldown.
- Help: a driver within 10 ft who has *beaten* his man (`has_beaten`, see below) draws the nearest helper; the next nearest rotates. `state.guarded_man` is the single definition of who a defender is guarding (a rotator covers the helper's man).
- Closeouts stop 2.5 ft short of the shooter (but the receiver's defender then settles at the scheme's on-ball cushion).

**Dribble moves (`moves.py`, Day 6, skills):**
- **Driving line:** run at a fixed 45° off the line to the rim, toward the chosen side, chasing a point 12 ft ahead on that line.
- **Beaten (`state.has_beaten`):** the driver is at least 2 ft closer to the rim than his defender (trailing, not hip to hip). Used for turning the corner, the help trigger, and drills.
- **Turning the corner:** once he's beaten his man, he goes to the rim and stays on that path (latched).
- **Cut off:** the defender is within 3 ft, ahead, and his center is within 2 ft of the driving line.
- **Counter:** cross over and attack the other side; it restarts the drive's clocks, and the contained check waits until the crossover finishes.
- **Contained** (any one): stalled (no 0.5 ft of progress toward the rim in 0.5 s), out of room (within 3 ft of a sideline or the baseline, or about to go behind the board), or 1.5 s without getting past.
- **Reset:** back out 5 ft toward the arc on his own side of the court (never toward the baseline or a sideline, at most 30 ft out), facing the rim, then attack again with a fresh side choice.

**Plays (`plays.py`):**
- 5-out formation: top, both wings, both corners.
- 7 plays: pick and roll left/right, pick and pop left/right, give-and-go inside/outside, isolation.
- Each play is a state machine with event triggers and time limits. The screen spot is fixed once.
- A breakdown falls back to isolation. Kick-outs are allowed whenever. Shots are tagged designed, improvised or forced.
- **`attack()`:** whoever has the ball and is driving: pick a side, counter when cut off, and when contained make the contained choice. No drives during a shot.

**Decisions (`decisions.py`, placeholders, deliberately plain):**
- Forced shot at 1.5 s left on the clock. Improvised shot when open by more than 6 ft at a layup (in front of the board) or a three.
- **Pass lanes (Day 6, hands):** a lane is open only if no defender's hand can reach it (2.5 ft from either shoulder to the pass path from the passer's *hand*; shoulders behind the release don't count), and the receiver has 3 ft of space.
- **Drive side:** the side the defender isn't shading (more than 0.3 ft off the line); if he's dead center, the ball hand.
- **Counter:** when cut off, at most once per drive.
- **Contained choice:** (1) pull up if a shot from here is worth at least 0.85 expected points; (2) otherwise pass to the most open teammate with an open lane (the play then counts as broken down); (3) otherwise reset.

**Drawing (`render.py`):** bodies, arms (running swing, defenders' arms out, reaching for a ball in range), feet (alternate when running, shuffle open and close when sliding, stance when still), the ball (under the body while dribbling; crossover shrinks and peeks out the front), the backboard, and the shot flight (arc, then "+2"/"+3" with a rim flash, or "miss" off the rim). Drawing never changes the sim.

## 6. Current numbers (Dec 27, after the audit fixes)

**Drills vs. NBA:**

| Drill | Sim | NBA |
|---|---|---|
| 3/4-court sprint | 3.3 s | 3.3 ± 0.1 s |
| Lane agility | 11.1 s | 11.0-11.5 s |
| Catch-and-shoot 3P (with closeout) | 33.5% | 37.4% (2024-25) |
| Pull-up 3P | 27.3% | 33.3% (2022-23) |
| Drives ending in a pass | 85% (**unreliable metric**, see section 7) | ~43-51% |
| Isolation points per possession, driver finishes himself (held-out check, never tuned) | **0.56 ± 0.06 vs tight man, with 48% turnovers** | ~0.91-0.94 league average |

**Movement, passing, ball handling:**
- Defensive slide: average lag 1.1 ft, worst 3.2 ft. Closeout: within 6 ft in 0.8 s, within 4 ft in 1.0 s.
- Screen navigation, defender gap after 1.5 s: over 6.6 ft, under 4.0 ft.
- Pass past a still defender (distances now true, measured from the hand), tipped or picked off: 64% at 1.3 ft, 54% at 1.8 ft, 21% at 2.4 ft, 0% at 3.6 ft.
- Strip chance per second by reach: 0.5 ft 89%, 1.0 ft 72%, 1.5 ft 43%, 2.0 ft 13%, 2.5 ft 0%.

**Dribble moves (scripted, vs a set tight-man defender):**
- Calibration (480 drives per setting): cushion 2.5 / 3.0 / 3.5 / 4.0 ft gives get-past 67 / **32** / 21 / 7%.
- Driving line in the standard drill: gets past 35%, stays in front 50%, stripped 15%.
- Contained choice: reset 89%, stripped 8%, pull-up 2%, pass 1% (corner shooters are genuinely covered).
- Behind the backboard: 0 of 49 baseline-drive shots from behind it.

**Play matrix (expected points per possession, 150 per cell, ± = 95% range):**

| Play | Tight man | Sagging man | Switch |
|---|---|---|---|
| Pick and roll L / R | 0.89 ± 0.00 / 0.87 ± 0.02 | 1.05 / 1.05 | 0.62 / 0.58 |
| Pick and pop L / R | 0.89 ± 0.00 / 0.87 ± 0.02 | 1.05 / 1.05 | 0.61 / 0.57 |
| Give-and-go inside / outside | 0.69 ± 0.08 | 1.05 / 1.06 | 0.93 ± 0.04 |
| Isolation | 0.54 ± 0.09 | 1.09 | 1.02 |

Outcomes: missed 61.7%, made 31.8%, steal 5.3%, interception 1.1%. **Many cells have ±0.00: every possession ends in the same shot** (identical starting positions; see section 7).

## 7. Known issues and what's next

**Coach step 1 (environment): built Dec 27.** `coach_env.py` (`CoachEnv`, a Gymnasium `Env`; passes `check_env`), `test_coach_env.py` (7 tests). Decisions: observation = 4 clues (on-ball cushion, off-ball gap, off-ball sag off the man-rim line, help-side defender's distance to the rim), never the scheme's name; variation = positions jittered up to 1.5 ft, on-ball cushion ±0.75 ft, off-ball cushion ±1 ft, sag ±0.3, all stored in `DefenseState`; reward = expected points, no shaping; every possession terminated, never truncated. `plays.set_up_possession` + `call_play` split setup from the play call (old seeds replay exactly). The first ranges (sag ±0.15, fixed off-ball cushion) left the schemes 100% identifiable; the final ranges give 91% (`coach_clues.png`).
**Finding (value of information, `coach_value_check.py`):** all 7 plays run from each of 1,200 identical starts (common random numbers), coaches judged on 400 held-out starts. Best single play (pick and roll left) 0.859; told the scheme's name +0.026 ± 0.029 (not clearly real); reading the 4 clues (nearest-neighbour) **+0.064 ± 0.030**. The clues beat the privileged label: inside tight man, a close on-ball defender flips the best play from pick and roll to isolation. Decision: keep the environment as is; there's a real signal (~7%) to learn.
- Bug found by the 8,400-possession run: pick plays (and the give-and-go) could try to pass while the handler's own shot was in its release; guarded, with a regression test (seed 20651, pick and pop right).
- Rollout speed preview for step 2: 8,400 possessions in 113 s on 2 cores (~74/s vs ~40/s on one).

**Coach step 2 (fast rollouts, inference): built Dec 29.**
- Profile: 41% of sim time was `np.linalg.norm` on 2-number vectors (480,000 calls per 60 possessions), almost all per-call overhead. `state.vlen` (math.hypot) replaces it in the sim code: 26.4 -> 38.1 possessions/s (+44%).
- Determinism: hypot and norm differ in the last bit (max 7e-15 ft) in 17% of calls; that flips 39 of 1,400 possessions (3%), statistics unchanged (mean expected points 0.858 vs 0.859, +0.000 ± 0.002). Small differences grow over many steps; exact replay holds within one code version. New baseline accepted: calibration still 32% get-past; value check unchanged (clues +0.061 ± 0.031).
- `rollout_bench.py`: serial 36.4/s; synchronous vector env (8 envs, 1 process) 36.4/s (a batched interface alone gains nothing); asynchronous vector env 65.3/s on 2 processes (1.80x), 66.3/s on 4 (no gain past the core count). `SAME_STEP` autoreset, since the default would waste every other call on one-step episodes.
- `batching_experiment.py` + `batching_curve.png`: the policy network levels off near batch 128 at ~1.7M decisions/s (23x batch 1); batched 2-D lengths level off near 512 at ~139M/s (130x np.linalg.norm one at a time), dropping slightly at 4,096 (cache). Time per call is flat (fixed cost) to ~16, then grows with the batch.
- Bottleneck: the policy decides ~25,000x faster than the sim runs possessions, so batching decisions is irrelevant here; for Helm's LLM agents it's the reverse.

**Coach step 3 (surrogate model): built Dec 30.** `surrogate.py`, `test_surrogate.py`, `surrogate.pt`, `surrogate_report.png`.
- Decisions: predict the outcome structure (P two-point attempt / three / turnover + make chance of each shot type; expected points derived), not just expected points; make chances learned from the make chance at release (not the made/missed coin flip, which would give up the noise reduction); PyTorch, with one gradient checked by hand (make-chance head: d loss/d w = (p - y) h; by hand -0.118204 = autograd -0.118204).
- Results each possession now records `shot_value` and `make_chance`.
- Data: 2,000 starts x 7 plays (common random numbers), 14,000 possessions in 112 s; split by START (60/20/20) so no start's clues appear in two splits. Early stopping at epoch 73.
- Held-out results: expected-points RMSE 0.296 vs 0.328 for always guessing the average (most of what's left is each possession's own randomness); calibration error 1.6-2.1 points per outcome type; a coach that picks the surrogate's best play scores 0.949, +0.059 ± 0.034 over always calling the best single play (same gain as the nearest-neighbour coach); play x scheme averages sit on the diagonal.
- Speed: 70 us for one question (PyTorch's per-call overhead), 0.53 us each in a batch of 2,800, vs ~8-13 ms per simulated possession: ~15,000x faster batched.
- PyTorch's CPU download server is blocked in the sandbox; installed from PyPI instead (larger, includes unused GPU libraries).

**Coach step 4 (imitation, the SFT analog): built Dec 30.** `imitation.py`, `test_imitation.py`, `imitation_policy.pt`, `imitation_report.png`.
- Expert = a rulebook from coaching sources (searched, since neither of us is a coach), written WITHOUT looking at which play scores best: sag > 3.5 ft or on-ball cushion > 4.5 ft -> pick and pop left (going under screens gives up the pop); cushion < 3.5 ft -> give and go inside (backdoor against pressure); otherwise -> isolation ("attack the switch mismatch"). Cutoffs halfway between neighbouring defenses' typical clue values. The sag cutoff was first 0.5 ft (taken from the defense's internal settings, a different scale: every defense sags > 1 ft); measured before coding and corrected to 3.5 with the user's OK.
- Known blind spots, kept on purpose: no slip play; identical players, so a switch creates no mismatch (adding speed/reach ratings = the first future extension; skipped because physics is frozen and it would invalidate calibration and the surrogate); help_depth unused.
- Student: 4 -> 64 -> 64 -> 7 policy, cross-entropy with label smoothing (keeps entropy for RL). First 0.1 (91% on the expert's play, 0.46 nats); raised to 0.2 in step 5's design (82%, 0.79 nats; 0.02 without smoothing; ln 7 = 1.95 is uniform). Sampled, it scores 0.819 (+0.010 over the expert). Demonstrations are cheap (only the setup is needed, 0.2 ms each).
- Held-out (1,500 starts, all 7 plays each, same randomness): student agrees with the expert 99.8% and scores the same (0.809). Data scaling: 50 demos 90% agreement, 200 96%, 1,000 99%, 5,000 99.8%; points flat because copying a bad call is still a bad call.
- THE EXPERT IS WORSE THAN A FIXED PLAY: 0.809 vs always pick and roll left 0.878 (-0.069 +/- 0.020); surrogate coach 0.939. Almost all of it is tight man: the backdoor rule (give and go inside, 0.608) vs pick and roll left (0.814), +0.21 +/- 0.05. The give and go turns it over 38% of the time vs tight man (28% steals). Likely why: the coaching advice assumes a defender overplaying the passing lane; our tight man stays between his man and the rim, close to the passer, so the premise doesn't hold. Sagging man: expert's pick and pop 0.963 vs isolation 1.041. Switch: isolation was right (+0.016 +/- 0.023 gap, noise).
- Imitation's ceiling is the expert: that's step 5's opening. Room: +0.13 to the surrogate coach.

**Coach step 5 (RL fine-tuning, GRPO style): built Dec 30.** `rl.py`, `test_rl.py`, `rl_policy_beta{0,0.05,0.5}.pt`, `rl_report.png`, `eval_table.npz` (the 1,500 held-out starts x 7 plays, shared by steps 4-5).
- Design (made together): REINFORCE with a GROUP baseline (GRPO): per start sample 8 plays from the policy, play each different play once from the same seed (duplicates share the score), advantage = score - group average (not divided by the spread: a 0.01-point difference shouldn't push like a 0.5 one); loss = -mean(adv x log pi) + beta x KL(pi || imitation policy), exact KL over 7 plays. One update per fresh batch (32 starts) -> no clipping. Reward = real sim, never the surrogate. 20,000 possessions per run, three betas, same seeds. Smoothing raised to 0.2 so fewer groups are all one play (they teach nothing).
- Held-out (policy sampling its own probabilities; vs imitation student 0.819): beta 0 -> 0.918 (+0.099 +/- 0.016, KL 2.77); beta 0.05 -> 0.862 (+0.043 +/- 0.009, KL 0.35); beta 0.5 -> 0.823 (+0.004, KL 0.01). Always pick and roll left 0.878; surrogate coach 0.939. beta 0 beats every fixed play and gets within 0.02 of the surrogate coach.
- What it learned (beta 0): tight man: dropped the backdoor (68% -> 2%), calls pick and pop left 90% (0.807; pick and roll left 0.814 is equivalent within noise); sagging man: pick and pop -> isolation 100% (1.041, the best play there); switch: isolation 47% -> 82%. It found exactly the rulebook's two wrong rules.
- beta 0.05 fixed half the tight-man mistake (backdoor 68% -> 31%) and left the rest; beta 0.5 barely moved. The anchor trades reward for staying close to the demonstrations: here the demonstrations were wrong, so the anchor only cost points. In RLHF the reward model is the thing that's wrong, which is why the anchor is worth it there.
- beta 0: groups that were all one play went 19% -> 83% as it became sure: GRPO's signal dries up as the policy converges (beta 0.05: 18% -> 22%).
- 118-178 s per run on 2 cores.

**Coach step 6 (evaluation and robustness), parts 1, 2, 4: built Dec 30.** `robustness.py`, `test_robustness.py`, `robustness_report.png`, `eval_noisier.npz`, `eval_hybrid.npz`, `runs/` (JSON logs), `rl_policy_beta0_seed{1-4}.pt`.
- Config + logs: `rl.RLConfig` (frozen dataclass: every setting of a run; the seed also picks the training starts, 25,000 apart so seeds never share starts). Each run writes `runs/rl_<name>.json` (config, git commit + "dirty" flag, learning curve, held-out results). The beta 0.05 / 0.5 runs from step 5 predate logging (no log).
- Seeds: beta 0 retrained with 5 seeds: 0.918, 0.921, 0.921, 0.922, 0.920 (spread 0.004): not luck. Seed 0 reproduced step 5's run exactly (0.9178).
- New defense "hybrid" (tight on the ball, sagging off it: Scheme(3.0, 4.0, 0.70, helps, over)), never drawn in training (`N_TRAINING_SCHEMES = 3`; old seeds replay unchanged). Clues: cushion ~3 like tight man, sag ~4.2 like sagging man.
- Results (expected points; all 7 plays scored from each start, same randomness):
  - training world: RL beta 0 0.920 (+0.102 +/- 0.016 vs student; +0.043 +/- 0.012 vs always pick and roll left); surrogate coach 0.939.
  - noisier world (2x spreads): RL beta 0 0.836 = always pick and roll left (-0.000 +/- 0.018); its edge is gone. Surrogate coach holds up: 0.900. Student 0.817.
  - hybrid: RL beta 0 is the WORST coach, 0.791 (-0.048 +/- 0.024 vs the student): it calls isolation 93% (the clues' sag looks like sagging man, where it learned isolation). Best play there is pick and pop left 0.831. Rulebook 0.847, student 0.839, RL beta 0.05 0.841.
- Lessons: (1) the unanchored RL coach overfit its training world: sharp, confident rules tuned to the training ranges; (2) the KL anchor that cost points in training (beta 0.05: 0.862 vs 0.920) protected it on the new opponent (0.841 vs 0.791): the RLHF argument for the anchor, measured; (3) why the surrogate coach generalizes better under more noise is not yet explained (a guess: it models outcomes, not just the best play, so its play rankings move smoothly with the clues).

**Coach step 6, part 3 (domain randomization): built Dec 31.** `domain_randomization.py`, `domain_randomization_report.png`, `rl_policy_beta{0,0.05}_randomized.pt`, `runs/rl_*_randomized.json`, `runs/domain_randomization.json`.
- Mix-and-match defenses (`CoachEnv(randomize_defense=True)`): each possession draws on-ball cushion 2.5-5.5 ft, off-ball cushion 2.5-5.0 ft, sag 0-0.9, help yes/no, screen over/under/switch, each on its own (ranges in defense.py; DefenseState gained `helps` and `screen` overrides, read through active_scheme like the others). Off by default; old seeds replay unchanged. The hybrid falls inside the ranges (on purpose, stated up front).
- Same start (imitation student), budget, seed; beta 0 and 0.05. Results vs the same coach trained on the three defenses:
  - training world: no cost (beta 0: 0.919 vs 0.918, +0.001 +/- 0.003). Predicted a small cost; there was none.
  - noisier world: no real gain (+0.006 +/- 0.007). Likely why: the noisier world reaches outside the randomized ranges (tight man's on-ball cushion down to 1.5 ft, sagging man's up to 6.5; off-ball cushion 1.5-6.0; sag up to 1.0), so it isn't covered. Untested guess.
  - hybrid: beta 0 0.793 -> 0.878 (+0.086 +/- 0.023), now the best coach there (rulebook 0.847, best fixed play 0.831); calls pick and pop 46%, isolation 38%. beta 0.05: +0.010 +/- 0.002.
- Lesson: randomization fixed exactly the shift it covered and not the one it didn't: it widens what counts as familiar rather than creating robustness from nothing.
- Still unexplained: why the surrogate coach holds up in the noisier world (0.900).

**Coach explorer + README (Dec 31).** `explorer/index.html` (interactive page), `explorer/coach_explorer_data.json` (3.5 MB, one record per line), `explorer/screenshot.png`, `export_explorer.py`, `eval_random.npz`, new `README.md`.
- The browser can't run the sim, so `export_explorer.py` records 40 starts per defense (tight, sagging, switch, hybrid, random mix-and-match) x all 7 plays (every player and the ball every 2nd tick; the page interpolates) and exports the three coaches' weights (imitation student, RL beta 0, RL beta 0 mix-and-match). The page runs the networks live in JavaScript (matches PyTorch to 2e-5), with sliders on the 4 clues, the rulebook's call marked, each play's sim result from that start, and replays. Averages per defense from the large held-out tables.
- Averages per defense (expected points): tight man: rulebook 0.61, student 0.63, RL 0.81, RL mix 0.80, best fixed 0.81; sagging: 0.96 / 0.97 / 1.04 / 1.04 / 1.04; switch: 0.86 / 0.86 / 0.91 / 0.92 / 0.88; hybrid: 0.85 / 0.84 / 0.79 / 0.88 / 0.83; random mix-and-match: 0.86 / 0.86 / 0.95 / 0.95 / 0.93.
- Dec 31 fix: replays seemed not to run, because beside the chat the page stacks the court above the table, so a replay played off-screen (and Reduce Motion skipped straight to the end). Now: a Play button on every row, "Play the RL coach's call" / "Play the rulebook's call" under the court, the court scrolls into view, replays always animate; plus a bigger ball, solid pass lines, a ring on whoever has the ball (the shooter at release), facing ticks from movement, a make through the net or a miss off the rim, a shot clock. Checked in Claude's viewer at 720 and 1200 px.
- Hosted as a claude.ai artifact (private until shared) and, once GitHub Pages is on, at byeoh100.github.io/rl-basketball/explorer/.

**Audit fixes (Dec 31).** An outside audit of steps 1-6 and the explorer; verified finding by finding before changing anything (see the chat's verification table). Changes:
- Code: `world_table` builds a missing evaluation file itself (with its own 2 processes if no pool is passed: `domain_randomization.py` used to crash on a clean checkout); `export_explorer.py` builds the hybrid table the same way; new `paths.out()` creates `models/`, `media/`, `eval/`, `runs/` before every write; `torch.load(..., weights_only=True)` everywhere; unused imports removed; `CoachEnv` labels mix-and-match defenses `scheme_id -1` / "mix-and-match" (all settings were overwritten, so no named scheme applies); the robustness docstring no longer claims each seed had its own network init (all start from the imitation checkpoint: only play sampling and training starts vary).
- Setup overlap: on-ball and off-ball cushions at setup clamped to `MIN_CUSHION = 2.1 ft` (two bodies need 2.0). Only the noisier world reached below it: 155 of its 1,000 starts changed; training, hybrid and random starts replay unchanged. Noisier world regenerated, robustness and mix-and-match runs redone: the retrained models are byte-identical to the committed ones (a reproducibility check), and the noisier-world numbers moved by under 0.01 (RL beta 0: 0.836 -> 0.843, still a tie with pick and roll left 0.842; surrogate coach 0.900 -> 0.904; mix-and-match vs plain RL +0.008 +/- 0.007).
- Calibration score now counts every bin (sparse ones were dropped): 2.0 / 1.6 / 2.2 points (two / three / turnover), was 1.9 / 1.6 / 2.1. Not changed: the surrogate's sigmoid + BCE (BCE-with-logits would mean retraining it); `drills.contained_setup` still sets the defender at 4.45 ft (a drill fixture from the old calibration; changing it changes that drill and its GIF).
- `evaluate_all.py`: every coach scored greedy AND sampled on the same frozen starts in all three worlds, paired 95% ranges vs always pick and roll left (`media/evaluation_table.md`, `runs/evaluation.json`, `media/evaluation_report.png`). Greedy vs sampled differs by <= 0.012 for every RL coach; it explains the old expert-vs-student gap (greedy student = expert, 0.809). RL's gap to the surrogate coach is wrong calls, not leftover randomness (greedy RL 0.922 vs surrogate 0.939).
- Claims corrected: (1) the KL anchor's hybrid "robustness" is the rulebook happening to be right there: greedy, beta 0.05 and 0.5 make exactly the rulebook's calls on the hybrid (0.847 / 0.846 = rulebook 0.847). An anchor protects only where the reference is right. (2) The surrogate coach generalizes unevenly: best in the noisier world (0.904), only fixed-play level on the hybrid (0.828). Why it does well in the noisier world is still untested (regularization, or modeling outcomes for every play, are guesses). (3) Hybrid clues sit nearest sagging man 56% / switch 44%, so RL's isolation there came from both regions.
- Found: the sim favors left plays (+0.072 for both pick plays vs tight man, +0.032 +/- 0.015 overall; right-handed handler / stagger asymmetry), and RL beta 0 exploits it (90% left vs tight man). Owned in the README.
- RL inside the surrogate (`surrogate_rl.py`, `rl.RLConfig(reward="surrogate")`): GRPO with the surrogate's predicted expected points as the reward, no simulation (7 s per 20k predictions). Real-sim score vs the real-sim-trained coach (beta 0): training world +0.008 +/- 0.006 (20k), +0.012 +/- 0.006 (100k); noisier +0.017 / +0.025; hybrid +0.009. No exploitation in distribution: predicted - real gap +0.015 +/- 0.011, the same as for the real-sim coach (+0.014). Out of distribution the surrogate is optimistic: gap +0.06 (noisier) and +0.13 (hybrid) for beta 0, cut to +0.02 / +0.05 by beta 0.05. With 7 plays and a calibrated model there was little to exploit where the model was trained; 5x the optimization didn't change that.
- Narrative points owned: help and screen rules don't show in the clues and mix-and-match training (which draws them at random) cost nothing in the training world, so the usable signal is the defense's geometry; the RL budget counts distinct plays, so the sharper beta 0 policy gets more updates per budget (a confound in the beta comparison); including a play in its own group mean scales the gradient by 7/8 (effective KL weight 8/7 beta); seed spread is measured for beta 0 only.
- 106 tests (`test_audit_fixes.py`: setup overlap, folder creation, building a missing table, mix-and-match label, surrogate reward, explorer weights = PyTorch).

**The coach plan as written on Dec 26** (all done; kept for the record). Each episode is one possession; the coach sees clues about the defense, picks one of the 7 plays, and gets the possession's expected points as reward.
1. Environment wrapper (`reset`/`step`), observation of clues rather than the scheme's name: RL environments.
2. Fast rollouts across both cores, batched decisions, throughput measured: inference.
3. Imitation of a hand-written expert coach (the SFT analog): post-training.
4. RL fine-tuning with REINFORCE plus a penalty for drifting from the imitation policy (the RLHF structure); a group baseline from replaying the same start with different seeds (the GRPO idea) as a follow-up: post-training.
5. Config, logged runs, held-out evaluation; then robustness under randomized defender parameters (domain randomization, sim-to-real): ML engineering, physical applications.
Must fix in step 1: every possession starts from one of only **3 identical setups**, so a learner would just memorize a 3-row table. Add variation to starting positions and defensive parameters.

**Deferred (physics frozen):** stages 2 and 3 of dribble moves (hesitation, fakes).

**Known sim issues, not fixed:**
1. **Isolation vs tight man: 48% turnovers.** 68 of 70 strips happen during or right after a reflex crossover, by the driver's own defender. When a crossover is safe is a skill-design question.
2. **The 0.85 pull-up bar is a poor placeholder:** an open, stationary two-pointer is under 0.85 beyond about 9 ft, so mid-range pull-ups can never qualify.
3. **Shot model step changes:** the layup bonus and instant release both start at 4 ft; release time halves at 2 ft/s. A learner that chooses shots would exploit these.
4. **Contested threes are worth more than our plays** (a smothered stationary three is 0.82 expected points, a 2 ft contest 0.92), because the plays score too little (real NBA offenses score more than 1.1 per possession). Matters once a learner can choose to shoot.
5. Play state: the "kick" role isn't cleared after a deflection; `cut_side` isn't cleared when a give-and-go breaks down; an unassigned teammate who recovers the ball doesn't attack until the phase times out; `phase_time` starts new phases at 0.1.
6. The interception check uses an unlimited ray (a defender behind the receiver can intercept); rare.
7. Drill metrics: `shooting_drill` counts every shot from 22 ft or more as a three; `drive_pass_rate` finds drives by searching event text, so the pass-rate figure is unreliable.
8. Possible left/right asymmetries: everyone starts with the ball in the right hand; the initial reaction stagger depends on player number. Small, and smaller than the noise at 60 per cell.
9. Minor: the corner three line is 14.0 ft in the rules but drawn at 14.2; stale docstrings say shooters can be stripped; an unused import in `ball.py`; two tests in `test_ball.py` sit below `if __name__ == "__main__"` (pytest still runs them).
10. Shooting runs 4-6 points below the NBA; waits for fitting the shot model to real data. The over-screen route is jagged. The closeout decision ignores closing speed.

**Roadmap after movement (from the plan doc):**
- Environment wrapper (reset/step/observation/reward).
- Bandit play-caller.
- Policy network and REINFORCE.
- Imitation learning (the SFT analog), then RL fine-tuning.
- Batched sim (the inference angle).
- ML engineering: configs, logging, eval.
- Validation: fit the shot model to NBA data and compare to the NBA.
- Surrogate model plus the Generative Agents paper.
- README/pitch, and mock interviews.
- Version 2: learning defense and self-play; hand the decision points (drive side, counter, contained choice, kick, shoot, roll timing) to the learner.

**Interview-prep checklist (in the plan doc):** recruiter questions, probability/stats, GPU basics, Ray, embeddings, Mesa, Karpathy's deep dive, HelloInterview pages, company research (Simile, Aaru), mock interviews.

## 8. Concepts covered (interview talking points)

**Simulation and state**
- State vs. observation vs. action; the Markov property (drive state lives in the state, not in the code).
- Tagged unions ("make invalid states unrepresentable").
- RNG in the state for reproducibility; Euler integration with a fixed tick.
- One source of truth: a held ball's position is derived, never stored twice.
- Deterministic vs. stochastic environments: without randomness, a learner can memorize one exploit; random reaction times force robust behavior. The randomness models real variability (aleatoric), not a bug.

**Movement**
- Reynolds steering behaviors: arrive, obstacle avoidance, offset pursuit, predictive pursuit.
- Mirroring as feed-forward plus proportional correction (a P-controller).
- Numerical stability: overshoot on discrete steps; the d/dt speed cap.
- Kinematics: v² = 2ad for stopping distance.
- Reaction time as a modeling choice: stops are easy to read, cuts are not.
- What binds: speed caps don't matter in short moves; acceleration and reaction do.

**Physics**
- Collisions with inverse mass (set players have infinite mass).
- Spatial hashing to avoid O(n²) collision checks.
- Tunneling, handled with point-to-segment and ray distance checks.
- Lead passes via fixed-point iteration.
- Hysteresis everywhere something flip-flops: contacts, switches, turning the corner, planting, the reflex pause.

**Probability**
- Hazard rate: P = 1 − exp(−λT). Rolling every tick gives the same total chance however the exposure is split.
- Logistic regression for make probability (and penalties as logit terms, like the backboard).
- Expected vs. sampled points (variance reduction).

**Calibration (Day 6)**
- Tune one parameter against one target, then check on a held-out benchmark you never tuned against (like a validation set).
- Confounding: isolation points mix get-past rate, finishing and shooting; tuning drives to it would hide the shot model's error.
- Identifiability: a parameter already pinned by one benchmark isn't free for another (and check that the benchmark really pins it: lane agility turned out to be acceleration-bound).
- Cliffs: in a deterministic sim, outcomes vs. a parameter are step functions; a real source of variation is needed to calibrate a rate.
- Metric definitions must match: "beaten" had to mean trailing, not hip to hip; isolation points only count possessions the isolator finishes himself.
- Fixing a bug can invalidate a calibration (the crossover direction, Day 5), and a calibration can hide a bug (the reaction timer: the cushion was tuned to 4.45 ft to cover for slow defenders).
- Report uncertainty: 60 possessions per cell gives about ±0.13 points per possession, enough to invent differences that aren't there.
- Sweep on enough samples (20 seeds per cell was too noisy).

**Learning design**
- Plays as state machines; options framework and decision points (moves are temporally extended actions).
- "The action space decides what's learnable." Make each choice an explicit input (`drive(side)`).
- Skills (hard-coded forever) vs. decisions (placeholders now, learned later). Keep placeholders plain so the learner has room to beat them.
- Partial observability: the defender acts on what he observes and is always a moment behind; fakes attack his observation, hesitations attack his latency.
- Credit assignment via shot tags.
- Multi-agent: non-stationarity, iterated best response, cycling in self-play.

**Validation**
- Drills as unit tests for behavior; scripted drills isolate skills from decisions.
- Distribution shift (3v3 tuning didn't carry over to 5v5).
- Benchmarks from real data.
- Checking visuals as well as numbers: GIFs caught bugs the numbers hid (the wide drift after the corner, the run along the baseline, the crossover ping-pong).

## 9. Bugs found and fixed (useful stories)

**Days 1-5**
- **Cutters ran into their own defender:** the look-ahead was too short at low speed; now at least 5 ft.
- **A deflector instantly grabbed his own tip:** added a reaction block.
- **Screeners vibrated (±0.14 ft), so screens never registered as set:** fixed with the d/dt speed cap.
- **Defenders overshot and screened their own teammates:** fixed with mirroring, teammate avoidance, less shading near the ball, and reading speed along the man's direction every tick.
- **Switches flip-flopped:** added a cooldown (hysteresis).
- **The `integrate` default argument was bound at definition time, so calibrating `MAX_SPEED` didn't take effect:** it now defaults to None.
- **Crossover direction:** the ball travelled new hand to old hand, then teleported. That accidentally *protected* the ball; fixing it raised steals and forced a retune.
- **Steals during the shot gather:** half of all strips were mid-shot; shots are now excluded.
- **Test geometry:** passes leave from the hand, so distances must be measured from the release point.

**Day 6**
- **The driving line chased the defender across the court:** aiming at a point beside the defender's shoulder moved with him every tick; now a fixed 45° line relative to the rim. (30° ran into his chest.)
- **Drives during a shot:** the isolation fallback called the drive logic mid-shot; guarded.
- **Drifting wide after getting past:** when the defender recovered, the driver flipped back onto the 45° line; turning the corner is now latched.
- **"Beaten" was too loose:** hip to hip counted as beaten, so no defensive parameter could change the get-past rate; now 2 ft trailing.
- **Reflex off during drives:** locking the ball in the outside hand got 35-46% of drives stripped when the defender beat the driver to the spot.
- **Dribble speed never mattered:** a 6 ft target ("carrot") let arrive-braking cap the driver at ~18 ft/s; now 12 ft.
- **Forced crossover on every new drive:** after resets, 33% of isolations ended in steals; the reflex picks the hand now.
- **Reset pointed out of bounds:** "away from the rim" from the baseline is toward the baseline; resets now go toward the arc.
- **Crossover ping-pong:** backing out turned the handler's back on the defender, flipping sides every few ticks; resetting handlers face the rim and the reflex pauses 0.5 s.
- **The reflex pause blocked the first 0.4 s of every game** (`crossover_until` starts at −1); caught by tests.
- **Defenders crept constantly (45% of the time):** added the close-enough zone.

**Outside audit (Dec 26): six serious bugs, all fixed**
- **Reaction timer off by one since Day 3:** a read every n ticks really came every n + 1, so the documented 0.2 s was 0.3 s. Fixing it dropped the get-past rate from 42% to 0%, and the cushion went from 4.45 back to 3.0 ft: the 4.45 had been compensating for the bug. Lesson: a calibration can hide a bug.
- **Passes left the hand but were aimed from the body center,** missing by up to 1.26 ft; the pass-past-a-defender drill distances were off by about 0.6 ft.
- **The pass check started at the body center,** so a close on-ball defender blocked every lane in every direction (25 of 40 contained drives). It now starts at the hand and ignores defenders behind the release.
- **The rotator followed two different men:** his target used the helper's man, but facing, tracking and planting used his own. Now one shared `guarded_man`.
- **Counters were cut short:** the contained check judged the drive mid-crossover. Counters now restart the drive's clocks and the check waits for the crossover.
- **Resets from the left baseline went across the backboard** (an angle wraparound in `arctan2`). Resets now keep his side of the court.
- Each has a regression test.
- Audit claims pushed back on: the "isolation dropped from 0.86 to 0.44" compared two different metrics; the contested-three problem is about plays scoring too little more than about the shot model; the "skipped" tests do run under pytest.

## 10. Design decisions log

**Day 5 (hands)**
1. Two steps: first hands, ball-in-hand and drawing, then the mechanics.
2. Steals are a hazard rate from hand to ball ("tune if it isn't working").
3. The crossover takes 0.3 s for now; tune later.
4. The shot contest keeps **body** distance; hands are used for steals and deflections.
5. Reflex: dribble with the hand away from the defender; the crossover is a move.
6. Visuals: dribbled ball under the body; crossover ball shrinks and peeks out the front (drawing only); dribble ball drawn at 0.48 ft. Rejected: blocking crossovers at close range (steals rose to 12%).

**Day 6 (dribble moves)**
1. Exploit all three defender weaknesses, in stages: reaction time (stage 1: driving line, counter), freezing (stage 2: hesitation), wrong-way momentum (stage 3: fakes).
2. Drive side: attack the open side; dead center goes to the ball hand.
3. Moves are skills; choices are decision points with placeholder rules in `decisions.py`; drills call moves directly with scripted timing. (User's question "is this teaching too much?" led to this split.)
4. Fixed 45° driving line with a path-based cut-off (after the shoulder-aim version failed).
5. Calibration: tune the scripted drive drill to ~35% get-past against a set defender; check isolation points per possession (~0.92) as a held-out benchmark.
6. Tuning knob: defender technique. Predictive pursuit (lookahead τ) was tried and removed: it had no effect.
7. "Beaten" = at least 2 ft closer to the rim (trailing).
8. Random reaction times (0.1/0.2/0.3 s, mean 0.2), then tune the on-ball cushion: **tight man only**, to 4.45 ft.
9. Contained drives end with a choice: pull-up, pass or reset (placeholder order: pull-up ≥ 0.85 expected points, else pass, else reset).
10. Backboard drawn; shots from behind it heavily penalized (−3.0 logit); no layups from behind it.
11. Pass lanes measured from defenders' hands.
12. Shot flight animation for every shot (drawing only).
13. Less slide-y: close-enough zone for defenders (sim) plus feet (drawing).

**Dec 26 (audit and pivot)**
1. Keep 0.2 s as the intended reaction time; fix the timer.
2. Fix the six serious bugs; recalibrate only if the get-past rate leaves 25-50% (it did: 0%, so the cushion became 3.0 ft).
3. Freeze physics; spend the remaining time on interview topics through the play-calling coach.
