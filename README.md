# rl-basketball

**A 5-on-5 basketball simulator and a play-calling agent trained on it: imitation learning, then GRPO-style reinforcement learning, then robustness tests against defenses it never saw.**

The agent sees four clues about how the defense sets up and calls one of seven plays. It starts by copying a hand-written coaching rulebook, improves by trial and error in the simulator, and is then tested on a noisier world and an unseen "hybrid" defense, where it breaks until trained on randomized defenses.

**[Try the interactive explorer](https://byeoh100.github.io/rl-basketball/explorer/)**: pick a defense, see how three trained coaches call it, drag the clues to watch their decisions change, and replay any of the seven plays from the same starting moment with the same luck.

![The coach explorer: a tight-man possession, each coach's play probabilities, and the points each play actually scored from this start](explorer/screenshot.png)

## Results

Expected points per possession on 1,500 held-out starts (every play scored from each start with the same random seed; ± is a 95% range):

| Coach | Training world | Noisier world | Unseen hybrid defense |
|---|---|---|---|
| Rulebook expert (coaching advice) | 0.809 | 0.817 | 0.847 |
| Always pick and roll left (the best single play in training) | 0.878 | 0.836 | 0.827 |
| Imitation student (copies the rulebook, 99.8% agreement) | 0.819 | 0.817 | 0.839 |
| **RL coach** (5 seeds: 0.918–0.922) | **0.920** | 0.836 | **0.791** (worst) |
| RL coach with a KL anchor (β = 0.05) | 0.862 | 0.835 | 0.841 |
| **RL coach trained on mix-and-match defenses** | **0.919** | 0.838 | **0.878** (best) |

- **RL beat its own demonstrations by +0.10** (±0.016), and every fixed play by +0.04, by dropping exactly the rulebook's two wrong rules: the backdoor cut against tight man (38% turnovers) and the pick and pop against sagging man.
- **It overfit its training world.** Against a defense it had never seen (tight on the ball, sagging off it) it called isolation 93% of the time and finished last. The KL anchor, which cost points in training, protected it there.
- **Domain randomization fixed what it covered.** Training on randomly mixed defenses made it the best coach against the hybrid at no cost on the original defenses. It did not fix the noisier world, which extends beyond the randomized ranges.

## How it was built

| Step | What | Key result |
|---|---|---|
| Simulator | 5-on-5 half court at 0.1 s ticks: movement, passing, deflections, steals, screens, help defense, shot model | Movement calibrated to the NBA combine (3/4-court sprint 3.3 s, lane agility 11.1 s); defense calibrated on one benchmark, checked on another it was never tuned on |
| 1. Environment | Gymnasium env, one possession per episode; the three defenses vary so their clues overlap | Defense identifiable 91% from the clues; reading them is worth +0.06 points before any learning |
| 2. Fast rollouts | Profiling, vectorized environments, a measured batching curve | 26 → 38 possessions/s from profiling, 1.8× from 2 processes; policy throughput plateaus at batch 128 (23×) |
| 3. Surrogate | PyTorch model of each play's outcome type and make chance; gradient checked by hand | Calibration within ~2 points; a coach built on it gains +0.06; 15,000× faster than the sim (batched) |
| 4. Imitation | Behavior cloning of the rulebook, label smoothing to keep exploration for RL | 90% agreement from 50 demos, 99.8% from 5,000; same points as the expert (a perfect copy of a weak expert) |
| 5. RL | REINFORCE with a GRPO-style group baseline (8 plays per start, same seed) and a KL penalty to the imitation policy | 0.819 → 0.920; stronger anchors stay near the flawed rulebook |
| 6. Robustness | Seeds, run configs and JSON logs, distribution shift, domain randomization | Seed spread 0.004, exact reproduction; the results in the table above |

The charts for each step: [batching](media/batching_curve.png), [surrogate](media/surrogate_report.png), [imitation](media/imitation_report.png), [RL](media/rl_report.png), [robustness](media/robustness_report.png), [domain randomization](media/domain_randomization_report.png).

<p>
<img src="media/rl_report.png" width="49%" alt="RL learning curves for three KL weights">
<img src="media/robustness_report.png" width="49%" alt="Every coach in three worlds">
</p>

## What it taught

- **Prediction error isn't decision quality.** The surrogate's error looked unimpressive (0.30 vs 0.33 for guessing the average) because most of what's left is each possession's luck; replaying its decisions in the real simulator is the test that matters.
- **Imitation can't beat its expert**, and more demonstrations only copy the mistakes more faithfully.
- **RL finds where demonstrations are wrong**, but only where it can explore: label smoothing kept 18% probability off the expert's play so there was something to compare.
- **The KL anchor trades peak score for robustness**: in RLHF the reward model is the thing that's wrong, which is why the anchor is worth its cost there.
- **Domain randomization widens what counts as familiar**; it doesn't create robustness in directions you didn't randomize.
- **Validate the simulator itself**: randomized runs found a pass thrown mid-shot, and a held-out benchmark showed that one calibrated parameter had been covering for a reaction-timer bug.

## Honest limitations

- All players are identical, so a defensive switch creates no mismatch; player ratings (speed, reach) are the first extension.
- The offense scores below NBA levels (isolation against tight man is 0.56 points per possession against an NBA average near 0.9); fitting the shot model to real data is future work.
- One decision per possession: no in-possession adjustments, so multi-step problems such as compounding imitation errors don't arise here.

## Run it

```bash
pip install -r requirements.txt       # PyTorch from PyPI
python -m pytest -q                   # 100 tests
python surrogate.py 2000              # step 3   (each writes its chart and model)
python imitation.py                   # step 4
python rl.py                          # step 5   (~7 min on 2 cores; logs in runs/)
python robustness.py                  # step 6   (~12 min)
python domain_randomization.py        # step 6, part 3
python export_explorer.py             # data for the explorer
python -m http.server -d explorer     # then open http://localhost:8000
```

Key files: `coach_env.py` (environment), `plays.py` / `defense.py` / `ball.py` / `physics.py` (simulator), `surrogate.py`, `imitation.py`, `rl.py`, `robustness.py`, `domain_randomization.py`, `explorer/`. Trained models are in `models/`, the held-out evaluation tables in `eval/`, charts and GIFs in `media/`, run logs in `runs/`. Design notes and every decision: [PROJECT_NOTES.md](PROJECT_NOTES.md).
