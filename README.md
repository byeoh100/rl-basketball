# rl-basketball

**A 5-on-5 basketball simulator and a play-calling agent trained on it: imitation learning, then GRPO-style reinforcement learning, then robustness tests against defenses it never saw, and a test of what happens when the agent trains inside a learned model of the simulator instead.**

The agent sees four clues about how the defense sets up and calls one of seven plays. It starts by copying a hand-written coaching rulebook, improves by trial and error in the simulator, and is then tested on a noisier world and an unseen "hybrid" defense, where it breaks until trained on randomized defenses.

**[Try the interactive explorer](https://byeoh100.github.io/rl-basketball/explorer/)**: pick a defense, see how three trained coaches call it, drag the clues to watch their decisions change, and replay any of the seven plays from the same starting moment with the same luck.

![The coach explorer: a tight-man possession mid-replay, each coach's play probabilities, and the points each play actually scored from this start](explorer/screenshot.png)

## Results

Expected points per possession, every coach scored on the same held-out starts with the same random seeds, calling its most likely play. In brackets: the difference from always calling pick and roll left (the best single play in training), paired by start, with a 95% range.

| Coach | Training world (1,500 starts) | Noisier world (1,000) | Unseen hybrid defense (1,000) |
|---|---|---|---|
| Always pick and roll left | 0.878 | 0.842 | 0.827 |
| Rulebook expert (coaching advice) | 0.809 (−0.069 ± 0.020) | 0.820 (−0.022 ± 0.022) | 0.847 (+0.020 ± 0.007) |
| Imitation student (copies the rulebook) | 0.809 (−0.069 ± 0.020) | 0.821 (−0.022 ± 0.022) | 0.846 (+0.019 ± 0.007) |
| **RL coach** (5 seeds) | **0.922 (+0.044 ± 0.013)** | 0.844 (+0.001 ± 0.019) | **0.792 (−0.035 ± 0.026)** |
| RL coach with a KL anchor (β = 0.05) | 0.864 (−0.013 ± 0.015) | 0.840 (−0.002 ± 0.018) | 0.847 (+0.020 ± 0.007) |
| **RL coach, mix-and-match training** | 0.919 (+0.041 ± 0.014) | 0.845 (+0.003 ± 0.019) | **0.878 (+0.051 ± 0.009)** |
| RL coach trained inside the surrogate | 0.925 (+0.047 ± 0.014) | 0.855 (+0.012 ± 0.022) | 0.801 (−0.026 ± 0.026) |
| Surrogate coach (best predicted play) | **0.939 (+0.061 ± 0.014)** | **0.904 (+0.061 ± 0.025)** | 0.828 (+0.001 ± 0.023) |

Every coach scored both ways (most likely play, and sampling its probabilities), plus β = 0.5 and more: [media/evaluation_table.md](media/evaluation_table.md).

- **RL beat its own demonstrations by about 0.10** and every fixed play by 0.04, by dropping exactly the rulebook's two wrong rules: the backdoor cut against tight man (38% turnovers) and the pick and pop against sagging man. Five seeds land within 0.004 of each other.
- **It overfit its training world.** Against a defense it had never seen (tight on the ball, sagging off it) it called isolation 93% of the time and finished last.
- **The KL anchor's protection was luck of the reference.** The anchored coach did fine on the hybrid only because its calls there are exactly the rulebook's, and the rulebook happens to call a good play for that defense. An anchor protects you only where the reference policy is right.
- **Domain randomization fixed what it covered.** Training on randomly mixed defenses made the coach the best one against the hybrid, at no cost in the training world. It did not fix the noisier world, which extends beyond the randomized ranges.
- **The surrogate model's coach generalizes unevenly**: best of all in the noisier world (0.904), but no better than a fixed play against the hybrid.
- **Training inside the surrogate didn't exploit it in the training world**: the coach trained only on its predictions scored slightly *higher* in the real simulator than the one trained in the simulator (+0.008 ± 0.006), probably because predictions are a lower-noise reward. **The surrogate's overconfidence shows up out of distribution**: it overstates the unanchored coach's real score by 0.06 in the noisier world and 0.13 against the hybrid. A KL anchor cuts that gap by more than half.

## How it was built

| Step | What | Key result |
|---|---|---|
| Simulator | 5-on-5 half court at 0.1 s ticks: movement, passing, deflections, steals, screens, help defense, shot model | Movement calibrated to the NBA combine (3/4-court sprint 3.3 s, lane agility 11.1 s); defense calibrated on one benchmark, checked on another it was never tuned on |
| 1. Environment | Gymnasium env, one possession per episode; the three defenses vary so their clues overlap | Defense identifiable 91% from the clues; reading them is worth +0.06 points before any learning |
| 2. Fast rollouts | Profiling, vectorized environments, a measured batching curve | 26 → 38 possessions/s from profiling, 1.8× from 2 processes; policy throughput plateaus at batch 128 (23×); the simulator, not the network, is the bottleneck |
| 3. Surrogate | PyTorch model of each play's outcome type and make chance; gradient checked by hand | Calibration within about 2 points; a coach built on it gains +0.06; 15,000× faster than the sim (batched) |
| 4. Imitation | Behavior cloning of the rulebook, label smoothing to keep exploration for RL | 90% agreement from 50 demos, 99.8% from 5,000; same points as the expert (a perfect copy of a weak expert) |
| 5. RL | REINFORCE with a GRPO-style group baseline (8 plays per start, same seed) and a KL penalty to the imitation policy | 0.81 → 0.92; stronger anchors stay near the flawed rulebook |
| 6. Robustness | Seeds, run configs and JSON logs, distribution shift, domain randomization, RL inside the surrogate, one unified evaluation | The table above; retrained models reproduce byte for byte |

<p>
<img src="media/rl_report.png" width="49%" alt="RL learning curves for three KL weights">
<img src="media/evaluation_report.png" width="49%" alt="Every coach in three worlds">
</p>

More charts: [batching](media/batching_curve.png), [surrogate](media/surrogate_report.png), [imitation](media/imitation_report.png), [robustness](media/robustness_report.png), [domain randomization](media/domain_randomization_report.png).

## What it taught

- **Prediction error isn't decision quality.** The surrogate's error looked unimpressive (0.30 vs 0.33 for guessing the average) because most of what's left is each possession's luck; replaying its decisions in the real simulator is the test that matters.
- **Imitation can't beat its expert**, and more demonstrations only copy the mistakes more faithfully.
- **RL finds where demonstrations are wrong**, but only where it can explore: label smoothing kept about 18% probability off the expert's play so there was something to compare.
- **A KL anchor is only as good as its reference** where the agent is deployed. In RLHF the anchor guards against a flawed reward model; it can't guard against a flawed reference.
- **Domain randomization widens what counts as familiar**; it doesn't create robustness in directions you didn't randomize.
- **A learned simulator is trustworthy where it was trained.** Optimizing against it there was fine; outside that region its optimism grew, and the policy trained on it inherited the blind spot.
- **Validate the simulator itself**: randomized runs found a pass thrown mid-shot, a held-out benchmark showed that one calibrated parameter had been covering for a reaction-timer bug, and an outside audit found defenders that could start inside their man in the noisier world (fixed; it changed no conclusion).
- **The coach acts on the defense's shape.** Help and screen rules don't show in the four clues, and training with those rules drawn at random cost nothing in the training world: almost all the usable signal is in the geometry.

## Honest limitations

- **The simulator favors left-side plays** (+0.07 for both pick plays against tight man, +0.03 overall; it has a right-handed ball handler), and the RL coach exploits that: 90% of its calls against tight man go left. Learning that was correct for this simulator, but it's a simulator quirk, not basketball.
- All players are identical, so a defensive switch creates no mismatch; player ratings (speed, reach) are the first extension.
- The offense scores below NBA levels (isolation against tight man is 0.56 points per possession against an NBA average near 0.9); fitting the shot model to real data is future work.
- The RL budget counts distinct simulated plays, so the sharper unanchored policy (more repeated plays per group) gets more updates per budget than the anchored ones: part of the β comparison is a difference in training steps.
- Seed spread is measured only for the unanchored coach; JSON run logs exist from step 6 on (the step 5 β = 0.05 / 0.5 runs predate them).
- One decision per possession: no in-possession adjustments, so multi-step problems such as compounding imitation errors don't arise here.

## Run it

```bash
pip install -r requirements.txt       # PyTorch from PyPI
python -m pytest -q                   # 106 tests
python surrogate.py 2000              # step 3   (each writes its chart and model)
python imitation.py                   # step 4
python rl.py                          # step 5   (~7 min on 2 cores; logs in runs/)
python robustness.py                  # step 6   (~12 min)
python domain_randomization.py        # step 6, mix-and-match defenses
python surrogate_rl.py                # RL inside the surrogate (~1 min)
python evaluate_all.py                # the unified table above
python export_explorer.py             # data for the explorer
python -m http.server -d explorer     # then open http://localhost:8000
```

Key files: `coach_env.py` (environment), `plays.py` / `defense.py` / `ball.py` / `physics.py` (simulator), `surrogate.py`, `imitation.py`, `rl.py`, `robustness.py`, `domain_randomization.py`, `surrogate_rl.py`, `evaluate_all.py`, `explorer/`. Trained models are in `models/`, the held-out evaluation tables in `eval/`, charts and GIFs in `media/`, run logs in `runs/`. Design notes and every decision: [PROJECT_NOTES.md](PROJECT_NOTES.md).
