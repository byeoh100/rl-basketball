# rl-basketball

A 5-on-5 half-court basketball simulator and a play-calling agent trained on it: learned world-model surrogate, imitation learning (SFT analog), GRPO-style reinforcement learning, and out-of-distribution robustness testing.

Each episode is one possession. The coach observes four static floor-geometry clues about how the defense sets up (never the scheme label), selects 1 of 7 plays, and receives the possession's expected points at release (`make_chance × shot_value`, or `0` on turnovers).

**[Try the interactive explorer](https://byeoh100.github.io/rl-basketball/explorer/)** — inspect live PyTorch MLP probabilities running in the browser, drag the four clue sliders to probe decision boundaries, and replay all 7 plays from the same starting seed.

![Play-Calling Coach explorer](explorer/screenshot.png)

## Results

Expected points per possession on frozen held-out starts with common random numbers across all 7 plays (`1,500` starts in the training world; `1,000` each in the noisier and hybrid worlds). Deterministic coaches (`Rulebook`, `Always PnR left`, `Surrogate`) are evaluated greedily; policy networks (`Imitation`, `RL`) are reported as exact expected value under their output distribution `Σ π(a|s)·EP(s,a)` (with 0.2 label smoothing, the imitation student scores `0.809` greedy vs. `0.819` sampled).

| Coach | Training world (n=1,500) | Noisier world (n=1,000) | Unseen hybrid (n=1,000) |
|---|---:|---:|---:|
| Rulebook expert (hand-written coaching rules) | 0.809 | 0.817 | 0.847 |
| Always pick and roll left (best fixed play in training) | 0.878 | 0.836 | 0.827 |
| Imitation student (99.8% greedy agreement, label smoothing 0.2) | 0.819 | 0.817 | 0.839 |
| **RL coach, β = 0** (5 seeds: 0.918–0.922) | **0.920** | 0.836 | 0.791 |
| RL coach, KL anchor (β = 0.05) | 0.862 | 0.835 | 0.841 |
| **RL coach, mix-and-match defenses (β = 0)** | **0.919** | 0.838 | **0.878** |
| **Surrogate coach** (supervised world model, greedy) | **0.939** | **0.900** | `<from runs/robustness.json>` |

Key findings:

- **RL fixes bad demonstrations (+0.101 ± 0.016 over the student):** Starting from a flawed rulebook (worse than always running pick and roll left), GRPO-style RL dropped both broken rules—the backdoor cut vs. tight man (38% turnovers) and pick-and-pop vs. sagging man—and beat every fixed play by `+0.042`.
- **Unanchored RL breaks under OOD shift, and KL anchoring only helps when the prior does:** On an unseen hybrid defense (tight on-ball, sagging off-ball), standard RL extrapolated its switch-defense isolation region (calling isolation 93% of the time) and finished last (`0.791`). KL anchoring (`0.841`) helped here specifically because the rulebook's sag-first precedence (`0.847`) happened to pick a reasonable play in that corner.
- **Domain randomization fixes covered OOD regions, but structured models extrapolate further:** Training RL on mix-and-match defenses (independently sampled cushions, sag, help, and screen rules) made it the best coach on the hybrid defense (`0.878`) at zero cost on the original three (`0.919`). In the noisier world (2× spreads outside the randomized ranges), both RL models dropped to `0.836–0.838`, while the supervised surrogate—trained only on the 3-scheme world with L2 regularization—still scored `0.900`.

<p>
<img src="media/rl_report.png" width="49%" alt="RL learning curves and KL drift across beta values">
<img src="media/robustness_report.png" width="49%" alt="Coach performance across training, noisier, and hybrid worlds">
</p>

## System & Pipeline

| Stage | Implementation | Measured result |
|---|---|---|
| **Simulator** | 5-on-5 half-court physics at `0.1 s` ticks: Reynolds steering, inverse-mass collisions, hand-reach steals/deflections, screens, help/rotation, logistic shot model | Matches NBA combine benchmarks (`3.3 s` 3/4-court sprint, `11.1 s` lane agility); Markov `GameState` with in-state RNG for exact replay |
| **1. Environment** | `CoachEnv` (`gymnasium.Env`), 4 static clues, jittered formations + per-possession defense spreads | Schemes 91% identifiable by kNN; clues beat best fixed play by `+0.064 ± 0.030` on a 400-start check |
| **2. Rollout speed** | Profiling (`np.linalg.norm` → `math.hypot`), `AsyncVectorEnv` (`SAME_STEP`), batched policy inference curve | `26 → 38` poss/s single-core, `1.8×` on 2 cores (`65` poss/s); MLP throughput plateaus near batch 128 (`23×`), confirming rollouts are CPU-sim-bound |
| **3. Surrogate** | PyTorch MLP predicting `P(2pt, 3pt, TO)` + conditional make chances (soft BCE on release probabilities); analytical gradient verified vs. autograd | Calibration error ~2 pts; `0.53 µs`/pred batched (~15,000× faster than sim); `0.939` EP in training world, `0.900` in noisier world |
| **4. Imitation** | Behavior cloning of a hand-written rulebook with `0.2` label smoothing to preserve exploration entropy for RL | `90%` agreement at 50 demos, `99.8%` at 5,000; entropy `0.79` vs. `0.02` unsmoothed |
| **5. RL (GRPO-style)** | Groups of 8 sampled plays per seed (distinct plays simulated once), group-mean baseline `r - mean(r)`, exact 7-action KL penalty to the student, 20k possession budget | `0.819 → 0.920` (`β = 0`), `0.862` (`β = 0.05`), `0.823` (`β = 0.5`) |
| **6. Robustness** | 5-seed training (`β = 0`), JSON run logs + git commit tracking, 2 OOD test worlds, mix-and-match domain randomization | Seed spread `0.918–0.922`, exact seed-0 reproduction; hybrid `0.791 → 0.878` after randomization |

Additional plots: [batching](media/batching_curve.png) · [surrogate](media/surrogate_report.png) · [imitation](media/imitation_report.png) · [domain randomization](media/domain_randomization_report.png).

## Takeaways

- **Prediction error isn't decision quality.** The surrogate's RMSE (`0.296` vs. `0.328` mean baseline) looks modest because single-possession outcomes are noisy, yet evaluating its argmax calls in the real simulator yields the highest scores (`0.939` / `0.900`).
- **Imitation is capped by its expert, and exploration must be preserved for RL.** More demonstrations copy mistakes more faithfully; raising label smoothing from `0.1` to `0.2` cut zero-signal all-identical GRPO groups from `46%` to `22%`.
- **KL regularization is only as robust as its reference prior.** Anchoring protects against OOD collapse only where the reference policy behaves sensibly; otherwise, data/environment coverage via domain randomization is required.
- **Model-based structure generalizes better than unregularized policy gradients under covariate shift.** Predicting outcome structure across all 7 plays with weight decay extrapolated cleanly to the noisier world (`0.900`), while unregularized RL overfit its decision boundaries (`0.836`).
- **Simulator validation matters.** Randomized environment rollouts caught a mid-shot passing bug, and fixing a defender reaction-timer off-by-one revealed that a previously calibrated on-ball cushion (`4.45 ft`) had been masking slower defenders (`3.0 ft` after the fix).

## Limitations

- **Single-step contextual bandit:** One play call per possession; multi-step temporal credit assignment and compounding imitation error are out of scope in v1.
- **Identical players:** No player-specific speed, size, or shooting ratings, so defensive switches create no mismatch.
- **Uncalibrated shot model:** Offense scores below NBA averages (e.g., tight-man isolation at `0.56` EP vs. `~0.92` NBA), and the placeholder logistic contest weight is weak; fitting the shot model to tracking data is future work.

## Reproduce

```bash
pip install -r requirements.txt          # PyTorch from PyPI
python -m pytest -q                      # 100 tests

python surrogate.py 2000                 # step 3: train surrogate model
python imitation.py                      # step 4: train cloned student
python rl.py                             # step 5: GRPO fine-tuning (~7 min on 2 cores)
python robustness.py                     # step 6: 5 seeds + OOD eval (~12 min)
python domain_randomization.py           # step 6: mix-and-match defense training
python export_explorer.py                # export browser explorer dataset
python -m http.server -d explorer        # open http://localhost:8000