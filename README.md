# rl-basketball

A 5-on-5 half-court basketball simulator with NBA dimensions, and a play-calling coach trained on top of it. Each episode is one possession: the coach sees four clues about how the defense is set up, picks one of seven plays, and is rewarded with the possession's expected points.

![Pick and roll against tight man defense](media/play_pnr_vs_tight.gif)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

Run everything from the repo root; file paths are relative to it.

## How the coach is built

| Step | Script | What it does |
|---|---|---|
| Environment | `coach_env.py` | Gymnasium environment around the simulator |
| Throughput | `rollout_bench.py`, `batching_experiment.py` | Measures parallel rollouts and batched decisions |
| Surrogate model | `surrogate.py` | Predicts a play's expected points without simulating it |
| Imitation | `imitation.py` | Trains a policy to copy a hand-written rulebook |
| RL fine-tuning | `rl.py` | GRPO-style REINFORCE with a KL penalty toward the imitation policy |
| Robustness | `robustness.py` | Tests the coaches on noisier and unseen defenses |
| Domain randomization | `domain_randomization.py` | Trains against randomly mixed defensive settings |

Imitation needs the surrogate model, and RL needs both. Trained checkpoints are included, so each script can also be run on its own. Running one overwrites the files it generates.

## Results

Expected points per possession on 1,500 held-out starts:

| Coach | Points |
|---|---|
| Imitation policy | 0.819 |
| Always pick and roll left (best single play) | 0.878 |
| RL, no KL penalty | 0.918 |
| Surrogate model, picking the best predicted play | 0.939 |

Against a defense never seen in training, that RL coach drops to 0.793. Training with domain randomization raises it to 0.878.

## Layout

| Path | Contents |
|---|---|
| `*.py` | Simulator, coach, demos and tests |
| `media/` | GIFs and report images |
| `models/` | Trained checkpoints (`.pt`) |
| `eval/` | Cached scores of every play on the held-out starts |
| `runs/` | One JSON log per training run or evaluation |

The simulator core is `state.py`, `physics.py`, `ball.py`, `shot.py`, `defense.py`, `moves.py`, `decisions.py`, `plays.py` and `sim.py`. To see it in motion, run `demo_plays.py`, `drill_gifs.py` or `scenario_gifs.py`.

[PROJECT_NOTES.md](PROJECT_NOTES.md) covers the design decisions, calibration, results and known issues.
