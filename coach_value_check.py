"""
Is there anything for the coach to learn? (coach step 1 check, Dec 27)

Runs all 7 plays from each of N identical starts (same seed = common random
numbers, so plays are compared on the same situations), then judges three
coaches on held-out starts:
  - always the best single play (chosen on the training starts)
  - a coach told the scheme's NAME (best play per scheme, from training starts)
  - a coach reading the 4 clues (nearest-neighbour estimate of each play's value)
Result on Dec 27 (1,200 starts, 400 held out): best single play 0.859; scheme
name +0.026 +/- 0.029; clues +0.064 +/- 0.030 expected points per possession.
Run:  python coach_value_check.py [N]   (about 2 minutes for 1,200 on 2 cores)
"""
import sys
import time
from multiprocessing import Pool

import numpy as np

from coach_env import CoachEnv
from plays import PLAY_NAMES

N_PLAYS = len(PLAY_NAMES)


def all_plays_from(seed: int):
    env, rewards = CoachEnv(), []
    for a in range(N_PLAYS):
        obs, info = env.reset(seed=seed)       # the same start for every play
        rewards.append(env.step(a)[1])
    return obs, info["scheme_id"], rewards


def collect(n: int, first_seed: int = 20000):
    with Pool(2) as pool:
        res = pool.map(all_plays_from, range(first_seed, first_seed + n), chunksize=20)
    return (np.array([r[0] for r in res]), np.array([r[1] for r in res]), np.array([r[2] for r in res]))


def evaluate(X, S, R, n_train: int, k: int = 25) -> dict:
    tr = np.arange(len(X)) < n_train
    te = ~tr
    rows = np.arange(te.sum())

    def value(choice):
        return R[te][rows, choice]

    single = R[tr].mean(0).argmax()
    v_single = value(np.full(te.sum(), single))
    best_per_scheme = np.array([R[tr][S[tr] == s].mean(0).argmax() for s in range(3)])
    v_scheme = value(best_per_scheme[S[te]])
    Z = (X - X[tr].mean(0)) / X[tr].std(0)
    dist = ((Z[te][:, None, :] - Z[tr][None, :, :]) ** 2).sum(-1)
    nearest = np.argsort(dist, 1)[:, :k]
    v_clues = value(R[tr][nearest].mean(1).argmax(1))

    def gain(v):
        diff = v - v_single                     # paired: same starts, so the noise mostly cancels
        return f"{diff.mean():+.3f} +/- {1.96 * diff.std() / np.sqrt(len(diff)):.3f}"

    return {"best single play": f"{PLAY_NAMES[single]}, {v_single.mean():.3f}",
            "told the scheme's name": f"{v_scheme.mean():.3f} ({gain(v_scheme)})",
            f"reads the clues (k={k})": f"{v_clues.mean():.3f} ({gain(v_clues)})"}


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    t = time.time()
    X, S, R = collect(n)
    print(f"{n} starts x {N_PLAYS} plays in {time.time() - t:.0f} s")
    for name, v in evaluate(X, S, R, n_train=2 * n // 3).items():
        print(f"  {name:24s} {v}")
