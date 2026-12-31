"""
Coach step 6: evaluation and robustness (Dec 30-31).

  1. Is the RL result luck?  Retrain beta 0 with 5 seeds and report the spread.
     Every seed starts from the same imitation checkpoint (that is the point of
     fine-tuning), so what varies is the play sampling and the training starts.
     Seed 0 must reproduce step 5's run exactly (a reproducibility check).
  2. Distribution shift: score every coach in two worlds it never trained in
       noisier world   the same three defenses, twice the variation in on-ball
                       cushion, off-ball cushion and sag (clues overlap more)
       new opponent    "hybrid": tight man on the ball, sagging man off it,
                       a defense never seen in training (out of distribution)
  4. Config and logs: each training run writes runs/rl_<name>.json (rl.py).
Every world is scored the same way as before: all 7 plays from each start with
the same randomness, so a coach's value is exact given the starts.
Run:  python robustness.py   (writes media/robustness_report.png, runs/robustness.json)
"""
from __future__ import annotations

import json
import os
import time
from multiprocessing import Pool

import numpy as np
import torch

from coach_env import CUSHION_SPREAD, OFF_BALL_SPREAD, SAG_SPREAD, CoachEnv
from imitation import Policy, ci, rulebook, score_table
from plays import PLAY_NAMES
from rl import RLConfig, code_version, evaluate, load_imitation, train, write_log
from surrogate import Surrogate
from paths import out

N_PLAYS = len(PLAY_NAMES)
N_SEEDS = 5
WORLDS = {  # name: (CoachEnv settings, first seed, cache file)
    "noisier world": (dict(cushion_spread=2 * CUSHION_SPREAD, sag_spread=2 * SAG_SPREAD,
                           off_ball_spread=2 * OFF_BALL_SPREAD), 80000, "eval/eval_noisier.npz"),
    "new opponent (hybrid)": (dict(scheme_id=3), 90000, "eval/eval_hybrid.npz"),
}


def all_plays(job: tuple[int, dict]):
    seed, settings = job
    env, row = CoachEnv(**settings), []
    for a in range(N_PLAYS):
        obs, info = env.reset(seed=seed)
        row.append(env.step(a)[1])
    return obs, row, info["scheme_id"]


def world_table(settings: dict, first_seed: int, cache: str, n: int = 1000, pool: Pool | None = None) -> dict:
    """All 7 plays from n starts of a world, cached to a file. Builds the file if it's missing (with its own
    2 processes if no pool is given)."""
    if os.path.exists(cache):
        return dict(np.load(cache))
    jobs = [(first_seed + i, settings) for i in range(n)]
    if pool is None:
        with Pool(2) as own:
            rows = own.map(all_plays, jobs, chunksize=20)
    else:
        rows = pool.map(all_plays, jobs, chunksize=20)
    os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
    t = {"clues": np.array([o[0] for o in rows], dtype=np.float32), "R": np.array([o[1] for o in rows]),
         "scheme": np.array([o[2] for o in rows])}
    np.savez(out(cache), **t)
    return t


def load_policy(path: str) -> Policy:
    p = Policy(np.zeros(4), np.ones(4))
    p.load_state_dict(torch.load(path, weights_only=True))
    return p.eval()


if __name__ == "__main__":
    t0 = time.time()
    tables = {"training world": score_table(1500)}
    with Pool(2) as pool:
        for name, (settings, first, cache) in WORLDS.items():
            tables[name] = world_table(settings, first, cache, pool=pool)
        print(f"scored the new worlds in {time.time() - t0:.0f} s")

        # 1. five seeds of beta 0, judged on the training world's held-out starts
        tr = tables["training world"]
        expert_tr = np.array([rulebook(c) for c in tr["clues"]])
        ref = load_imitation().eval()
        previous = load_policy("models/rl_policy_beta0.pt")
        prev_points = evaluate(previous, ref, tr, expert_tr)["sampled"].mean()
        seed_policies = []
        for seed in range(N_SEEDS):
            cfg = RLConfig(beta=0.0, seed=seed)
            t = time.time()
            policy, curve = train(cfg, pool, tr, expert_tr)
            e = evaluate(policy, ref, tr, expert_tr)
            write_log(cfg, curve, {"points_sampled": float(e["sampled"].mean()),
                                   "points_greedy": float(e["greedy"].mean()), "kl": e["kl"],
                                   "agree_with_expert": float(e["agree"])}, time.time() - t)
            torch.save(policy.state_dict(), out(f"models/rl_policy_{cfg.name}.pt"))
            seed_policies.append(policy)
            print(f"  beta 0, seed {seed}: {e['sampled'].mean():.3f} held-out points, KL {e['kl']:.2f} "
                  f"({time.time() - t:.0f} s)")
    print(f"seed 0 reproduces step 5's run: {prev_points:.4f} before, "
          f"{evaluate(seed_policies[0], ref, tr, expert_tr)['sampled'].mean():.4f} now")

    # 2. every coach in every world
    sur = Surrogate(np.zeros(4), np.ones(4))
    sur.load_state_dict(torch.load("models/surrogate.pt", weights_only=True))
    beta05 = load_policy("models/rl_policy_beta0.05.pt")
    single = tables["training world"]["R"].mean(0).argmax()      # the best fixed play where we trained
    coaches = ["rulebook expert", "always " + PLAY_NAMES[single], "imitation student", "RL beta 0.05",
               "RL beta 0 (5 seeds)", "surrogate coach"]
    report = {}
    for world, tb in tables.items():
        C, R = tb["clues"], tb["R"]
        rows = np.arange(len(R))
        expert = np.array([rulebook(c) for c in C])
        value = lambda P: (P * R).sum(1)
        seeds = np.array([value(p.probs(C)) for p in seed_policies])          # seeds x starts
        v = {"rulebook expert": R[rows, expert], "always " + PLAY_NAMES[single]: R[:, single],
             "imitation student": value(ref.probs(C)), "RL beta 0.05": value(beta05.probs(C)),
             "RL beta 0 (5 seeds)": seeds.mean(0), "surrogate coach": R[rows, sur.all_plays(C).argmax(1)]}
        hindsight = R.mean(0).argmax()
        report[world] = {"starts": len(R), "best fixed play here (hindsight)": [PLAY_NAMES[hindsight], float(R[:, hindsight].mean())],
                         "coaches": {k: float(x.mean()) for k, x in v.items()},
                         "RL beta 0 seeds": [float(s.mean()) for s in seeds],
                         "RL beta 0 vs imitation student": [float((v["RL beta 0 (5 seeds)"] - v["imitation student"]).mean()),
                                                            float(ci(v["RL beta 0 (5 seeds)"] - v["imitation student"]))],
                         "RL beta 0 vs always the fixed play": [float((v["RL beta 0 (5 seeds)"] - R[:, single]).mean()),
                                                                float(ci(v["RL beta 0 (5 seeds)"] - R[:, single]))]}
        print(f"\n{world} ({len(R)} starts; best fixed play in hindsight: {PLAY_NAMES[hindsight]} "
              f"{R[:, hindsight].mean():.3f})")
        for k in coaches:
            extra = ""
            if k.startswith("RL beta 0 "):
                s = seeds.mean(1)
                extra = f"   seeds {s.min():.3f}-{s.max():.3f}"
            print(f"  {k:28s} {v[k].mean():.3f}{extra}")
        for k in ("RL beta 0 vs imitation student", "RL beta 0 vs always the fixed play"):
            d, w = report[world][k]
            print(f"  {k:36s} {d:+.3f} +/- {w:.3f}")
        if world == "new opponent (hybrid)":
            for name, P in [("imitation student", ref.probs(C)), ("RL beta 0, seed 0", seed_policies[0].probs(C))]:
                avg = P.mean(0)
                print(f"  {name} calls: " + ", ".join(f"{PLAY_NAMES[a]} {100 * avg[a]:.0f}%" for a in np.argsort(-avg)[:3]))
            print("  every play here: " + ", ".join(f"{PLAY_NAMES[a]} {R[:, a].mean():.3f}" for a in np.argsort(-R.mean(0))))

    os.makedirs("runs", exist_ok=True)
    with open("runs/robustness.json", "w") as f:
        json.dump({"code_version": code_version(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "worlds": report}, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    cols = ["#B4B2A9", "#888780", "#1D9E75", "#7F77DD", "#D85A30", "#444441"]
    worlds = list(tables)
    w = 0.13
    for i, (k, c) in enumerate(zip(coaches, cols)):
        x = np.arange(len(worlds)) + (i - 2.5) * w
        ax.bar(x, [report[wd]["coaches"][k] for wd in worlds], w, color=c, label=k)
        if k.startswith("RL beta 0 "):
            for xi, wd in zip(x, worlds):
                s = report[wd]["RL beta 0 seeds"]
                ax.plot([xi, xi], [min(s), max(s)], color="#2C2C2A", lw=1.2)
    ax.set_xticks(np.arange(len(worlds)), worlds)
    ax.set(ylabel="expected points per possession", title="Every coach in the world it trained in, and two it didn't",
           ylim=(0.4, 1.1))
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out("media/robustness_report.png"), dpi=130)
    print(f"\nsaved media/robustness_report.png and runs/ logs ({time.time() - t0:.0f} s in all)")
