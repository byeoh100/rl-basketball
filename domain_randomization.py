"""
Coach step 6, part 3: domain randomization (Dec 31).

Train the RL coach on MIX-AND-MATCH defenses: every training possession draws
each defense setting on its own (on-ball cushion 2.5-5.5 ft, off-ball cushion
2.5-5.0 ft, sag 0-0.9, help yes/no, screen over/under/switch), so the coach
sees many defenses that are none of the three named ones. Same start (the
imitation student), same budget, beta 0 and 0.05. Then score it in the three
worlds of robustness.py next to the coaches trained on the three defenses.
Caveat, by design: the hybrid's settings fall inside the ranges, so any gain
there is partly COVERAGE: randomization widens what counts as familiar.
Run:  python domain_randomization.py   (writes media/domain_randomization_report.png, runs/ logs)
"""
from __future__ import annotations

import json
import time
from multiprocessing import Pool

import numpy as np

from imitation import ci, rulebook, score_table
from rl import RLConfig, code_version, evaluate, load_imitation, train, write_log
from robustness import WORLDS, load_policy, world_table
import torch
from paths import out

if __name__ == "__main__":
    t0 = time.time()
    tables = {"training world": score_table(1500)}
    for name, (settings, first, cache) in WORLDS.items():
        tables[name] = world_table(settings, first, cache)
    tr = tables["training world"]
    expert_tr = np.array([rulebook(c) for c in tr["clues"]])
    ref = load_imitation().eval()
    policies = {"imitation student": ref,
                "RL beta 0": load_policy("models/rl_policy_beta0.pt"),
                "RL beta 0.05": load_policy("models/rl_policy_beta0.05.pt")}
    with Pool(2) as pool:
        for beta in (0.0, 0.05):
            cfg = RLConfig(beta=beta, randomize_defense=True)
            t = time.time()
            policy, curve = train(cfg, pool, tr, expert_tr)          # learning curve: on the training world
            e = evaluate(policy, ref, tr, expert_tr)
            write_log(cfg, curve, {"points_sampled": float(e["sampled"].mean()),
                                   "points_greedy": float(e["greedy"].mean()), "kl": e["kl"],
                                   "agree_with_expert": float(e["agree"])}, time.time() - t)
            torch.save(policy.state_dict(), out(f"models/rl_policy_{cfg.name}.pt"))
            policies[f"RL beta {beta:g}, randomized"] = policy
            print(f"trained beta {beta:g} on mix-and-match defenses in {time.time() - t:.0f} s")

    order = ["imitation student", "RL beta 0", "RL beta 0, randomized", "RL beta 0.05", "RL beta 0.05, randomized"]
    report = {}
    for world, tb in tables.items():
        C, R = tb["clues"], tb["R"]
        v = {k: (policies[k].probs(C) * R).sum(1) for k in order}
        report[world] = {k: float(x.mean()) for k, x in v.items()}
        print(f"\n{world} ({len(R)} starts; best fixed play in hindsight {R.mean(0).max():.3f})")
        for k in order:
            line = f"  {k:26s} {v[k].mean():.3f}"
            if k.endswith("randomized"):
                plain = k.replace(", randomized", "")
                d = v[k] - v[plain]
                line += f"   vs {plain}: {d.mean():+.3f} +/- {ci(d):.3f}"
                report[world][k + " minus " + plain] = [float(d.mean()), float(ci(d))]
            print(line)
        if world == "new opponent (hybrid)":
            P = policies["RL beta 0, randomized"].probs(C).mean(0)
            from plays import PLAY_NAMES
            print("  RL beta 0, randomized calls: " + ", ".join(f"{PLAY_NAMES[a]} {100 * P[a]:.0f}%"
                                                             for a in np.argsort(-P)[:3]))
    with open("runs/domain_randomization.json", "w") as f:
        json.dump({"code_version": code_version(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "worlds": report},
                  f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    cols = ["#1D9E75", "#F0997B", "#D85A30", "#AFA9EC", "#534AB7"]
    worlds, w = list(tables), 0.15
    for i, (k, c) in enumerate(zip(order, cols)):
        ax.bar(np.arange(len(worlds)) + (i - 2) * w, [report[wd][k] for wd in worlds], w, color=c, label=k)
    ax.set_xticks(np.arange(len(worlds)), worlds)
    ax.set(ylabel="expected points per possession", ylim=(0.7, 1.0),
           title="Training on the three defenses (light) vs on mix-and-match defenses (dark)")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out("media/domain_randomization_report.png"), dpi=130)
    print(f"\nsaved media/domain_randomization_report.png ({time.time() - t0:.0f} s)")
