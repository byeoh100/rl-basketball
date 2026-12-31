"""
RL trained inside the surrogate, scored in the real sim (audit follow-up, Dec 31).

The question Goodhart's law asks of every learned simulator: if you optimize a
policy against the model instead of the world, does it learn to exploit the
model's mistakes? Same GRPO-style training as rl.py, but each sampled play
scores the surrogate's PREDICTED expected points (step 3's model), so no
possession is simulated. Then every policy is scored two ways on the same
held-out starts:
  predicted  what the surrogate believes the policy scores  (sum of pi x predicted)
  real       what it actually scores in the simulator        (sum of pi x real)
The gap (predicted - real) is how far the policy's own training signal misleads it.
Runs: beta 0 and 0.05 at the usual budget (20,000 predictions, the same number of
updates as a real-sim run), and beta 0 at 5x the budget (more optimization pressure).
Run:  python surrogate_rl.py   (writes models/rl_policy_*_in_surrogate.pt, runs/surrogate_rl.json)
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from imitation import ci, rulebook, score_table
from paths import out
from rl import RLConfig, code_version, evaluate, load_imitation, load_surrogate, train, write_log
from robustness import WORLDS, load_policy, world_table

RUNS = [RLConfig(beta=0.0, reward="surrogate"), RLConfig(beta=0.05, reward="surrogate"),
        RLConfig(beta=0.0, reward="surrogate", budget=100000, seed_spacing=125000)]


def label(cfg: RLConfig) -> str:
    return f"beta {cfg.beta:g}, {cfg.budget // 1000}k predictions"


if __name__ == "__main__":
    tables = {"training world": score_table(1500)}
    for name, (settings, first, cache) in WORLDS.items():
        tables[name] = world_table(settings, first, cache)
    tr = tables["training world"]
    expert_tr = np.array([rulebook(c) for c in tr["clues"]])
    ref, sur = load_imitation().eval(), load_surrogate()

    policies = {}
    for cfg in RUNS:
        t = time.time()
        policy, curve = train(cfg, None, tr, expert_tr)          # curve: REAL held-out points while training
        e = evaluate(policy, ref, tr, expert_tr)
        write_log(cfg, curve, {"points_sampled": float(e["sampled"].mean()), "points_greedy": float(e["greedy"].mean()),
                               "kl": e["kl"], "agree_with_expert": float(e["agree"])}, time.time() - t)
        torch.save(policy.state_dict(), out(f"models/rl_policy_{cfg.name}.pt"))
        policies[label(cfg)] = policy
        print(f"trained {label(cfg)} in the surrogate: {time.time() - t:.0f} s")

    compare = {"RL in the real sim, beta 0": load_policy("models/rl_policy_beta0.pt"),
               "RL in the real sim, beta 0.05": load_policy("models/rl_policy_beta0.05.pt")}
    report = {}
    for world, tb in tables.items():
        C, R = tb["clues"], tb["R"]
        rows, pred = np.arange(len(R)), sur.all_plays(C)
        print(f"\n{world}: predicted by the surrogate vs real (expected points per possession)")
        report[world] = {}
        sc = pred.argmax(1)
        lines = [("surrogate coach (greedy on predictions)", np.eye(7)[sc])]
        lines += [(f"RL in the surrogate, {k}", p.probs(C)) for k, p in policies.items()]
        lines += [(k, p.probs(C)) for k, p in compare.items()]
        for name, P in lines:
            p_val, r_val = (P * pred).sum(1), (P * R).sum(1)
            gap = p_val - r_val
            report[world][name] = {"predicted": float(p_val.mean()), "real": float(r_val.mean()),
                                   "gap": [float(gap.mean()), float(ci(gap))]}
            print(f"  {name:48s} predicted {p_val.mean():.3f}  real {r_val.mean():.3f}  "
                  f"gap {gap.mean():+.3f} +/- {ci(gap):.3f}")
        base = (compare["RL in the real sim, beta 0"].probs(C) * R).sum(1)
        for k, p in policies.items():
            d = (p.probs(C) * R).sum(1) - base
            report[world][f"RL in the surrogate, {k}"]["real_vs_real_sim_RL"] = [float(d.mean()), float(ci(d))]
            print(f"  real: surrogate-trained ({k}) minus real-sim-trained beta 0: {d.mean():+.3f} +/- {ci(d):.3f}")
    with open(out("runs/surrogate_rl.json"), "w") as f:
        json.dump({"code_version": code_version(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "worlds": report}, f, indent=1)
    print("\nsaved runs/surrogate_rl.json")
