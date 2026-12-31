"""
One evaluation table for every coach (audit, Dec 31).

Before this, some coaches were scored by their most likely play (greedy: the
rulebook, the surrogate coach) and others by sampling their probabilities (the
students and RL coaches), in different scripts. Here every coach is scored
BOTH ways on the same frozen held-out starts, in all three worlds, each with a
paired 95% range against always calling pick and roll left (the best single
play in the training world). Paired: same starts, same luck, so the range is
about the coaches, not the possessions.
  greedy   always call the most likely play: what you'd deploy
  sampled  call each play with its probability: what the policy itself is
Run:  python evaluate_all.py   (writes runs/evaluation.json, media/evaluation_table.md, media/evaluation_report.png)
"""
from __future__ import annotations

import json
import time

import numpy as np

from imitation import ci, rulebook, score_table
from paths import out
from plays import PLAY_NAMES
from rl import code_version, load_surrogate
from robustness import WORLDS, load_policy, world_table

BASE_PLAY = 0                                   # pick and roll left: the best single play in the training world
POLICIES = [  # name, model files (several = seeds: averaged per start), group
    ("Imitation student", ["imitation_policy"], "copies the rulebook"),
    ("RL, beta 0 (5 seeds)", ["rl_policy_beta0"] + [f"rl_policy_beta0_seed{k}" for k in range(1, 5)], "RL in the real sim"),
    ("RL, beta 0.05", ["rl_policy_beta0.05"], "RL in the real sim"),
    ("RL, beta 0.5", ["rl_policy_beta0.5"], "RL in the real sim"),
    ("RL, beta 0, mix-and-match", ["rl_policy_beta0_randomized"], "domain randomization"),
    ("RL, beta 0.05, mix-and-match", ["rl_policy_beta0.05_randomized"], "domain randomization"),
    ("RL inside the surrogate, beta 0", ["rl_policy_beta0_in_surrogate"], "trained on predictions"),
    ("RL inside the surrogate, beta 0.05", ["rl_policy_beta0.05_in_surrogate"], "trained on predictions"),
]


def scores(tables: dict) -> dict:
    sur = load_surrogate()
    models = {name: [load_policy(f"models/{f}.pt") for f in files] for name, files, _ in POLICIES}
    result = {}
    for world, tb in tables.items():
        C, R = tb["clues"], tb["R"]
        rows = np.arange(len(R))
        base = R[:, BASE_PLAY]
        def entry(greedy, sampled, extra=None):
            e = {}
            for how, v in (("greedy", greedy), ("sampled", sampled)):
                d = v - base
                e[how] = {"points": float(v.mean()), "vs_base": [float(d.mean()), float(ci(d))]}
            return e | (extra or {})
        rule = R[rows, [rulebook(c) for c in C]]
        surp = R[rows, sur.all_plays(C).argmax(1)]
        w = {"Always pick and roll left": entry(base, base),
             "Rulebook expert": entry(rule, rule),
             "Surrogate coach": entry(surp, surp)}
        for name, ms in models.items():
            Ps = [m.probs(C) for m in ms]
            g = np.mean([R[rows, P.argmax(1)] for P in Ps], 0)
            s = np.mean([(P * R).sum(1) for P in Ps], 0)
            extra = {"seeds_sampled": [float((P * R).sum(1).mean()) for P in Ps]} if len(Ps) > 1 else None
            w[name] = entry(g, s, extra)
        best = int(R.mean(0).argmax())
        w["_best_single_play"] = [PLAY_NAMES[best], float(R[:, best].mean())]
        w["_starts"] = int(len(R))
        result[world] = w
    return result


def markdown(res: dict) -> str:
    worlds = list(res)
    names = [k for k in res[worlds[0]] if not k.startswith("_")]
    head = "| Coach | " + " | ".join(f"{w} ({res[w]['_starts']:,} starts)" for w in worlds) + " |\n|---|" + "---|" * len(worlds)
    rows = []
    for n in names:
        cells = []
        for w in worlds:
            e = res[w][n]
            g, s = e["greedy"], e["sampled"]
            d, r = g["vs_base"]
            same = abs(g["points"] - s["points"]) < 0.0005
            cells.append(f"{g['points']:.3f}" + ("" if same else f" / {s['points']:.3f}")
                         + ("" if n == "Always pick and roll left" else f" ({d:+.3f} ± {r:.3f})"))
        rows.append(f"| {n} | " + " | ".join(cells) + " |")
    return (head + "\n" + "\n".join(rows) + "\n\nExpected points per possession. Greedy (most likely play) first; "
            "where sampling the coach's probabilities scores differently, that follows after a slash. In brackets: "
            "greedy minus always pick and roll left, same starts, 95% range.\n")


if __name__ == "__main__":
    tables = {"training world": score_table(1500)}
    for name, (settings, first, cache) in WORLDS.items():
        tables[name] = world_table(settings, first, cache)
    res = scores(tables)
    md = markdown(res)
    print(md)
    with open(out("media/evaluation_table.md"), "w") as f:
        f.write(md)
    with open(out("runs/evaluation.json"), "w") as f:
        json.dump({"code_version": code_version(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "worlds": res}, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = ["Rulebook expert", "Always pick and roll left", "Imitation student", "RL, beta 0.05", "RL, beta 0 (5 seeds)",
            "RL, beta 0, mix-and-match", "RL inside the surrogate, beta 0", "Surrogate coach"]
    cols = ["#B4B2A9", "#888780", "#1D9E75", "#AFA9EC", "#D85A30", "#534AB7", "#E8A33D", "#444441"]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    worlds, wd = list(res), 0.1
    for i, (k, c) in enumerate(zip(show, cols)):
        x = np.arange(len(worlds)) + (i - (len(show) - 1) / 2) * wd
        ax.bar(x, [res[w][k]["greedy"]["points"] for w in worlds], wd, color=c, label=k)
    ax.set_xticks(np.arange(len(worlds)), worlds)
    ax.set(ylabel="expected points per possession (greedy)", ylim=(0.7, 1.0),
           title="Every coach on the same held-out starts, in the world it trained in and two it didn't")
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out("media/evaluation_report.png"), dpi=130)
    print("saved runs/evaluation.json, media/evaluation_table.md, media/evaluation_report.png")
