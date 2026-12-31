"""
Data for the browser-based coach explorer (Dec 31): explorer/coach_explorer_data.json,
read by explorer/index.html. One JSON array, one record per line: first a record
of shared settings (plays, defenses, the coaches' weights, averages), then one
record per recorded start.

The browser can't run the Python sim, so this script runs it ahead of time:
  - 40 recorded starts for each of 5 defenses (tight man, sagging man, switch
    everything, the unseen hybrid, random mix-and-match), and from each start
    ALL 7 plays played out with the same luck; every player's and the ball's
    position every 2nd tick (the page interpolates), plus each play's result
  - the weights of three coaches' networks (the imitation student, RL beta 0,
    RL beta 0 trained on mix-and-match defenses), so the page computes their
    calls live, for any clues
  - each coach's average expected points per defense, from the large held-out
    tables (eval/eval_table.npz, eval/eval_hybrid.npz, and eval/eval_random.npz made here)
Run:  python export_explorer.py
View: open the hosted page, or serve the folder (python -m http.server -d explorer) and open
      http://localhost:8000 (browsers don't let a page opened as a plain file read its data file)
"""
from __future__ import annotations

import json
import os
from multiprocessing import Pool

import numpy as np
import torch

from coach_env import (CUSHION_SPREAD, OFF_BALL_SPREAD, POSITION_JITTER, SAG_SPREAD, CoachEnv)
from defense import SCHEME_NAMES
from imitation import (LOOSE_CUSHION, SAG_CUTOFF, TIGHT_CUSHION, rulebook, score_table)
from plays import PLAY_NAMES, call_play, run_play
from robustness import load_policy, world_table
from sim import tick
from state import Held, Loose, Pass, Team, ball_position

STARTS = 40
DEFENSES = [  # label, CoachEnv settings, first seed
    ("tight man", dict(scheme_id=0), 710000),
    ("sagging man", dict(scheme_id=1), 720000),
    ("switch everything", dict(scheme_id=2), 730000),
    ("hybrid (never seen in training)", dict(scheme_id=3), 740000),
    ("random mix-and-match", dict(randomize_defense=True), 750000),
]
COACHES = [("Imitation student (copies the rulebook)", "models/imitation_policy.pt"),
           ("RL coach", "models/rl_policy_beta0.pt"),
           ("RL coach, trained on mix-and-match defenses", "models/rl_policy_beta0_randomized.pt")]


def r1(x: float) -> float:
    return round(float(x), 1)


def frame(state) -> list:
    """[x, y] for the 10 players (offense 0-4, defense 5-9), then the ball [x, y, kind]."""
    out = []
    for p in state.players:
        out += [r1(p.pos[0]), r1(p.pos[1])]
    b = ball_position(state)
    kind = "h" if isinstance(state.ball, Held) else "p" if isinstance(state.ball, Pass) else "l"
    return out + [r1(b[0]), r1(b[1]), kind]


def record_start(job: tuple[str, dict, int]) -> dict:
    label, settings, seed = job
    env = CoachEnv(**settings)
    clues, info = env.reset(seed=seed)
    start = {"seed": seed, "clues": [round(float(c), 2) for c in clues],
             "settings": {"on_ball_cushion": r1(info["on_ball_distance"] or 0),
                          "off_ball_cushion": r1(info["cushion"] or 0),
                          "sag": round(float(info["max_sag"] or 0), 2),
                          "helps": info["helps"], "screen": info["screen"]},
             "plays": []}
    for a in range(len(PLAY_NAMES)):
        env.reset(seed=seed)
        s = env.state
        call_play(s, a)
        frames, k = [frame(s)], 0
        while not s.done:
            run_play(s)
            if s.done:
                break
            tick(s)
            k += 1
            if k % 2 == 0 or s.done:
                frames.append(frame(s))
        if frames[-1] != frame(s):
            frames.append(frame(s))
        r = s.result
        start["plays"].append({"frames": frames, "outcome": r.outcome.value, "points": int(r.points),
                               "ep": round(float(r.expected_points), 3), "shot_value": int(r.shot_value),
                               "make_chance": round(float(r.make_chance), 3),
                               "shooter": None if r.shot_value == 0 else int(s.ball.holder) if isinstance(s.ball, Held) else None,
                               "ticks": int(s.tick)})
    if settings.get("scheme_id") is not None:     # named defenses: settings are the scheme's draws
        start["settings"]["helps"] = start["settings"]["screen"] = None
    return start


def policy_json(path: str) -> dict:
    p = load_policy(path)
    sd = {k: v.numpy().round(5).tolist() for k, v in p.state_dict().items()}
    return {"mean": sd["mean"], "std": sd["std"],
            "layers": [[sd["net.0.weight"], sd["net.0.bias"]], [sd["net.2.weight"], sd["net.2.bias"]],
                       [sd["net.4.weight"], sd["net.4.bias"]]]}


def averages(policies: list, tables: dict) -> dict:
    """Average expected points per defense for each coach, the rulebook, and the best single play there."""
    out = {}
    for label, (C, R) in tables.items():
        rows = np.arange(len(R))
        row = {"starts": int(len(R)), "rulebook expert": float(R[rows, [rulebook(c) for c in C]].mean())}
        for name, p in policies:
            row[name] = float((p.probs(C) * R).sum(1).mean())
        best = int(R.mean(0).argmax())
        row["best single play"] = [PLAY_NAMES[best], float(R[:, best].mean())]
        out[label] = row
    return out


if __name__ == "__main__":
    jobs = [(label, settings, first + i) for label, settings, first in DEFENSES for i in range(STARTS)]
    with Pool(2) as pool:
        recorded = pool.map(record_start, jobs, chunksize=4)
        random_table = world_table(dict(randomize_defense=True), 95000, "eval/eval_random.npz", n=600, pool=pool)
    by_defense = {label: recorded[i * STARTS:(i + 1) * STARTS] for i, (label, _, _) in enumerate(DEFENSES)}

    tr = score_table(1500)
    hyb = dict(np.load("eval/eval_hybrid.npz"))
    tables = {DEFENSES[s][0]: (tr["clues"][tr["scheme"] == s], tr["R"][tr["scheme"] == s]) for s in range(3)}
    tables[DEFENSES[3][0]] = (hyb["clues"], hyb["R"])
    tables[DEFENSES[4][0]] = (random_table["clues"], random_table["R"])
    policies = [(name, load_policy(path)) for name, path in COACHES]
    avg = averages(policies, tables)

    meta = {"plays": PLAY_NAMES, "defenses": [d[0] for d in DEFENSES],
            "coaches": [{"name": name, **policy_json(path)} for name, path in COACHES],
            "rulebook": {"sag_cutoff": SAG_CUTOFF, "loose_cushion": LOOSE_CUSHION, "tight_cushion": TIGHT_CUSHION},
            "averages": avg, "frame_every_ticks": 2, "tick_seconds": 0.1}
    lines = [json.dumps(meta, separators=(",", ":"))]
    for label, starts in by_defense.items():
        lines += [json.dumps({"defense": label, **s}, separators=(",", ":")) for s in starts]
    os.makedirs("explorer", exist_ok=True)
    text = "[\n" + ",\n".join(lines) + "\n]\n"
    with open("explorer/coach_explorer_data.json", "w") as f:
        f.write(text)
    print(f"wrote explorer/coach_explorer_data.json: {len(text) / 1e6:.2f} MB, {len(recorded)} starts x 7 plays")
    for label, row in avg.items():
        print(f"  {label:34s} " + ", ".join(f"{k.split(' (')[0]}: {v:.3f}" for k, v in row.items()
                                            if isinstance(v, float)) + f"; best single play {row['best single play']}")
