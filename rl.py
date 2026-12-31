"""
Coach step 5: RL fine-tuning from the imitation policy, GRPO style (Dec 30).

Start from the step-4 student (which copies the rulebook) and improve it by
trial and error in the REAL sim, while a KL penalty keeps it near the student.

Each update:
  1. take a batch of possession starts; for each, read the 4 clues
  2. sample a GROUP of 8 plays from the current policy
  3. play each different play out from the SAME seed (same situation, same
     luck); duplicates share the score, so each different play is simulated once
  4. advantage = a play's expected points - its group's average
  5. loss = -mean(advantage x log pi(play | clues)) + beta x KL(pi || imitation policy)

Design decisions (made together):
  - group baseline (GRPO style) instead of a running average or a value network
  - groups of 8, with the student retrained at label smoothing 0.2 (~83% on the
    expert's play) so fewer groups are all one play (those teach nothing)
  - advantage NOT divided by the group's spread (that would make a 0.01-point
    difference push as hard as a 0.5-point one)
  - one update per batch of fresh samples, so no PPO/GRPO clipping
  - reward = the real sim, never the surrogate (nothing to exploit)
  - three runs, same budget and seeds, beta = 0, 0.05, 0.5
Evaluation: the same 1,500 held-out starts as step 4 (eval/eval_table.npz), where every
play's score is known, so a policy's value is computed exactly: sum of pi x score.
Run:  python rl.py   (writes models/rl_policy_beta*.pt, media/rl_report.png, and one log per run in runs/)
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from multiprocessing import Pool

import numpy as np
import torch

from coach_env import CoachEnv
from imitation import Policy, ci, rulebook, score_table
from plays import PLAY_NAMES
from paths import out

N_PLAYS = len(PLAY_NAMES)
BETAS = (0.0, 0.05, 0.5)


@dataclass(frozen=True)
class RLConfig:
    """Every setting of one training run, in one place (logged with the results)."""
    beta: float = 0.0
    seed: int = 0                     # torch init, play sampling, AND which training starts
    group: int = 8
    starts_per_batch: int = 32
    budget: int = 20000               # simulated possessions
    lr: float = 1e-3
    train_seed: int = 400000          # disjoint from demonstrations (100k-200k) and evaluation (70k)
    seed_spacing: int = 25000         # seed k trains on starts train_seed + k x spacing onward
    eval_every: int = 320             # evaluate after about this many groups
    randomize_defense: bool = False   # train on mix-and-match defenses (domain randomization, step 6)
    reward: str = "sim"               # "sim": play it out; "surrogate": the surrogate's predicted expected points (audit)

    @property
    def first_start(self) -> int:
        return self.train_seed + self.seed * self.seed_spacing

    @property
    def name(self) -> str:
        return (f"beta{self.beta:g}" + ("" if self.seed == 0 else f"_seed{self.seed}")
                + ("_randomized" if self.randomize_defense else "")
                + ("_in_surrogate" if self.reward == "surrogate" else "")
                + ("" if self.budget == 20000 else f"_{self.budget // 1000}k"))


def code_version() -> str:
    """The git commit, marked 'dirty' if files have uncommitted changes."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True).stdout.strip()
        return (commit or "unknown") + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def write_log(cfg: RLConfig, curve: list, final: dict, seconds: float, folder: str = "runs") -> str:
    """One JSON file per run: settings, code version, learning curve, held-out results."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"rl_{cfg.name}.json")
    with open(path, "w") as f:
        json.dump({"config": asdict(cfg), "code_version": code_version(), "seconds": round(seconds, 1),
                   "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "curve": [dict(zip(("possessions", "held_out_points", "kl", "agree_with_expert",
                                       "identical_groups"), [None if v != v else float(v) for v in c])) for c in curve],
                   "held_out": final}, f, indent=1)
    return path


def play_out(job: tuple) -> list[float]:
    """Expected points of each listed play from one start, all from the same seed.
    job = (seed, plays) or (seed, plays, randomize_defense)."""
    seed, plays, randomize = (*job, False)[:3]
    env, out = CoachEnv(randomize_defense=randomize), []
    for a in plays:
        env.reset(seed=seed)
        out.append(env.step(a)[1])
    return out


def load_imitation() -> Policy:
    p = Policy(np.zeros(4), np.ones(4))
    p.load_state_dict(torch.load("models/imitation_policy.pt", weights_only=True))
    return p


def kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per row, exact over the 7 plays."""
    lp, lq = torch.log_softmax(p_logits, -1), torch.log_softmax(q_logits, -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def grpo_loss(logits: torch.Tensor, ref_logits: torch.Tensor, groups: list[np.ndarray],
              rewards: list[np.ndarray], beta: float) -> torch.Tensor:
    """
    groups[i]: the plays sampled for start i; rewards[i]: their scores (same order).
    Advantage = score - the group's average (not divided by its spread).
    Loss = -mean(advantage x log pi(play)) + beta x mean KL(pi || reference).
    """
    rows = torch.tensor([i for i, g in enumerate(groups) for _ in g])
    acts = torch.tensor(np.concatenate(groups))
    adv = torch.tensor(np.concatenate([r - r.mean() for r in rewards]), dtype=torch.float32)
    logp = torch.log_softmax(logits, -1)[rows, acts]
    return -(adv * logp).mean() + beta * kl(logits, ref_logits).mean()


def evaluate(policy: Policy, ref: Policy, table: dict, expert: np.ndarray) -> dict:
    C, R = table["clues"], table["R"]
    with torch.no_grad():
        logits = policy(torch.tensor(C))
        P = torch.softmax(logits, -1).numpy()
        k = kl(logits, ref(torch.tensor(C))).mean().item()
    return {"sampled": (P * R).sum(1), "greedy": R[np.arange(len(R)), P.argmax(1)],
            "kl": k, "agree": (P.argmax(1) == expert).mean(), "P": P}


def load_surrogate():
    from surrogate import Surrogate
    sur = Surrogate(np.zeros(4), np.ones(4))
    sur.load_state_dict(torch.load("models/surrogate.pt", weights_only=True))
    return sur.eval()


def train(cfg: RLConfig, pool: Pool | None, table: dict, expert: np.ndarray) -> tuple[Policy, list]:
    """GRPO-style training. With cfg.reward == "surrogate" no possession is simulated (pool may be None):
    each sampled play scores the surrogate's prediction, and "possessions" counts predictions the same way,
    so both kinds of run get the same number of updates for the same budget."""
    assert cfg.reward in ("sim", "surrogate")
    sur = load_surrogate() if cfg.reward == "surrogate" else None
    torch.manual_seed(cfg.seed)
    ref = load_imitation().eval()
    policy = copy.deepcopy(ref).train()
    opt = torch.optim.Adam(policy.net.parameters(), lr=cfg.lr)
    env = CoachEnv(randomize_defense=cfg.randomize_defense)
    rng = np.random.default_rng(cfg.seed)
    used, next_seed, curve, identical = 0, cfg.first_start, [], []
    e = evaluate(policy, ref, table, expert)
    curve.append((0, e["sampled"].mean(), e["kl"], e["agree"], np.nan))
    while used < cfg.budget:
        seeds = list(range(next_seed, next_seed + cfg.starts_per_batch))
        next_seed += cfg.starts_per_batch
        assert next_seed <= cfg.first_start + cfg.seed_spacing, "training starts would overlap the next seed's"
        clues = np.array([env.reset(seed=s)[0] for s in seeds], dtype=np.float32)
        logits = policy(torch.tensor(clues))
        probs = torch.softmax(logits, -1).detach().numpy()
        groups = [rng.choice(N_PLAYS, size=cfg.group, p=p / p.sum()) for p in probs]
        distinct = [tuple(sorted(set(g.tolist()))) for g in groups]
        if sur is None:
            scores = pool.map(play_out, [(s, d, cfg.randomize_defense) for s, d in zip(seeds, distinct)])
        else:
            predicted = sur.all_plays(clues)
            scores = [[float(predicted[i, a]) for a in d] for i, d in enumerate(distinct)]
        used += sum(len(d) for d in distinct)
        identical.extend(len(d) == 1 for d in distinct)
        rewards = [np.array([s[d.index(a)] for a in g]) for g, d, s in zip(groups, distinct, scores)]
        with torch.no_grad():
            ref_logits = ref(torch.tensor(clues))
        loss = grpo_loss(logits, ref_logits, groups, rewards, cfg.beta)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if len(identical) >= cfg.eval_every or used >= cfg.budget:
            e = evaluate(policy, ref, table, expert)
            curve.append((used, e["sampled"].mean(), e["kl"], e["agree"], np.mean(identical)))
            identical = []
    return policy.eval(), curve


if __name__ == "__main__":
    table = score_table(1500)
    C, S, R = table["clues"], table["scheme"], table["R"]
    rows = np.arange(len(R))
    expert = np.array([rulebook(c) for c in C])
    v_expert = R[rows, expert]
    single = R.mean(0).argmax()
    ref = load_imitation().eval()
    e0 = evaluate(ref, ref, table, expert)
    from surrogate import Surrogate
    sur = Surrogate(np.zeros(4), np.ones(4))
    sur.load_state_dict(torch.load("models/surrogate.pt", weights_only=True))
    v_sur = R[rows, sur.all_plays(C).argmax(1)]

    results = {}
    with Pool(2) as pool:
        for beta in BETAS:
            cfg = RLConfig(beta=beta)
            t = time.time()
            policy, curve = train(cfg, pool, table, expert)
            torch.save(policy.state_dict(), out(f"models/rl_policy_{cfg.name}.pt"))
            results[beta] = (evaluate(policy, ref, table, expert), curve)
            e = results[beta][0]
            write_log(cfg, curve, {"points_sampled": float(e["sampled"].mean()), "points_greedy": float(e["greedy"].mean()),
                                   "kl": e["kl"], "agree_with_expert": float(e["agree"])}, time.time() - t)
            first, last = curve[1][4], curve[-1][4]
            print(f"beta {beta:g}: {time.time() - t:.0f} s, {curve[-1][0]} possessions; "
                  f"groups that were all one play: {100 * first:.0f}% at the start, {100 * last:.0f}% at the end")

    print("\nheld-out expected points (1,500 starts; 95% range of the difference vs the imitation student):")
    base = e0["sampled"]
    lines = [("rulebook expert", v_expert, None, None),
             ("always " + PLAY_NAMES[single], R[:, single], None, None),
             ("imitation student (start of RL)", base, 0.0, e0["agree"]),
             ("surrogate coach (step 3)", v_sur, None, None)]
    lines += [(f"RL, beta {b:g}", r[0]["sampled"], r[0]["kl"], r[0]["agree"]) for b, r in results.items()]
    for name, v, k, a in lines:
        d = v - base
        extra = "" if k is None else f"   KL {k:.2f}, calls the expert's play {100 * a:.0f}% (most likely play)"
        print(f"  {name:34s} {v.mean():.3f}   {d.mean():+.3f} +/- {ci(d):.3f}{extra}")
    print("  (RL and student rows: the policy sampling its own probabilities; "
          "most likely play instead: " + ", ".join(f"beta {b:g} {r[0]['greedy'].mean():.3f}" for b, r in results.items()) + ")")

    print("\nwhat each policy calls, by defense (privileged evaluation only): average probability")
    names = ["tight man", "sagging man", "switch everything"]
    for s in range(3):
        m = S == s
        best = R[m].mean(0).argmax()
        print(f"  {names[s]} (best single play here: {PLAY_NAMES[best]}, {R[m, best].mean():.3f})")
        for name, P in [("student", e0["P"])] + [(f"beta {b:g}", r[0]["P"]) for b, r in results.items()]:
            avg = P[m].mean(0)
            top = ", ".join(f"{PLAY_NAMES[a]} {100 * avg[a]:.0f}%" for a in np.argsort(-avg)[:3])
            print(f"    {name:8s} {(P[m] * R[m]).sum(1).mean():.3f}   {top}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    cols = {0.0: "#D85A30", 0.05: "#7F77DD", 0.5: "#1D9E75"}
    for b, (_, curve) in results.items():
        x = [c[0] for c in curve]
        ax[0].plot(x, [c[1] for c in curve], "-", color=cols[b], label=f"RL, beta {b:g}")
        ax[1].plot(x, [c[2] for c in curve], "-", color=cols[b], label=f"beta {b:g}")
    for v, name, c in [(v_sur.mean(), "surrogate coach", "#444441"),
                       (R[:, single].mean(), "always " + PLAY_NAMES[single], "#888780"),
                       (v_expert.mean(), "rulebook expert", "#B4B2A9")]:
        ax[0].axhline(v, color=c, ls="--", lw=1, label=name)
    ax[0].set(xlabel="simulated possessions", ylabel="expected points per possession",
              title="Held-out points while training")
    ax[1].set(xlabel="simulated possessions", ylabel="KL from the imitation policy (nats)",
              title="How far each coach drifts from the student")
    ax[0].legend(frameon=False, fontsize=7.5)
    ax[1].legend(frameon=False, fontsize=8)
    for a in ax:
        a.grid(alpha=0.2)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out("media/rl_report.png"), dpi=130)
    print("\nsaved models/rl_policy_beta*.pt and media/rl_report.png")
