"""
Coach step 4: imitation learning, the analog of supervised fine-tuning (Dec 30).

An expert coach (a hand-written rulebook) labels possessions with the play it
would call; a policy network learns to copy it (behavior cloning). Step 5 then
starts RL from this policy and is kept close to it.

Design decisions (made together):
  - EXPERT = a rulebook from coaching advice, written WITHOUT looking at which
    play scores best against which defense (that would copy the answer key):
      1. off-ball sag > 3.5 ft or on-ball cushion > 4.5 ft  (they're sagging, going
         under screens)                                     -> pick and pop
      2. on-ball cushion < 3.5 ft (they're pressuring)       -> give and go inside
      3. otherwise (looks like a switch)                     -> isolation ("attack the mismatch")
      4. side: always left (no clue says which side is better)
    Cutoffs sit halfway between what neighbouring defenses typically show (a
    scouting report). The sag cutoff was first written as 0.5 ft from the
    defense's internal settings; the measured clue is on a different scale
    (every defense sags > 1 ft), so it was corrected to 3.5 ft.
    Known blind spots, on purpose: there is no slip play, players are identical
    so a switch creates no mismatch, help_depth is ignored.
  - STUDENT = 4 clues (standardized) -> 64 -> 64 -> 7 logits, a probability for
    each play. Trained with cross-entropy and LABEL SMOOTHING 0.2 (about 83% on
    the expert's play), so it stays unsure and still tries other plays: step 5's
    RL needs that (a policy that is 99.9% sure never explores: "entropy collapse").
    First 0.1 (91%); raised to 0.2 in step 5's design because GRPO groups where
    every sampled play is the same teach nothing (groups of 8: 46% -> 22%).
  - Demonstrations are cheap here (the rulebook only reads the clues: no
    possession has to be played out). Evaluation is in the real sim, every
    coach scored on the same held-out starts with the same randomness.
Run:  python imitation.py [N_EVAL_STARTS]   (writes models/imitation_policy.pt and media/imitation_report.png)
"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch
from torch import nn

from coach_env import CoachEnv
from plays import PLAY_NAMES
from surrogate import Surrogate, collect
from paths import out

N_PLAYS = len(PLAY_NAMES)
PICK_AND_POP_LEFT, GIVE_AND_GO_INSIDE, ISOLATION = 2, 4, 6
SAG_CUTOFF, LOOSE_CUSHION, TIGHT_CUSHION = 3.5, 4.5, 3.5
SMOOTHING = 0.2
DEMO_SEED, VAL_SEED, EVAL_SEED = 100000, 200000, 70000    # disjoint seed ranges


# ---------------------------------------------------------------------------
# The expert and its demonstrations
# ---------------------------------------------------------------------------

def rulebook(clues: np.ndarray) -> int:
    """The expert: coaching advice turned into rules on the 4 clues."""
    cushion, _, sag, _ = clues
    if sag > SAG_CUTOFF or cushion > LOOSE_CUSHION:
        return PICK_AND_POP_LEFT
    if cushion < TIGHT_CUSHION:
        return GIVE_AND_GO_INSIDE
    return ISOLATION


def demonstrations(n: int, first_seed: int = DEMO_SEED) -> tuple[np.ndarray, np.ndarray]:
    """n (clues, expert play) pairs. Only the defense's setup is needed, not the possession."""
    env = CoachEnv()
    clues = np.array([env.reset(seed=first_seed + i)[0] for i in range(n)], dtype=np.float32)
    return clues, np.array([rulebook(c) for c in clues])


# ---------------------------------------------------------------------------
# The student
# ---------------------------------------------------------------------------

class Policy(nn.Module):
    """4 clues -> a probability for each of the 7 plays."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, hidden: int = 64):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(4, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, N_PLAYS))

    def forward(self, clues: torch.Tensor) -> torch.Tensor:
        return self.net((clues - self.mean) / self.std)          # logits

    @torch.no_grad()
    def probs(self, clues: np.ndarray) -> np.ndarray:
        return torch.softmax(self(torch.as_tensor(clues, dtype=torch.float32)), -1).numpy()


def train_clone(clues: np.ndarray, plays: np.ndarray, val_clues: np.ndarray, val_plays: np.ndarray,
                smoothing: float = SMOOTHING, epochs: int = 400, patience: int = 30, seed: int = 0) -> Policy:
    """Behavior cloning: cross-entropy toward the expert's play, early stopping on held-out demonstrations."""
    torch.manual_seed(seed)
    std = clues.std(0) if len(clues) > 1 else np.ones(4)
    model = Policy(clues.mean(0), np.maximum(std, 1e-3))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    X, Y = torch.tensor(clues), torch.tensor(plays)
    VX, VY = torch.tensor(val_clues), torch.tensor(val_plays)
    best, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 128):
            b = perm[i:i + 128]
            loss = nn.functional.cross_entropy(model(X[b]), Y[b], label_smoothing=smoothing)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = nn.functional.cross_entropy(model(VX), VY, label_smoothing=smoothing).item()
        if v < best - 1e-4:
            best, bad, best_state = v, 0, {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def entropy(p: np.ndarray) -> float:
    """Average uncertainty of a policy in nats: 0 = always certain, ln 7 = 1.95 = uniform."""
    return float(-(p * np.log(np.clip(p, 1e-12, 1))).sum(1).mean())


# ---------------------------------------------------------------------------
# Evaluation in the real sim
# ---------------------------------------------------------------------------

def ci(x: np.ndarray) -> float:
    return 1.96 * x.std() / np.sqrt(len(x))


def score_table(n_starts: int, cache: str = "eval/eval_table.npz") -> dict:
    """Every play from each held-out start (same randomness for every play): R[start, play].
    Cached to a file: steps 4 and 5 score every coach on the same table."""
    try:
        t = dict(np.load(cache))
        if len(t["R"]) == n_starts:
            return t
    except FileNotFoundError:
        pass
    data = collect(n_starts, first_seed=EVAL_SEED)
    t = {"clues": data["clues"].reshape(-1, N_PLAYS, 4)[:, 0],
         "scheme": data["scheme"].reshape(-1, N_PLAYS)[:, 0],
         "R": data["ep"].reshape(-1, N_PLAYS)}
    np.savez(out(cache), **t)
    return t


if __name__ == "__main__":
    n_eval = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    t = time.time()
    table = score_table(n_eval)
    C, S, R = table["clues"], table["scheme"], table["R"]
    print(f"scored all {N_PLAYS} plays from {n_eval} held-out starts in {time.time() - t:.0f} s")
    rows = np.arange(len(R))
    val_clues, val_plays = demonstrations(1000, VAL_SEED)

    expert = np.array([rulebook(c) for c in C])
    v_expert = R[rows, expert]
    single = R.mean(0).argmax()
    v_single = R[:, single]
    sur = Surrogate(np.zeros(4), np.ones(4))
    sur.load_state_dict(torch.load("models/surrogate.pt", weights_only=True))
    v_sur = R[rows, sur.all_plays(C).argmax(1)]
    # privileged: knows the defense's name and its best play (chosen on this same data: optimistic). Not a
    # ceiling: the clues also carry within-defense information (step 1), which the surrogate coach uses
    best_per_scheme = np.array([R[S == s].mean(0).argmax() for s in range(3)])
    v_oracle = R[rows, best_per_scheme[S]]

    # the main student: 5,000 demonstrations, smoothing 0.2; plus a plain-cross-entropy twin for entropy
    demo_clues, demo_plays = demonstrations(5000)
    t = time.time()
    student = train_clone(demo_clues, demo_plays, val_clues, val_plays)
    train_time = time.time() - t
    plain = train_clone(demo_clues, demo_plays, val_clues, val_plays, smoothing=0.0)
    P = student.probs(C)
    v_greedy = R[rows, P.argmax(1)]
    v_sampled = (P * R).sum(1)                       # exact average over the student's own randomness
    agree = (P.argmax(1) == expert).mean()
    torch.save(student.state_dict(), out("models/imitation_policy.pt"))

    print(f"\nstudent (5,000 demonstrations, trained in {train_time:.1f} s):")
    print(f"  agrees with the expert on {100 * agree:.1f}% of held-out starts")
    print(f"  uncertainty (entropy): {entropy(P):.2f} nats with smoothing, "
          f"{entropy(plain.probs(C)):.2f} without (0 = certain, 1.95 = uniform)")
    print(f"  probability on the expert's play: {P[rows, expert].mean():.3f} average")
    print("\nexpected points on held-out starts (95% range of the difference vs the expert):")
    for name, v in [("best single play: always " + PLAY_NAMES[single], v_single),
                    ("rulebook expert", v_expert),
                    ("student, most likely play", v_greedy),
                    ("student, sampling its probabilities", v_sampled),
                    ("surrogate coach (step 3)", v_sur),
                    ("knows the defense's name, best play for it", v_oracle)]:
        d = v - v_expert
        print(f"  {name:42s} {v.mean():.3f}   {d.mean():+.3f} +/- {ci(d):.3f}")

    print("\nwhere the expert's intuition is wrong (by defense, privileged evaluation only):")
    names = ["tight man", "sagging man", "switch everything"]
    for s in range(3):
        m = S == s
        calls = np.bincount(expert[m], minlength=N_PLAYS) / m.sum()
        top = ", ".join(f"{PLAY_NAMES[a]} {100 * calls[a]:.0f}%" for a in np.argsort(-calls)[:2] if calls[a] > 0)
        d = R[m, best_per_scheme[s]] - v_expert[m]
        print(f"  {names[s]:18s} expert calls {top}; expert {v_expert[m].mean():.3f}, "
              f"best play {PLAY_NAMES[best_per_scheme[s]]} {R[m, best_per_scheme[s]].mean():.3f} "
              f"({d.mean():+.3f} +/- {ci(d):.3f})")

    print("\nhow many demonstrations does the student need? (3 training runs each)")
    sizes, curve = [50, 200, 1000, 5000], []
    for n in sizes:
        runs = []
        for seed in range(3):
            dc, dp = demonstrations(n, DEMO_SEED + 10000 * seed)
            m = train_clone(dc, dp, val_clues, val_plays, seed=seed)
            p = m.probs(C)
            runs.append(((p.argmax(1) == expert).mean(), R[rows, p.argmax(1)].mean()))
        a, v = np.array(runs).mean(0)
        curve.append((a, v))
        print(f"  {n:5d} demonstrations: agrees {100 * a:.1f}%, expected points {v:.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax[0].plot(sizes, [100 * a for a, _ in curve], "o-", color="#7F77DD")
    ax[0].axhline(100, color="#888780", ls="--", lw=1)
    ax[0].set(xscale="log", xlabel="demonstrations", ylabel="% of calls matching the expert",
              title="How closely the student copies the expert")
    ax[1].plot(sizes, [v for _, v in curve], "o-", color="#7F77DD", label="student")
    for v, name, c in [(v_expert.mean(), "rulebook expert", "#1D9E75"),
                       (v_single.mean(), "always " + PLAY_NAMES[single], "#888780"),
                       (v_sur.mean(), "surrogate coach", "#D85A30")]:
        ax[1].axhline(v, color=c, ls="--", lw=1, label=name)
    ax[1].set(xscale="log", xlabel="demonstrations", ylabel="expected points per possession",
              title="Points in the real sim, held-out starts")
    ax[1].legend(frameon=False, fontsize=8)
    for a in ax:
        a.grid(alpha=0.2)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out("media/imitation_report.png"), dpi=130)
    print("\nsaved models/imitation_policy.pt and media/imitation_report.png")
