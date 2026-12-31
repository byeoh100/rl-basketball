"""
Coach step 3: a surrogate model of the sim (Dec 30).

The sim plays a possession out tick by tick (~35 ticks, ~13 ms) to produce one
number the coach uses: the expected points. The surrogate learns a shortcut
from what the coach sees straight to how the possession ends:

    4 clues + play called  ->  P(two-point attempt), P(three-point attempt), P(turnover)
                               make chance of a two, make chance of a three
    expected points = P(3) x make3 x 3 + P(2) x make2 x 2

Design decisions (made together):
  - predict the outcome STRUCTURE (option b), not just expected points, so it can
    say why a play is good ("isolation vs tight man turns it over more")
  - make chances are learned from the make chance AT THE RELEASE, not from
    whether the shot went in: learning from the coin flip would give up the
    noise reduction we chose expected points for. Shot type and turnovers are
    learned from what happened.
  - PyTorch (autograd), with one gradient checked by hand (gradient_check()).
Data: all 7 plays from each start (common random numbers), split BY START into
train / validation / test, so no start's clues appear in two splits.
Run:  python surrogate.py [N_STARTS]   (writes models/surrogate.pt and media/surrogate_report.png)
"""
from __future__ import annotations

import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
from torch import nn

from coach_env import CoachEnv
from plays import PLAY_NAMES
from paths import out

N_PLAYS = len(PLAY_NAMES)
TWO, THREE, TURNOVER = 0, 1, 2
CLASS_NAMES = ("two-point attempt", "three-point attempt", "turnover")


# ---------------------------------------------------------------------------
# Data: every play from every start
# ---------------------------------------------------------------------------

def all_plays_from(seed: int):
    env, rows = CoachEnv(), []
    for a in range(N_PLAYS):
        obs, info = env.reset(seed=seed)
        _, reward, _, _, _ = env.step(a)
        r = env.state.result
        kind = TURNOVER if r.shot_value == 0 else (THREE if r.shot_value == 3 else TWO)
        rows.append((obs, a, kind, r.make_chance, reward, info["scheme_id"]))
    return rows


def collect(n_starts: int, first_seed: int = 50000, workers: int = 2) -> dict:
    with Pool(workers) as pool:
        starts = pool.map(all_plays_from, range(first_seed, first_seed + n_starts), chunksize=20)
    rows = [row for start in starts for row in start]
    return {"clues": np.array([r[0] for r in rows], dtype=np.float32),
            "play": np.array([r[1] for r in rows]),
            "kind": np.array([r[2] for r in rows]),
            "make": np.array([r[3] for r in rows], dtype=np.float32),
            "ep": np.array([r[4] for r in rows], dtype=np.float32),
            "scheme": np.array([r[5] for r in rows]),
            "start": np.repeat(np.arange(n_starts), N_PLAYS)}


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class Surrogate(nn.Module):
    """4 clues (standardized) + one-hot play -> outcome-type logits and two make chances."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, hidden: int = 64):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))
        self.body = nn.Sequential(nn.Linear(4 + N_PLAYS, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.kind_head = nn.Linear(hidden, 3)      # two / three / turnover
        self.make_head = nn.Linear(hidden, 2)      # make chance of a two, of a three

    def forward(self, clues: torch.Tensor, play: torch.Tensor):
        x = torch.cat([(clues - self.mean) / self.std, nn.functional.one_hot(play, N_PLAYS).float()], dim=1)
        h = self.body(x)
        return self.kind_head(h), torch.sigmoid(self.make_head(h))

    def expected_points(self, clues: torch.Tensor, play: torch.Tensor) -> torch.Tensor:
        logits, make = self(clues, play)
        p = torch.softmax(logits, dim=1)
        return p[:, TWO] * make[:, 0] * 2 + p[:, THREE] * make[:, 1] * 3

    @torch.no_grad()
    def all_plays(self, clues: np.ndarray) -> np.ndarray:
        """Expected points of every play for each row of clues: (n, 7). The coach's lookup."""
        c = torch.tensor(clues, dtype=torch.float32)
        n = len(c)
        cc = c.repeat_interleave(N_PLAYS, 0)
        pp = torch.arange(N_PLAYS).repeat(n)
        return self.expected_points(cc, pp).reshape(n, N_PLAYS).numpy()


def loss_fn(model: Surrogate, clues, play, kind, make):
    """Cross-entropy on what happened + error on the make chance, only for the shot type that was taken."""
    logits, pred_make = model(clues, play)
    kind_loss = nn.functional.cross_entropy(logits, kind)
    shot = kind != TURNOVER
    if shot.any():
        col = (kind[shot] == THREE).long()                     # column 0 = two, 1 = three
        p = pred_make[shot].gather(1, col[:, None]).squeeze(1)
        make_loss = nn.functional.binary_cross_entropy(p, make[shot])   # soft target in [0, 1]
    else:
        make_loss = torch.zeros(())
    return kind_loss + make_loss, kind_loss.item(), make_loss.item()


def train(data: dict, train_idx, val_idx, epochs: int = 300, patience: int = 20, seed: int = 0,
          verbose: bool = True) -> Surrogate:
    torch.manual_seed(seed)
    X = torch.tensor(data["clues"]); P = torch.tensor(data["play"]); K = torch.tensor(data["kind"])
    M = torch.tensor(data["make"])
    model = Surrogate(data["clues"][train_idx].mean(0), data["clues"][train_idx].std(0))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    best, best_state, bad = float("inf"), None, 0
    tr = torch.tensor(train_idx)
    for epoch in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss, _, _ = loss_fn(model, X[b], P[b], K[b], M[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v, vk, vm = loss_fn(model, X[val_idx], P[val_idx], K[val_idx], M[val_idx])
        if v.item() < best - 1e-4:
            best, bad = v.item(), 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
        if verbose and epoch % 20 == 0:
            print(f"  epoch {epoch:3d}  validation loss {v.item():.4f} (type {vk:.4f}, make chance {vm:.4f})")
        if bad >= patience:                                     # early stopping
            if verbose:
                print(f"  stopped at epoch {epoch}: no improvement for {patience} epochs")
            break
    model.load_state_dict(best_state)
    return model


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def gradient_check(seed: int = 0) -> tuple[float, float]:
    """
    Backprop by hand vs autograd, for the simplest piece: the make-chance head.
    For p = sigmoid(w . h + b) and loss = BCE(p, y), calculus gives
        d loss / d w = (p - y) * h
    (the sigmoid's slope cancels the BCE's 1/p terms). Returns (by hand, autograd).
    """
    g = torch.Generator().manual_seed(seed)
    h = torch.rand(8, generator=g)
    w = torch.randn(8, generator=g, requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    y = torch.tensor(0.35)
    p = torch.sigmoid(w @ h + b)
    nn.functional.binary_cross_entropy(p, y).backward()
    by_hand = ((p - y) * h).detach()
    return float(by_hand[0]), float(w.grad[0])


def evaluate(model: Surrogate, data: dict, train_idx, test_idx) -> dict:
    """Prediction error, calibration, and decision quality on held-out starts."""
    X, P = torch.tensor(data["clues"]), torch.tensor(data["play"])
    with torch.no_grad():
        logits, _ = model(X[test_idx], P[test_idx])
        probs = torch.softmax(logits, 1).numpy()
        ep_pred = model.expected_points(X[test_idx], P[test_idx]).numpy()
    ep = data["ep"][test_idx]
    out = {}
    # 1. expected points: error vs guessing the training average
    rmse = float(np.sqrt(np.mean((ep_pred - ep) ** 2)))
    rmse_mean = float(np.sqrt(np.mean((data["ep"][train_idx].mean() - ep) ** 2)))
    out["expected points error (RMSE)"] = f"{rmse:.3f} (always guessing the average: {rmse_mean:.3f})"
    # 2. calibration: when it says x%, does it happen x% of the time?
    kinds = data["kind"][test_idx]
    bins = np.linspace(0, 1, 11)
    calib = {}
    for k, name in enumerate(CLASS_NAMES):
        pk = probs[:, k]
        idx = np.clip(np.digitize(pk, bins) - 1, 0, 9)
        pts = [(pk[idx == i].mean(), (kinds[idx == i] == k).mean(), (idx == i).sum()) for i in range(10) if (idx == i).sum() > 0]
        # the error counts EVERY bin, weighted by its size (sparse bins are where it tends to be worst, so dropping
        # them flatters the score: audit, Dec 31); only the chart leaves out bins under 20 possessions
        ece = sum(n * abs(a - b) for a, b, n in pts) / sum(n for _, _, n in pts)
        calib[name] = [q for q in pts if q[2] >= 20]
        out[f"calibration error, {name}"] = f"{100 * ece:.1f} points"
    # 3. decisions: per held-out start, pick the play the surrogate likes best, score it in the real sim
    starts = np.unique(data["start"][test_idx])
    R = data["ep"].reshape(-1, N_PLAYS)                       # actual expected points, start x play
    C = data["clues"].reshape(-1, N_PLAYS, 4)[:, 0]
    tr_starts = np.unique(data["start"][train_idx])
    pred = model.all_plays(C[starts])
    chosen = pred.argmax(1)
    v_sur = R[starts, chosen]
    single = R[tr_starts].mean(0).argmax()
    v_single = R[starts, single]
    diff = v_sur - v_single
    out["coach using the surrogate"] = (f"{v_sur.mean():.3f} expected points, "
                                        f"{diff.mean():+.3f} +/- {1.96 * diff.std() / np.sqrt(len(diff)):.3f} "
                                        f"vs always {PLAY_NAMES[single]} ({v_single.mean():.3f})")
    # 4. speed
    c1, p1 = X[test_idx[:1]], P[test_idx[:1]]
    cb, pb = X[test_idx[:4096]], P[test_idx[:4096]]
    with torch.no_grad():
        t = time.perf_counter(); [model.expected_points(c1, p1) for _ in range(200)]; one = (time.perf_counter() - t) / 200
        t = time.perf_counter(); [model.expected_points(cb, pb) for _ in range(20)]; batch = (time.perf_counter() - t) / 20 / len(cb)
    out["speed"] = f"{one * 1e6:.0f} us for one question, {batch * 1e6:.2f} us each in a batch of {len(cb)}"
    return out, calib, (v_sur, v_single)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    hand, auto = gradient_check()
    print(f"gradient check (make-chance head): by hand {hand:.6f}, autograd {auto:.6f}")
    t = time.time()
    data = collect(n)
    sim_time = (time.time() - t) / len(data["ep"])
    print(f"collected {len(data['ep'])} possessions ({n} starts x {N_PLAYS} plays) in {time.time() - t:.0f} s "
          f"({sim_time * 1000:.1f} ms each on 2 cores)")
    starts = data["start"]
    tr = np.where(starts < 0.6 * n)[0]
    va = np.where((starts >= 0.6 * n) & (starts < 0.8 * n))[0]
    te = np.where(starts >= 0.8 * n)[0]
    model = train(data, tr, va)
    results, calib, _ = evaluate(model, data, tr, te)
    for k, v in results.items():
        print(f"  {k:36s} {v}")
    torch.save(model.state_dict(), out("models/surrogate.pt"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    cols = ["#7F77DD", "#1D9E75", "#D85A30"]
    ax[0].plot([0, 1], [0, 1], color="#888780", lw=1, ls="--", label="perfectly calibrated")
    for (name, pts), c in zip(calib.items(), cols):
        ax[0].plot([a for a, _, _ in pts], [b for _, b, _ in pts], "o-", color=c, label=name)
    ax[0].set(xlabel="surrogate's predicted probability", ylabel="how often it actually happened",
              title="Calibration on held-out possessions", xlim=(0, 1), ylim=(0, 1))
    ax[0].legend(frameon=False, fontsize=8)
    X_ = data["clues"].reshape(-1, N_PLAYS, 4)[:, 0]
    S_ = data["scheme"].reshape(-1, N_PLAYS)[:, 0]
    R_ = data["ep"].reshape(-1, N_PLAYS)
    test_starts = np.unique(starts[te])
    pred = model.all_plays(X_[test_starts])
    actual = R_[test_starts]
    for s, (name, c) in enumerate(zip(["tight man", "sagging man", "switch"], cols)):
        m = S_[test_starts] == s
        ax[1].plot(actual[m].mean(0), pred[m].mean(0), "o", color=c, label=name, ms=7)
    lo, hi = 0.3, 1.25
    ax[1].plot([lo, hi], [lo, hi], color="#888780", lw=1, ls="--")
    ax[1].set(xlabel="sim: average expected points", ylabel="surrogate: predicted expected points",
              title="Each play x scheme, held-out starts", xlim=(lo, hi), ylim=(lo, hi))
    ax[1].legend(frameon=False, fontsize=8)
    for a in ax:
        a.grid(alpha=0.2)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out("media/surrogate_report.png"), dpi=130)
    print("saved models/surrogate.pt and media/surrogate_report.png")
