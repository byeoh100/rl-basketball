"""
Coach step 2: the batching curve, measured on our own code (Dec 29).

Every call has a FIXED cost (setup, dispatch) plus a PER-ITEM cost. Batching
pays the fixed cost once for many items, so throughput rises steeply and then
levels off, while each call takes longer. Two cases:
  1. the coach's policy network deciding plays for b possessions in one call
  2. 2-D vector lengths: one at a time vs b at once as an array
Run:  python batching_experiment.py   (writes media/batching_curve.png)
"""
import math
import time

import numpy as np

from rollout_bench import TinyPolicy
from paths import out

SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]


def time_call(fn, min_seconds=0.05) -> float:
    """Median seconds per call, over enough repeats to be stable."""
    fn()
    reps, t = 1, time.perf_counter()
    while time.perf_counter() - t < min_seconds / 5:
        fn()
        reps += 1
    samples = []
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        samples.append((time.perf_counter() - t) / reps)
    return float(np.median(samples))


def policy_curve(policy: TinyPolicy) -> list[tuple[int, float, float]]:
    rng = np.random.default_rng(0)
    out = []
    for b in SIZES:
        obs = rng.uniform(2, 18, (b, 4))
        sec = time_call(lambda: policy.probs(obs))
        out.append((b, sec, b / sec))
    return out


def length_curve() -> tuple[dict, list[tuple[int, float, float]]]:
    rng = np.random.default_rng(0)
    one = rng.normal(0, 10, 2)
    loops = {"np.linalg.norm, one at a time": 1 / time_call(lambda: np.linalg.norm(one)),
             "math.hypot, one at a time": 1 / time_call(lambda: math.hypot(one[0], one[1]))}
    out = []
    for b in SIZES:
        v = rng.normal(0, 10, (b, 2))
        sec = time_call(lambda: np.hypot(v[:, 0], v[:, 1]))
        out.append((b, sec, b / sec))
    return loops, out


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pol = policy_curve(TinyPolicy())
    loops, lens = length_curve()
    print("policy network (decisions per call -> time per call, decisions per second)")
    for b, sec, rate in pol:
        print(f"  {b:5d}  {sec * 1e6:9.1f} us  {rate:12,.0f}/s")
    print("2-D lengths")
    for name, rate in loops.items():
        print(f"  {name:32s} {rate:12,.0f}/s")
    for b, sec, rate in lens:
        print(f"  batched {b:5d}  {sec * 1e6:9.1f} us  {rate:12,.0f}/s")

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    b = [r[0] for r in pol]
    ax[0].plot(b, [r[2] for r in pol], "o-", color="#7F77DD", label="policy network: decisions/s")
    ax[0].plot(b, [r[2] for r in lens], "o-", color="#1D9E75", label="2-D lengths as one array: lengths/s")
    for (name, rate), ls in zip(loops.items(), ["--", ":"]):
        ax[0].axhline(rate, color="#888780", ls=ls, lw=1, label=name)
    ax[0].set(xscale="log", yscale="log", xlabel="batch size (items per call)", ylabel="items per second",
              title="Throughput rises, then levels off")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(b, [r[1] * 1e6 for r in pol], "o-", color="#7F77DD", label="policy network")
    ax[1].plot(b, [r[1] * 1e6 for r in lens], "o-", color="#1D9E75", label="2-D lengths")
    ax[1].set(xscale="log", yscale="log", xlabel="batch size (items per call)", ylabel="time per call (microseconds)",
              title="...but each call takes longer")
    ax[1].legend(frameon=False, fontsize=8)
    for a in ax:
        a.grid(alpha=0.2, which="both")
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out("media/batching_curve.png"), dpi=130)
    print("saved media/batching_curve.png")
