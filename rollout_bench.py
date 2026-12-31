"""
Coach step 2: how fast can we generate possessions? (Dec 29)

Compares ways of running the coach's environment, all with the SAME policy
(a small network choosing plays for every environment in one batched call):
  serial          one environment, one possession at a time
  sync vector     8 environments stepped together in ONE process: a batched
                  API, but the sim still runs one possession after another
  async vector    one process per environment (Gymnasium AsyncVectorEnv):
                  possessions really run at the same time, on different cores

Autoreset: our episodes last ONE step. Gymnasium's default (NEXT_STEP) resets a
finished environment on the following step() and ignores that action, which
would waste every other call; SAME_STEP resets inside the same call.
Run:  python rollout_bench.py
"""
import os
import time

import gymnasium as gym
import numpy as np

from coach_env import CoachEnv
from plays import PLAY_NAMES

N_OBS, N_ACTIONS = 4, len(PLAY_NAMES)


class TinyPolicy:
    """A 4 -> 64 -> 64 -> 7 network with random weights: the shape steps 3-4 will train."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.w1, self.b1 = rng.normal(0, 0.3, (N_OBS, 64)), np.zeros(64)
        self.w2, self.b2 = rng.normal(0, 0.3, (64, 64)), np.zeros(64)
        self.w3, self.b3 = rng.normal(0, 0.3, (64, N_ACTIONS)), np.zeros(N_ACTIONS)
        self.rng = rng

    def probs(self, obs: np.ndarray) -> np.ndarray:
        """obs: (batch, 4) -> play probabilities (batch, 7). One call for the whole batch."""
        x = (obs - 8.0) / 5.0                                  # rough scaling of the clues (raw feet)
        h = np.maximum(0, x @ self.w1 + self.b1)
        h = np.maximum(0, h @ self.w2 + self.b2)
        z = h @ self.w3 + self.b3
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def act(self, obs: np.ndarray) -> np.ndarray:
        p = self.probs(obs)
        return np.array([self.rng.choice(N_ACTIONS, p=row) for row in p])


def serial(n: int, policy: TinyPolicy) -> float:
    env = CoachEnv()
    t = time.perf_counter()
    for seed in range(n):
        obs, _ = env.reset(seed=seed)
        env.step(int(policy.act(obs[None])[0]))
    return n / (time.perf_counter() - t)


def vectorized(n: int, policy: TinyPolicy, num_envs: int, asynchronous: bool) -> float:
    kind = gym.vector.AsyncVectorEnv if asynchronous else gym.vector.SyncVectorEnv
    envs = kind([CoachEnv for _ in range(num_envs)], autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    obs, _ = envs.reset(seed=0)
    t = time.perf_counter()
    done = 0
    while done < n:
        obs, rewards, terminated, truncated, info = envs.step(policy.act(obs))   # batched decisions
        done += num_envs
    rate = done / (time.perf_counter() - t)
    envs.close()
    return rate


if __name__ == "__main__":
    n, policy = 240, TinyPolicy()
    print(f"cores available: {os.cpu_count()}")
    results = {"serial (1 env)": serial(n, policy),
               "sync vector (8 envs, 1 process)": vectorized(n, policy, 8, asynchronous=False),
               "async vector (2 envs, 2 processes)": vectorized(n, policy, 2, asynchronous=True),
               "async vector (4 envs, 4 processes)": vectorized(n, policy, 4, asynchronous=True)}
    base = results["serial (1 env)"]
    for name, rate in results.items():
        print(f"  {name:38s} {rate:6.1f} possessions/s   ({rate / base:.2f}x)")
