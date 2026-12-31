"""Coach step 2: fast lengths, vector environments, batched decisions."""
import math

import gymnasium as gym
import numpy as np

from coach_env import CoachEnv
from rollout_bench import N_ACTIONS, TinyPolicy
from state import vlen


def test_fast_length_matches_numpy_to_the_last_bits():
    rng = np.random.default_rng(1)
    for v in rng.normal(0, 20, (2000, 2)):
        assert math.isclose(vlen(v), float(np.linalg.norm(v)), rel_tol=1e-15, abs_tol=1e-15)


def test_policy_decides_for_a_whole_batch_in_one_call():
    p = TinyPolicy().probs(np.random.default_rng(0).uniform(2, 18, (64, 4)))
    assert p.shape == (64, N_ACTIONS) and np.allclose(p.sum(1), 1.0) and (p >= 0).all()


def test_vector_env_restarts_one_step_episodes_in_the_same_call():
    """With SAME_STEP every step() call is a real possession (the default would waste every other call)."""
    envs = gym.vector.SyncVectorEnv([CoachEnv for _ in range(3)], autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    obs, _ = envs.reset(seed=0)
    for _ in range(3):
        new_obs, rewards, terminated, truncated, info = envs.step(np.array([0, 3, 6]))
        assert terminated.all() and not truncated.any()
        assert not np.allclose(new_obs, obs)          # already the NEXT possession's clues
        obs = new_obs
    envs.close()
