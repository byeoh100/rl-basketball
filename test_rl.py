"""Coach step 5: the GRPO-style update."""
import numpy as np
import torch

from coach_env import CoachEnv
from rl import grpo_loss, kl, play_out


def test_kl_is_zero_for_the_same_policy_and_positive_otherwise():
    a = torch.randn(4, 7)
    assert torch.allclose(kl(a, a), torch.zeros(4), atol=1e-6)
    assert (kl(a, torch.randn(4, 7)) > 0).all()


def test_a_play_replayed_from_the_same_seed_gets_the_same_score():
    env = CoachEnv()
    env.reset(seed=400123)
    direct = env.step(3)[1]
    assert play_out((400123, (3, 6, 3))) == [direct, play_out((400123, (6,)))[0], direct]


def test_identical_group_teaches_nothing():
    logits = torch.zeros(1, 7, requires_grad=True)
    grpo_loss(logits, logits.detach(), [np.array([2] * 8)], [np.full(8, 0.9)], beta=0.0).backward()
    assert torch.allclose(logits.grad, torch.zeros(1, 7))


def test_update_moves_probability_toward_the_better_play():
    logits = torch.zeros(1, 7, requires_grad=True)
    opt = torch.optim.SGD([logits], lr=1.0)
    group = np.array([0, 0, 0, 0, 5, 5, 5, 5])
    for _ in range(20):
        loss = grpo_loss(logits, torch.zeros(1, 7), [group], [np.where(group == 5, 1.0, 0.6)], beta=0.0)
        opt.zero_grad(); loss.backward(); opt.step()
    p = torch.softmax(logits, -1)[0]
    assert p[5] > p[0] and p[5] > 1 / 7


def test_kl_penalty_holds_the_policy_near_the_reference():
    group, rewards = np.array([0] * 4 + [5] * 4), np.array([0.6] * 4 + [1.0] * 4)
    final = {}
    for beta in (0.0, 1.0):
        logits = torch.zeros(1, 7, requires_grad=True)
        opt = torch.optim.SGD([logits], lr=1.0)
        for _ in range(200):
            loss = grpo_loss(logits, torch.zeros(1, 7), [group], [rewards], beta)
            opt.zero_grad(); loss.backward(); opt.step()
        final[beta] = torch.softmax(logits, -1)[0, 5].item()
    assert final[1.0] < final[0.0]
