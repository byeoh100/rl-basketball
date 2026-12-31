"""Coach step 3: the surrogate model."""
import numpy as np
import torch

from plays import PLAY_NAMES
from surrogate import (THREE, TURNOVER, TWO, Surrogate, all_plays_from, gradient_check, loss_fn, train)


def test_backprop_by_hand_matches_autograd():
    by_hand, autograd = gradient_check()
    assert abs(by_hand - autograd) < 1e-6


def test_records_shot_type_and_make_chance_from_the_sim():
    rows = all_plays_from(50000)
    assert len(rows) == len(PLAY_NAMES)
    for obs, play, kind, make, ep, scheme in rows:
        assert kind in (TWO, THREE, TURNOVER)
        if kind == TURNOVER:
            assert make == 0.0 and ep == 0.0
        else:
            value = 3 if kind == THREE else 2
            assert abs(make * value - ep) < 1e-5            # expected points = make chance x value


def test_expected_points_follow_from_the_outcome_structure():
    model = Surrogate(np.zeros(4), np.ones(4))
    clues = torch.rand(5, 4) * 10
    play = torch.arange(5)
    logits, make = model(clues, play)
    p = torch.softmax(logits, 1)
    manual = p[:, TWO] * make[:, 0] * 2 + p[:, THREE] * make[:, 1] * 3
    assert torch.allclose(model.expected_points(clues, play), manual)
    assert model.all_plays(clues.numpy()).shape == (5, len(PLAY_NAMES))


def test_training_lowers_the_validation_loss():
    rows = [r for seed in range(50000, 50060) for r in all_plays_from(seed)]
    data = {"clues": np.array([r[0] for r in rows], dtype=np.float32), "play": np.array([r[1] for r in rows]),
            "kind": np.array([r[2] for r in rows]), "make": np.array([r[3] for r in rows], dtype=np.float32)}
    idx = np.arange(len(rows))
    tr, va = idx[: 40 * 7], idx[40 * 7:]
    untrained = Surrogate(data["clues"][tr].mean(0), data["clues"][tr].std(0))
    t = lambda k: torch.tensor(data[k])
    before, _, _ = loss_fn(untrained, t("clues")[va], t("play")[va], t("kind")[va], t("make")[va])
    model = train(data, tr, va, epochs=40, patience=40, verbose=False)
    after, _, _ = loss_fn(model, t("clues")[va], t("play")[va], t("kind")[va], t("make")[va])
    assert after.item() < before.item()
