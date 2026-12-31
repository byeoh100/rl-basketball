"""Coach step 4: the rulebook expert and the cloned policy."""
import numpy as np

from imitation import (GIVE_AND_GO_INSIDE, ISOLATION, PICK_AND_POP_LEFT, Policy, demonstrations, entropy,
                       rulebook, train_clone)


def test_rulebook_follows_the_agreed_rules():
    #                 cushion, gap, sag, help
    assert rulebook(np.array([4.0, 9.0, 3.8, 10.0])) == PICK_AND_POP_LEFT     # sagging off the ball
    assert rulebook(np.array([4.8, 9.0, 2.0, 10.0])) == PICK_AND_POP_LEFT     # loose on the ball
    assert rulebook(np.array([3.0, 5.0, 1.5, 17.0])) == GIVE_AND_GO_INSIDE    # pressuring
    assert rulebook(np.array([4.0, 9.0, 2.7, 12.0])) == ISOLATION             # looks like a switch
    assert rulebook(np.array([3.0, 5.0, 4.0, 17.0])) == PICK_AND_POP_LEFT     # rule 1 comes first


def test_demonstrations_are_labelled_by_the_rulebook():
    clues, plays = demonstrations(30)
    assert clues.shape == (30, 4)
    assert all(rulebook(c) == p for c, p in zip(clues, plays))
    assert np.array_equal(demonstrations(30)[0], clues)                       # reproducible


def test_policy_outputs_a_probability_for_each_play():
    p = Policy(np.zeros(4), np.ones(4)).probs(np.random.rand(5, 4))
    assert p.shape == (5, 7)
    assert np.allclose(p.sum(1), 1)


def test_clone_copies_the_expert_and_smoothing_keeps_it_unsure():
    clues, plays = demonstrations(1500)
    vc, vp = demonstrations(300, first_seed=200000)
    smooth = train_clone(clues, plays, vc, vp, epochs=150)
    plain = train_clone(clues, plays, vc, vp, smoothing=0.0, epochs=150)
    assert (smooth.probs(vc).argmax(1) == vp).mean() > 0.95
    assert entropy(smooth.probs(vc)) > 0.3 > entropy(plain.probs(vc))
