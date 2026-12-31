"""Fixes from the Dec 31 audit: setup overlap, missing files and folders, the surrogate reward, the explorer's weights."""
import numpy as np

from coach_env import CoachEnv
from paths import out
from physics import PLAYER_RADIUS
from plays import MIN_CUSHION


def test_no_defender_starts_inside_his_man_even_in_the_noisier_world():
    env = CoachEnv(scheme_id=0, cushion_spread=1.5, sag_spread=0.6, off_ball_spread=2.0)
    for seed in range(300):
        env.reset(seed=seed)
        d = env.state.defense
        assert d.on_ball_distance >= MIN_CUSHION and d.cushion >= MIN_CUSHION
        handler, defender = env.state.players[0], env.state.players[5]
        assert np.hypot(*(handler.pos - defender.pos)) >= 2 * PLAYER_RADIUS - 1e-9


def test_out_makes_the_folder(tmp_path):
    path = tmp_path / "new" / "deeper" / "file.png"
    assert out(str(path)) == str(path) and path.parent.is_dir()


def test_world_table_builds_a_missing_file_without_a_pool(tmp_path):
    from robustness import world_table
    t = world_table(dict(scheme_id=3), 90000, str(tmp_path / "eval" / "tiny.npz"), n=4)
    assert t["R"].shape == (4, 7) and (tmp_path / "eval" / "tiny.npz").exists()
    ref = np.load("eval/eval_hybrid.npz")
    assert np.allclose(t["R"], ref["R"][:4])                 # same seeds, same numbers as the saved table


def test_mix_and_match_defenses_carry_no_scheme_label():
    _, info = CoachEnv(randomize_defense=True).reset(seed=1)
    assert info["scheme_id"] == -1 and info["scheme"] == "mix-and-match"


def test_rl_can_train_on_surrogate_predictions_without_simulating():
    from imitation import rulebook
    from rl import RLConfig, train
    table = dict(np.load("eval/eval_table.npz"))
    expert = np.array([rulebook(c) for c in table["clues"]])
    policy, curve = train(RLConfig(reward="surrogate", budget=300), None, table, expert)   # no pool: no sim
    assert curve[-1][0] >= 300 and np.allclose(policy.probs(table["clues"][:5]).sum(1), 1)
    assert RLConfig(reward="surrogate").name == "beta0_in_surrogate"


def test_explorer_weights_reproduce_the_pytorch_coaches():
    from export_explorer import COACHES, policy_json
    from robustness import load_policy
    clues = np.array([[3.0, 5.0, 1.5, 17.0], [4.9, 9.0, 4.2, 9.0], [4.0, 9.0, 2.7, 12.0]], dtype=np.float32)
    for _, path in COACHES:
        w = policy_json(path)
        x = (clues - np.array(w["mean"])) / np.array(w["std"])
        for i, (W, b) in enumerate(w["layers"]):
            x = x @ np.array(W).T + np.array(b)
            if i < 2:
                x = np.maximum(x, 0)
        p = np.exp(x - x.max(1, keepdims=True))
        assert np.allclose(p / p.sum(1, keepdims=True), load_policy(path).probs(clues), atol=1e-4)
