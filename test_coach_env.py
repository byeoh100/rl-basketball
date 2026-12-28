"""The play-calling coach's environment (coach step 1)."""
import numpy as np
from gymnasium.utils.env_checker import check_env

from coach_env import CLUE_NAMES, CoachEnv, CUSHION_SPREAD, OFF_BALL_SPREAD, SAG_SPREAD
from defense import SCHEMES
from plays import new_possession, set_up_possession, call_play


def test_passes_gymnasiums_checker():
    check_env(CoachEnv(), skip_render_check=True)


def test_observation_is_only_the_four_clues():
    """No privileged information: the scheme's name and drawn settings stay in info, never in obs."""
    env = CoachEnv()
    obs, info = env.reset(seed=3)
    assert obs.shape == (len(CLUE_NAMES),) and env.observation_space.contains(obs)
    assert {"scheme_id", "on_ball_distance", "cushion", "max_sag"} <= set(info)


def test_same_seed_same_possession():
    a, b = CoachEnv(), CoachEnv()
    oa, _ = a.reset(seed=11)
    ob, _ = b.reset(seed=11)
    assert np.allclose(oa, ob)
    ra = a.step(2)[1]
    rb = b.step(2)[1]
    assert ra == rb


def test_every_possession_terminates_in_one_step():
    env = CoachEnv()
    for seed in range(5):
        env.reset(seed=seed)
        _, reward, terminated, truncated, info = env.step(seed % 7)
        assert terminated and not truncated
        assert 0.0 <= reward <= 3.0 and info["outcome"]


def test_drawn_settings_live_in_the_state_within_their_ranges():
    env = CoachEnv()
    for seed in range(40):
        env.reset(seed=seed)
        d = env.state.defense
        base = SCHEMES[d.scheme_id]
        assert abs(d.on_ball_distance - base.on_ball_distance) <= CUSHION_SPREAD + 1e-9
        assert abs(d.cushion - base.cushion) <= OFF_BALL_SPREAD + 1e-9
        assert 0.0 <= d.max_sag <= 1.0 and abs(d.max_sag - base.max_sag) <= SAG_SPREAD + 1e-9


def test_schemes_overlap_but_are_usually_readable():
    """Design target: the scheme is identifiable from the clues most of the time, not always (~90%)."""
    env = CoachEnv()
    X, y = [], []
    for seed in range(600):
        obs, info = env.reset(seed=seed)
        X.append(obs)
        y.append(info["scheme_id"])
    X, y = np.array(X), np.array(y)
    Z = (X - X.mean(0)) / X.std(0)
    train, test = np.arange(600) < 400, np.arange(600) >= 400
    d = ((Z[test][:, None, :] - Z[train][None, :, :]) ** 2).sum(-1)
    nearest = np.argsort(d, 1)[:, :7]
    pred = np.array([np.bincount(y[train][r], minlength=3).argmax() for r in nearest])
    accuracy = (pred == y[test]).mean()
    assert 0.80 <= accuracy <= 0.97


def test_variation_off_replays_old_possessions_exactly():
    """Splitting setup from the play call must not change any existing seed."""
    for seed in range(5):
        old = new_possession(seed % 7, seed, seed % 3)
        new = set_up_possession(seed, seed % 3)
        call_play(new, seed % 7)
        assert all(np.allclose(p.pos, q.pos) for p, q in zip(old.players, new.players))
        assert old.defense.on_ball_distance is None and new.defense.cushion is None


def test_no_pass_while_the_handler_is_mid_shot():
    """Found by running all 7 plays from 1,200 randomized starts: a pick play's finish phase
    tried to pass while the handler's pull-up was in its release (seed 20651, pick and pop right)."""
    env = CoachEnv()
    env.reset(seed=20651)
    _, _, terminated, _, info = env.step(3)
    assert terminated and info["outcome"]
