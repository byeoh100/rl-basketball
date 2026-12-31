"""Coach step 6: the unseen defense stays unseen, configs and logs are complete."""
import json

from coach_env import CoachEnv
from defense import N_TRAINING_SCHEMES, SCHEME_NAMES
from rl import RLConfig, write_log


def test_training_never_draws_the_hybrid_defense():
    env = CoachEnv()
    drawn = {env.reset(seed=s)[1]["scheme_id"] for s in range(300)}
    assert drawn == set(range(N_TRAINING_SCHEMES))
    assert SCHEME_NAMES[3] == "hybrid"


def test_hybrid_is_tight_on_the_ball_and_sags_off_it():
    tight, hybrid, sag = CoachEnv(scheme_id=0), CoachEnv(scheme_id=3), CoachEnv(scheme_id=1)
    clue = lambda env, s: env.reset(seed=s)[0]
    for s in range(20):
        assert clue(hybrid, s)[0] < clue(sag, s)[0] - 1.0       # on-ball cushion like tight man
        assert clue(hybrid, s)[2] > clue(tight, s)[2] + 1.0     # off-ball sag like sagging man


def test_each_seed_trains_on_its_own_starts():
    a, b = RLConfig(seed=0), RLConfig(seed=1)
    assert a.first_start + a.seed_spacing <= b.first_start
    assert a.budget <= a.seed_spacing                           # even one new start per possession fits
    assert RLConfig(beta=0.05).name == "beta0.05" and RLConfig(seed=3).name == "beta0_seed3"


def test_run_log_records_settings_curve_and_results(tmp_path):
    cfg = RLConfig(beta=0.05, seed=2)
    path = write_log(cfg, [(0, 0.8, 0.0, 1.0, float("nan")), (320, 0.85, 0.1, 0.9, 0.2)],
                     {"points_sampled": 0.85}, 12.3, folder=str(tmp_path))
    log = json.load(open(path))
    assert log["config"]["beta"] == 0.05 and log["config"]["seed"] == 2
    assert len(log["curve"]) == 2 and log["held_out"]["points_sampled"] == 0.85
    assert "code_version" in log


def test_mix_and_match_draws_every_setting_within_its_range():
    from defense import RANDOM_CUSHION, RANDOM_ON_BALL, RANDOM_SAG, active_scheme
    env = CoachEnv(randomize_defense=True)
    screens, helps = set(), set()
    for s in range(200):
        env.reset(seed=s)
        sch = active_scheme(env.state)
        assert RANDOM_ON_BALL[0] <= sch.on_ball_distance <= RANDOM_ON_BALL[1]
        assert RANDOM_CUSHION[0] <= sch.cushion <= RANDOM_CUSHION[1]
        assert RANDOM_SAG[0] <= sch.max_sag <= RANDOM_SAG[1]
        screens.add(sch.screen); helps.add(sch.helps)
    assert screens == {"over", "under", "switch"} and helps == {True, False}


def test_mix_and_match_is_off_by_default_and_reproducible():
    from defense import active_scheme
    env = CoachEnv()
    env.reset(seed=5)
    assert env.state.defense.helps is None and env.state.defense.screen is None
    a, b = CoachEnv(randomize_defense=True), CoachEnv(randomize_defense=True)
    assert (a.reset(seed=9)[0] == b.reset(seed=9)[0]).all()
    assert a.step(0)[1] == b.step(0)[1]
