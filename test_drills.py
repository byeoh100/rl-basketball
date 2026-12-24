"""
Drills as regression tests: movement must keep matching the NBA benchmarks.
Run:  pytest   (or: python test_drills.py)
"""
from drills import lane_agility, sprint_75ft, sprint_and_stop


def test_three_quarter_sprint_matches_the_combine():
    assert 3.2 <= sprint_75ft()["3/4-court sprint (s)"] <= 3.4       # combine: 3.3 +/- 0.1 s


def test_lane_agility_matches_the_combine():
    assert 10.8 <= lane_agility()["lane agility (s)"] <= 11.7          # combine: mostly 11.0-11.5 s


def test_sprint_and_stop_lands_cleanly():
    r = sprint_and_stop()
    assert r["stop error (ft)"] < 0.1 and r["overshoot (ft)"] < 0.2 and "reversals 0" in r["motion"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed:", name)
