"""
Tests for the Day 4 plays and defensive schemes. Run:  pytest   (or: python test_plays.py)
"""
import numpy as np

from defense import SCHEMES, defender_of, update_help, update_screens
from plays import PLAY_NAMES, new_possession, play_possession
from state import Held, Team


def test_every_play_finishes_against_every_scheme():
    for pid in range(len(PLAY_NAMES)):
        for sid in range(3):
            s = play_possession(pid, seed=pid * 10 + sid, scheme_id=sid)
            assert s.done and s.result is not None


def test_possessions_are_reproducible():
    a, b = play_possession(0, seed=7, scheme_id=1), play_possession(0, seed=7, scheme_id=1)
    assert a.events == b.events and a.result == b.result


def test_shots_are_tagged():
    tags = {play_possession(pid, seed, 1).result.shot_tag for pid in range(7) for seed in range(5)}
    assert tags - {None} <= {"designed", "improvised", "forced"}


def test_switch_swaps_once_then_cools_down():
    s = new_possession(0, seed=0, scheme_id=2)
    d0 = defender_of(s, 0)
    s.players[1].pos = d0.pos + np.array([1.5, 0.0])     # a teammate right on the handler's defender
    update_screens(s, SCHEMES[2])
    assert defender_of(s, 0) is not d0                     # switched
    update_screens(s, SCHEMES[2])                          # same screen next tick
    assert defender_of(s, 1) is d0                         # no swap back during the cooldown


def test_sagging_man_helps_and_rotates_on_a_drive():
    s = new_possession(6, seed=0, scheme_id=1)
    h = s.players[0]
    h.pos = np.array([25.0, 12.0])                          # 6.75 ft from the rim
    defender_of(s, 0).pos = np.array([25.0, 20.0])         # beaten: behind him
    update_help(s, SCHEMES[1])
    assert s.defense.helper is not None and s.defense.rotator is not None
    assert s.defense.helper != s.defense.rotator


def test_tight_man_never_helps():
    s = new_possession(6, seed=0, scheme_id=0)
    s.players[0].pos = np.array([25.0, 12.0])
    defender_of(s, 0).pos = np.array([25.0, 20.0])
    update_help(s, SCHEMES[0])
    assert s.defense.helper is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed:", name)
