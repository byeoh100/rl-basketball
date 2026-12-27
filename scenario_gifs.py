"""
Scenario GIFs: full 5-on-5 possessions picked to show specific behaviors
(driving line, contained instinct, kick-outs, pick and roll, the shot flight).
For each scenario it searches seeds until a possession matches, then records it.
Run:  python scenario_gifs.py   (writes scenario_*.gif)
"""
from defense import SCHEME_NAMES
from demo_plays import draw_gif
from plays import PLAY_NAMES, play_possession


def ev(state) -> str:
    return " ".join(state.events)


def made(state) -> bool:
    return state.result is not None and state.result.points > 0


def missed(state) -> bool:
    return state.result is not None and state.result.shot_tag is not None and state.result.points == 0


SCENARIOS = [
    # (file, play, scheme, description, test on the finished possession)
    ("scenario_iso_beats_tight", 6, 0, "isolation: driver gets past and scores",
     lambda s: "turns the corner" in ev(s) and made(s) and s.result.shot_distance < 5),
    ("scenario_iso_contained_reset", 6, 0, "isolation: contained, resets, attacks again",
     lambda s: "backs out to reset" in ev(s) and s.result.shot_tag is not None),
    ("scenario_iso_kickout_sag", 6, 1, "isolation vs help defense: kick-out three",
     lambda s: "pass 0 ->" in ev(s) and made(s) and s.result.points == 3),
    ("scenario_pnr_sag", 0, 1, "pick and roll vs sagging man",
     lambda s: made(s)),
    ("scenario_pop_switch_miss", 2, 2, "pick and pop vs switch: a miss",
     lambda s: missed(s)),
    ("scenario_give_go_switch", 5, 2, "give and go vs switch",
     lambda s: made(s) and "phase -> go" in ev(s)),
    ("scenario_contained_pass", 0, 0, "pick and roll vs tight man: handler contained, passes out",
     lambda s: "passes out" in ev(s) and made(s)),
]


def find_and_draw(name, play, scheme, desc, test, max_seeds=300):
    for seed in range(max_seeds):
        state = play_possession(play, seed, scheme)
        if test(state):
            state, frames = play_possession(play, seed, scheme, record=True)
            title = f"{PLAY_NAMES[play]} vs {SCHEME_NAMES[scheme]}: {state.result.outcome.value}"
            draw_gif(frames, f"{name}.gif", title)
            return seed, state
    return None, None


if __name__ == "__main__":
    for name, play, scheme, desc, test in SCENARIOS:
        seed, state = find_and_draw(name, play, scheme, desc, test)
        if state is None:
            print(f"{name}: no matching possession found ({desc})")
            continue
        print(f"{name}.gif  (seed {seed}) {desc}")
        for e in state.events:
            print("     ", e)
