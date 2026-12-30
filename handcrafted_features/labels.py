"""Window labels: 1 goal (centre within 5 s of a goal), -1 ignored (5-30 s after a goal), 0 otherwise.

Usage:
    python handcrafted_features/labels.py show 2
    python handcrafted_features/labels.py count
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path.cwd()))
from utils import utils

GOAL, NOT_GOAL, IGNORE = 1, 0, -1
IGNORE_AFTER_S = 30.0          # seconds after a goal that are ignored
LABEL_SPLITS = ["train", "val"]


def label_windows(goal_times, n):
    """Returns one label per window (1, 0 or -1) for a half with n windows."""
    times = utils.window_times(n)
    labels = np.full(n, NOT_GOAL, dtype=np.int8)
    for goal in goal_times:                           # 5-30 s after a goal: ignore
        after = times - goal
        labels[(after > utils.TOLERANCE_S) & (after <= IGNORE_AFTER_S)] = IGNORE
    for goal in goal_times:                           # within 5 s of a goal: goal (overrides ignore)
        labels[np.abs(times - goal) <= utils.TOLERANCE_S] = GOAL
    return labels


def counts(labels):
    """Counts the windows with each label."""
    return {name: int((labels == value).sum())
            for name, value in [("goal", GOAL), ("not_goal", NOT_GOAL), ("ignore", IGNORE)]}


def check_made_up():
    """Checks label_windows on synthetic halves with known labels."""
    n = 200
    times = utils.window_times(n)
    cases = [
        # (description, goals, goal, not_goal, ignore)
        ("no goals",                           [],             0,   200,      0),
        ("one goal at 50 s",                   [50.0],         21,  129,      50),
        ("goal at 2 s (start of the half)",    [2.0],          14,  136,      50),
        ("goal at 98 s (end of the half)",     [98.0],         15,  185,      0),
        ("goals at 50 s and 70 s",             [50.0, 70.0],   42,  89,       69),
    ]
    for name, goals, goal, not_goal, ignore in cases:
        c = counts(label_windows(goals, n))
        assert (c["goal"], c["not_goal"], c["ignore"]) == (goal, not_goal, ignore), (name, c)
        print(f"OK  {name:34s} {c}")

    labels = label_windows([50.0], n)
    at = {t: labels[np.argmin(np.abs(times - t))] for t in [44.5, 45.0, 55.0, 55.5, 80.0, 80.5]}
    assert list(at.values()) == [NOT_GOAL, GOAL, GOAL, IGNORE, IGNORE, NOT_GOAL], at
    print("OK  edges for the goal at 50 s:", {f"{t} s": int(v) for t, v in at.items()})


def strip(labels):
    """Returns the labels as characters: . not a goal, G goal, x ignored."""
    return "".join({GOAL: "G", NOT_GOAL: ".", IGNORE: "x"}[v] for v in labels)


def show(number):
    """Prints the labels around the first goal of a training match."""
    game = utils.games_in("train")[number]
    goals = utils.load_goals(game)
    half = 1 if goals[1] else 2
    goal = goals[half][0]
    n = utils.n_windows(sf.info(str(utils.audio_path(game, half))).frames)
    labels = label_windows(goals[half], n)
    times = utils.window_times(n)

    near = (times >= goal - 10) & (times <= goal + 40)
    print(game)
    print(f"half {half}, goal at {utils.mmss(goal)} ({goal} s), {n} windows")
    print(f"windows from {times[near][0]:.1f} s to {times[near][-1]:.1f} s, one character per window (0.5 s):")
    print(" ", strip(labels[near]))
    print("  . not a goal   G goal (within 5 s)   x ignore (5-30 s after)")
    print("whole half:", counts(labels))


def count_split(split):
    """Returns label totals for every half of a split."""
    assert split in LABEL_SPLITS, "test labels are only used in O6"
    total = {"goal": 0, "not_goal": 0, "ignore": 0}
    n_goals = 0
    for game in utils.games_in(split):
        goals = utils.load_goals(game)
        for half in utils.HALVES:
            n = utils.n_windows(sf.info(str(utils.audio_path(game, half))).frames)
            for name, value in counts(label_windows(goals[half], n)).items():
                total[name] += value
            n_goals += len(goals[half])
    all_windows = sum(total.values())
    print(f"{split:5s} {len(utils.games_in(split))} matches, {n_goals} goals, {all_windows:,} windows: {total}  "
          f"-> {100 * total['goal'] / all_windows:.2f}% goal")
    return total


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check":
        check_made_up()
    elif action == "show":
        show(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    elif action == "count":
        for split in LABEL_SPLITS:
            count_split(split)
