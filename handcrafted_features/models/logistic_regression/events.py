"""Turns window probabilities into events: per-match scaling, model probability, 5-window smoothing, baseline detect().

Usage:
    python handcrafted_features/models/logistic_regression/events.py check
    python handcrafted_features/models/logistic_regression/events.py plot 2
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "handcrafted_features"))
from utils import utils
from baseline import baseline
import extract
import labels  
import scaling
import model_1
import sweep

LOUDNESS_COLOR = "#257de0"
PROBABILITY_COLOR = "#f47230"
GOAL_COLOR = "#666666"
TEXT_COLOR = "#191919"
MUTED_TEXT = "#666666"
GRID_COLOR = "#e6e6e6"


def load_c():
    """Returns the saved C."""
    return json.loads((sweep.RESULTS_DIR / sweep.CHOICE_JSON).read_text())["C"]


def probability_curve(model, game):
    """Returns the smoothed goal probability of every window of a match."""
    mean, std = scaling.match_mean_std(game)
    curve = {}
    for half in utils.HALVES:
        x = scaling.z_score(extract.load_features(game, half), mean, std)
        p = model_1.goal_probability(model, x)
        curve[half] = uniform_filter1d(p, size=baseline.SMOOTH_WINDOWS, mode="nearest")
    return curve


def detect_match(curve, threshold):
    """Runs the baseline detect() on the probability curve of both halves."""
    return baseline.detect_match(curve, threshold)


def held_out_model(number, c):
    """Trains a model on the folds that do not contain the given training match."""
    X, y, groups = model_1.scaled_train_table()
    for fold, (fit_rows, check_rows) in enumerate(GroupKFold(n_splits=sweep.N_FOLDS).split(X, y, groups)):
        if number in set(groups[check_rows]):
            assert number not in set(groups[fit_rows])
            return model_1.fit(X[fit_rows], y[fit_rows], c), fold


def check_made_up():
    """Checks smoothing and detect() on a synthetic probability curve."""
    p = np.zeros(400)
    p[100:110] = 0.99
    p[300] = 0.99
    smooth = uniform_filter1d(p, size=baseline.SMOOTH_WINDOWS, mode="nearest")
    assert np.isclose(smooth[105], 0.99) and np.isclose(smooth[300], 0.99 / 5)
    events = baseline.detect(smooth, 0.9)
    assert events == [utils.window_times(400)[102]], events
    print(f"OK  a 5 s bump gives one event at {events[0]} s; a single high window is smoothed down to "
          f"{smooth[300]:.3f} and gives no event")


def plot_match(game, curve, loudness, threshold, out_file):
    """Plots the probability and loudness curves of both halves with the goals."""
    goals = utils.load_goals(game)
    fig, axes = plt.subplots(2, 1, figsize=(14, 6.5), sharey=True)
    for ax, half in zip(axes, utils.HALVES):
        minutes = utils.window_times(len(curve[half])) / 60
        ax.plot(minutes, loudness[half], color=LOUDNESS_COLOR, linewidth=1.0, label="loudness (baseline, 0-1)")
        ax.plot(minutes, curve[half], color=PROBABILITY_COLOR, linewidth=1.0, label="goal probability (model)")
        ax.axhline(threshold, color=MUTED_TEXT, linewidth=0.8, linestyle=":")
        for goal in goals[half]:
            ax.axvline(goal / 60, color=GOAL_COLOR, linestyle="--", linewidth=1.2)
            ax.text(goal / 60, 1.02, " goal", color=MUTED_TEXT, fontsize=8, va="bottom")
        # line labels at the right end, spaced apart
        y_loud, y_prob = loudness[half][-1], curve[half][-1]
        if abs(y_loud - y_prob) < 0.08:
            middle = (y_loud + y_prob) / 2
            y_loud, y_prob = (middle + 0.04, middle - 0.04) if y_loud >= y_prob else (middle - 0.04, middle + 0.04)
        ax.text(minutes[-1], y_loud, "  loudness", color=TEXT_COLOR, fontsize=8, va="center")
        ax.text(minutes[-1], y_prob, "  probability", color=TEXT_COLOR, fontsize=8, va="center")
        ax.set_xlim(0, minutes[-1])
        ax.set_ylim(0, 1)
        ax.set_title(f"half {half}", loc="left", fontsize=10, color=TEXT_COLOR)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
        ax.tick_params(colors=MUTED_TEXT)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(GRID_COLOR)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8,
                   labelcolor=TEXT_COLOR)
    axes[-1].set_xlabel("minutes into the half", color=MUTED_TEXT)
    fig.suptitle(f"{game}\n(model trained without this match; dotted line: example threshold {threshold})",
                 fontsize=10, color=TEXT_COLOR)
    fig.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=120)
    plt.close(fig)


def check_match(number):
    """Checks a real training match with a model that never saw it."""
    game = utils.games_in("train")[number]
    c = load_c()
    model, fold = held_out_model(number, c)
    curve = probability_curve(model, game)
    loudness = baseline.loudness_curve(game)
    goals = utils.load_goals(game)
    print(game)
    print(f"C = {c} (from {sweep.CHOICE_JSON}); model trained on the folds without this match (it is in fold {fold})")

    for half in utils.HALVES:
        n = len(extract.load_features(game, half))
        assert len(curve[half]) == n == len(loudness[half]), (len(curve[half]), n, len(loudness[half]))
        assert np.isfinite(curve[half]).all() and curve[half].min() >= 0 and curve[half].max() <= 1
    print("OK  one value per window (the same number as the loudness curve), all between 0 and 1")

    print("\nhow high is the curve? (both halves together)")
    p = np.concatenate([curve[h] for h in utils.HALVES])
    y = np.concatenate([labels.label_windows(goals[h], len(curve[h])) for h in utils.HALVES])
    print(f"  mean near goals (within 5 s): {p[y == labels.GOAL].mean():.3f}   elsewhere: {p[y == labels.NOT_GOAL].mean():.3f}")
    for level in [0.5, 0.9, 0.95, 0.99]:
        print(f"  windows above {level:<4}: {100 * (p > level).mean():5.2f}%")

    print("\nevents at a few example thresholds (the real threshold is chosen on val in chunk 23):")
    for threshold in [0.9, 0.95, 0.98, 0.99]:
        events = detect_match(curve, threshold)
        s = utils.score_match(goals, events)
        print(f"  {threshold:<5} {len(events[1]) + len(events[2]):3d} events  tp {s['tp']} fp {s['fp']} fn {s['fn']}  "
              f"P {s['precision']:.2f} R {s['recall']:.2f} F1 {s['f1']:.2f}")
    print(f"  goals: half 1 {[utils.mmss(t) for t in goals[1]]}, half 2 {[utils.mmss(t) for t in goals[2]]}")

    out_file = sweep.RESULTS_DIR / f"logreg_curve_train_{number}.png"
    plot_match(game, curve, loudness, 0.95, out_file)
    print(f"\nsaved {out_file}")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check":
        check_made_up()
    elif action == "plot":
        check_match(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
