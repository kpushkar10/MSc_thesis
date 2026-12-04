"""
scaling the features, per match. Our 31 columns have very different sizes
(mfcc_1 about -240, centroid about 1,700, zero-crossing rate about 0.1). A z-score puts each column
on the same scale: "how many standard deviations above or below this match's usual value"

Every match is z-scored with its own mean and std (from all its windows, both halves)

usage:
    python handcrafted_features/models/logistic_regression/scaling.py check
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "handcrafted_features"))    # "extract", "labels", "windows", ...
from utils import utils
import extract                        # load_features()
import windows                        # the 31 feature names
import table


def z_score(x, mean, std):
    """(x - mean) / std for every column. A std of 0 (a column that never changes) is treated as 1."""
    return (x - mean) / np.where(std > 0, std, 1.0)


def match_mean_std(game):
    """Mean and std of every column over ALL windows of one match (both halves, ignored windows included)."""
    x = np.concatenate([extract.load_features(game, half) for half in utils.HALVES])
    return x.mean(axis=0), x.std(axis=0)


def scale_per_match(X, groups, split):
    """Scale every match of a table (from table.split_table) with its own mean and std."""
    scaled = np.empty_like(X)
    for number, game in enumerate(utils.games_in(split)):
        rows = groups == number                              # the rows of this match
        mean, std = match_mean_std(game)
        scaled[rows] = z_score(X[rows], mean, std)
    return scaled


def check_made_up():
    """Two tiny 'matches' with 3 windows each: B is recorded 10 dB louder than A all the time."""
    a = np.array([[-30.0], [-28.0], [-26.0]])
    b = np.array([[-20.0], [-18.0], [-16.0]])
    a_scaled = z_score(a, a.mean(axis=0), a.std(axis=0))[:, 0]
    b_scaled = z_score(b, b.mean(axis=0), b.std(axis=0))[:, 0]
    print(f"made up:  match A raw {a[:, 0]} -> scaled {np.round(a_scaled, 2)}")
    print(f"          match B raw {b[:, 0]} -> scaled {np.round(b_scaled, 2)}")
    assert np.allclose(a_scaled, [-1.2247, 0, 1.2247], atol=1e-4)
    assert np.allclose(a_scaled, b_scaled)
    assert z_score(np.array([[5.0]]), np.array([5.0]), np.array([0.0]))[0, 0] == 0   # std 0: no division by zero
    print("OK  after scaling, A and B are the same: only 'quiet / usual / loud for this match' is left")


def describe(name, X):
    """Mean and std of every column: the smallest and largest of the 31."""
    mean, std = X.mean(axis=0), X.std(axis=0)
    print(f"  {name:16s} column means {mean.min():9.2f} ... {mean.max():9.2f}   "
          f"column stds {std.min():7.3f} ... {std.max():7.3f}")


def match_volume(name, X, groups):
    """How different the matches are: the lowest and highest match average of rms_db_mean."""
    column = X[:, windows.WINDOW_FEATURE_NAMES.index("rms_db_mean")]
    match_means = [column[groups == g].mean() for g in np.unique(groups)]
    print(f"  {name:16s} match averages of rms_db_mean: {min(match_means):6.2f} ... {max(match_means):6.2f}")


def check_real():
    X_train, y_train, g_train = table.split_table("train")
    X_val, y_val, g_val = table.split_table("val")
    train_scaled = scale_per_match(X_train, g_train, "train")
    val_scaled = scale_per_match(X_val, g_val, "val")

    print("\nevery column: mean and std")
    describe("train raw", X_train)
    describe("train scaled", train_scaled)
    describe("val scaled", val_scaled)
    for scaled in [train_scaled, val_scaled]:
        assert np.isfinite(scaled).all()
        assert np.allclose(scaled.mean(axis=0), 0, atol=0.05) and np.allclose(scaled.std(axis=0), 1, atol=0.05)
    print("OK  every scaled column has mean about 0 and std about 1, no NaN or inf")

    print("\nbroadcast volume (train)")
    match_volume("raw (dB)", X_train, g_train)
    match_volume("scaled", train_scaled, g_train)

    print("\none feature on its own: chance that a goal window has a higher value than a not-goal window")
    print(f"  {'feature':14s} {'train raw':>10s} {'train scaled':>13s} {'val raw':>8s} {'val scaled':>11s}")
    for name in ["rms_db_mean", "rms_db_max", "centroid_mean", "mfcc_1_mean"]:
        k = windows.WINDOW_FEATURE_NAMES.index(name)
        aucs = [roc_auc_score(y, x[:, k]) for y, x in
                [(y_train, X_train), (y_train, train_scaled), (y_val, X_val), (y_val, val_scaled)]]
        print(f"  {name:14s} " + " ".join(f"{a:{w}.3f}" for a, w in zip(aucs, [10, 13, 8, 11])))


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check":
        # check_made_up()
        check_real()
