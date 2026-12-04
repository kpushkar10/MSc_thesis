"""
the training table of a whole split.
X       features: one row per window, 31 columns (chunk 16)
y       labels: 1 goal or 0 not a goal (chunk 17); the ignored windows are left out
groups  which match each row comes from (0, 1, 2, ...), so a match is never split up

usage:
    python handcrafted_features/models/logistic_regression/table.py check
"""
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "handcrafted_features"))    # "extract", "labels", "windows"
from utils import utils
import extract                        # load_features()
import labels                         # label_windows()
import windows


def split_table(split):
    """X, y and groups for every window of every match in one split (train or val), without ignored windows."""
    assert split in labels.LABEL_SPLITS, "no labels for test before O6"
    X_parts, y_parts, group_parts = [], [], []
    for number, game in enumerate(utils.games_in(split)):
        goals = utils.load_goals(game)
        for half in utils.HALVES:
            x = extract.load_features(game, half)              # (windows, 31)
            y = labels.label_windows(goals[half], len(x))      # (windows,)  1 / 0 / -1
            keep = y != labels.IGNORE                          # True for every window we train on
            X_parts.append(x[keep])
            y_parts.append(y[keep])
            group_parts.append(np.full(keep.sum(), number, dtype=np.int16))   # this match's number, once per row
    return np.concatenate(X_parts), np.concatenate(y_parts), np.concatenate(group_parts)


def check_split(split):
    start = time.time()
    X, y, groups = split_table(split)
    print(f"{split}: built in {time.time() - start:.1f} s")
    print(f"  X {X.shape} {X.dtype} ({X.nbytes / 1e6:.0f} MB),  y {y.shape},  groups {groups.shape}")
    print(f"  y: {int((y == 1).sum()):,} goal, {int((y == 0).sum()):,} not a goal, "
          f"{int((y == labels.IGNORE).sum())} ignored  -> {100 * y.mean():.2f}% goal")
    print(f"  groups: {len(np.unique(groups))} matches, from {groups.min()} to {groups.max()}")
    assert len(X) == len(y) == len(groups)
    assert X.shape[1] == len(windows.WINDOW_FEATURE_NAMES)
    assert set(np.unique(y)) == {0, 1}                       # no -1 left
    assert len(np.unique(groups)) == len(utils.games_in(split))
    assert (np.diff(groups) >= 0).all()                      # each match's rows sit together, in order

    # do the labels fit the features? goal windows should be louder than the others
    for name in ["rms_db_mean", "rms_db_max", "centroid_mean"]:
        column = X[:, windows.WINDOW_FEATURE_NAMES.index(name)]
        print(f"  {name:14s} mean: goal {column[y == 1].mean():8.1f}   not a goal {column[y == 0].mean():8.1f}")
    return X, y, groups


def check_neighbours(X):
    """Why groups matter: the next window of the same match is almost a copy."""
    rms = X[:, windows.WINDOW_FEATURE_NAMES.index("rms_db_mean")]
    print(f"\ncorrelation of rms_db_mean with the window 1 row later: {np.corrcoef(rms[:-1], rms[1:])[0, 1]:.3f}"
          f" and 1000 rows later: {np.corrcoef(rms[:-1000], rms[1000:])[0, 1]:.3f}")


def check_folds(X, y, groups):
    """GroupKFold: 5 folds, and no match is ever on both sides."""
    print("\nGroupKFold(5) on train:")
    for fold, (fit_rows, check_rows) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
        fit_matches, check_matches = set(groups[fit_rows]), set(groups[check_rows])
        assert not fit_matches & check_matches                # no match in both parts
        print(f"  fold {fold}: train on {len(fit_matches)} matches ({len(fit_rows):,} rows), "
              f"check on {len(check_matches)} matches ({len(check_rows):,} rows, "
              f"{int(y[check_rows].sum())} goal windows)")
    print("OK  no match is in both parts of any fold")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check":
        X, y, groups = check_split("train")
        print()
        check_split("val")
        try:
            split_table("test")
        except AssertionError as error:
            print(f"\nOK  test refused: {error}")
        check_neighbours(X)
        check_folds(X, y, groups)
