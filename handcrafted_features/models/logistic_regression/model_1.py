"""Fits a first logistic regression (C = 1) on train fold 0 and inspects its weights.

Usage: python handcrafted_features/models/logistic_regression/model_1.py check
"""
import sys
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "handcrafted_features"))
import windows
import table
import scaling

C = 1.0
NAMES = windows.WINDOW_FEATURE_NAMES


def scaled_train_table():
    """Returns the train table with every match z-scored."""
    X, y, groups = table.split_table("train")
    return scaling.scale_per_match(X, groups, "train"), y, groups


@contextmanager
def quiet_matmul():
    """Suppresses numpy's spurious matmul floating-point warnings."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
        yield


def fit(X, y, c=C):
    """Fits a balanced logistic regression."""
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=1000)
    with quiet_matmul():
        model.fit(X, y)
    assert np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all(), "the weights are not finite"
    return model


def goal_probability(model, X):
    """Returns the goal probability of every row."""
    with quiet_matmul():
        probabilities = model.predict_proba(X)[:, 1]
    assert np.isfinite(probabilities).all(), "the probabilities are not finite"
    return probabilities


def sigmoid(score):
    """Maps a score to 0-1."""
    return 1 / (1 + np.exp(-score))


def show_weights(model):
    weights = model.coef_[0]
    order = np.argsort(weights)
    print("\nbiggest positive weights (higher value -> more likely a goal):")
    for k in order[::-1][:5]:
        print(f"  {NAMES[k]:15s} {weights[k]:+.3f}")
    print("biggest negative weights (higher value -> less likely a goal):")
    for k in order[:5]:
        print(f"  {NAMES[k]:15s} {weights[k]:+.3f}")
    print(f"starting number (intercept): {model.intercept_[0]:+.3f}")


def worked_example(model, X, y, probabilities):
    """Recomputes the probability of the most confident goal window by hand."""
    goal_rows = np.where(y == 1)[0]
    row = goal_rows[np.argmax(probabilities[goal_rows])]
    contributions = model.coef_[0] * X[row]
    top = np.argsort(np.abs(contributions))[::-1][:3]
    rest = contributions.sum() - contributions[top].sum()
    score = contributions.sum() + model.intercept_[0]

    print("\nworked example: one goal window from the 14 unseen matches")
    for k in top:
        print(f"  {NAMES[k]:15s} value {X[row, k]:+6.2f} x weight {model.coef_[0][k]:+.3f} = {contributions[k]:+6.2f}")
    print(f"  the other 28 features together                  = {rest:+6.2f}")
    print(f"  starting number                                  = {model.intercept_[0]:+6.2f}")
    print(f"  score = {score:+.2f}  ->  probability = 1 / (1 + e^{-score:.2f}) = {sigmoid(score):.4f}")
    assert np.isclose(sigmoid(score), probabilities[row])
    print(f"OK  the same as model.predict_proba: {probabilities[row]:.4f}")


def check():
    X, y, groups = scaled_train_table()
    fit_rows, check_rows = next(GroupKFold(n_splits=5).split(X, y, groups))
    X_fit, y_fit, X_check, y_check = X[fit_rows], y[fit_rows], X[check_rows], y[check_rows]
    print(f"train on {len(np.unique(groups[fit_rows]))} matches: {len(y_fit):,} windows, {int(y_fit.sum()):,} goal")
    print(f"check on {len(np.unique(groups[check_rows]))} matches: {len(y_check):,} windows, {int(y_check.sum()):,} goal")

    class_weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_fit)
    print(f"\nclass_weight='balanced': a not-goal window counts {class_weights[0]:.2f}, "
          f"a goal window counts {class_weights[1]:.1f} ({class_weights[1] / class_weights[0]:.0f}x more)")

    start = time.time()
    model = fit(X_fit, y_fit)
    print(f"\ntrained in {time.time() - start:.1f} s ({model.n_iter_[0]} steps), all weights finite")
    show_weights(model)

    probabilities = goal_probability(model, X_check)
    worked_example(model, X_check, y_check, probabilities)

    print("\nwhy accuracy is useless here (14 unseen matches):")
    always_no = np.zeros_like(y_check)
    print(f"  always say 'no goal':       accuracy {accuracy_score(y_check, always_no):.3f}, finds 0 goal windows")
    flagged = probabilities > 0.5
    print(f"  our model (above 0.5):      accuracy {accuracy_score(y_check, flagged):.3f}, "
          f"finds {int((flagged & (y_check == 1)).sum())} of {int(y_check.sum())} goal windows")

    guess = y_check.mean()
    ap_model = average_precision_score(y_check, probabilities)
    ap_loudness = average_precision_score(y_check, X_check[:, NAMES.index("rms_db_mean")])
    print("\naverage precision (1 = perfect):")
    print(f"  guessing                    {guess:.3f}")
    print(f"  loudness alone (scaled)     {ap_loudness:.3f}")
    print(f"  our model (31 features)     {ap_model:.3f}  ({ap_model / guess:.0f}x guessing)")
    assert ap_model > 3 * guess

    print(f"\n'balanced' probabilities are scores, not true chances: the average probability is "
          f"{probabilities.mean():.3f}, but only {guess:.3f} of the windows are goal windows")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check":
        check()
