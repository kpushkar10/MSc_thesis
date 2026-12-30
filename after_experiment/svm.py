"""Trains and evaluates an RBF SVM on the 4 s / 2 s windows, trained on all goal windows plus sampled negatives.

Usage: venv/bin/python after_experiment/svm.py
"""
import pipeline
import numpy as np
from sklearn.svm import SVC

NEGATIVES_PER_GOAL = 10
GRID = [{"gamma": g, "C": c} for g in [0.001, 0.003, 0.01, 0.03] for c in [0.1, 1.0, 10.0]]
# extended grid
GRID = [{"gamma": 0.0003, "C": 10.0}, {"gamma": 0.0003, "C": 100.0}] + GRID[:3] + [{"gamma": 0.001, "C": 100.0}] + GRID[3:]


def sample(y, seed=0):
    """Returns all goal rows plus NEGATIVES_PER_GOAL random negative rows per goal."""
    goal, other = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    picked = np.random.default_rng(seed).choice(other, size=min(len(other), NEGATIVES_PER_GOAL * len(goal)), replace=False)
    return np.sort(np.concatenate([goal, picked]))


def fit(X, y, gamma, C):
    rows = sample(y)
    return SVC(kernel="rbf", gamma=gamma, C=C, class_weight="balanced", cache_size=500).fit(X[rows], y[rows])


def score(model, X):
    return 1 / (1 + np.exp(-model.decision_function(X)))


def raw_score(model, X):
    """Returns the decision function."""
    return model.decision_function(X)


if __name__ == "__main__":
    pipeline.run("svm", GRID, fit, score, raw_score=raw_score, jobs=8,
                 note=f"RBF kernel, trained on all goal windows + {NEGATIVES_PER_GOAL} random others per goal window")
