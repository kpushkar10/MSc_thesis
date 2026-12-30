"""Trains and evaluates logistic regression on the 4 s / 2 s windows.

Usage: venv/bin/python after_experiment/logistic_regression.py
"""
import pipeline
import model_1
import sweep

GRID = [{"C": c} for c in sweep.C_VALUES]


def fit(X, y, C):
    return model_1.fit(X, y, C)


score = model_1.goal_probability


def raw_score(model, X):
    """Returns the decision function (score before the sigmoid)."""
    with model_1.quiet_matmul():
        return model.decision_function(X)


if __name__ == "__main__":
    pipeline.run("logistic_regression", GRID, fit, score, raw_score=raw_score)
