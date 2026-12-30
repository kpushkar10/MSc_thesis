"""Trains and evaluates a random forest on the 4 s / 2 s windows.

Usage: venv/bin/python after_experiment/random_forest.py
"""
import pipeline
from sklearn.ensemble import RandomForestClassifier

SEARCH_TREES, FINAL_TREES = 100, 300   # trees during cross-validation, trees in the final model
GRID = [{"min_samples_leaf": leaf, "max_features": m} for leaf in [1000, 300, 100, 30, 10] for m in [5, 10]]
# extended grid
GRID += [{"min_samples_leaf": 10, "max_features": 20},
         {"min_samples_leaf": 3, "max_features": 10}, {"min_samples_leaf": 3, "max_features": 20}]


def fit(X, y, min_samples_leaf, max_features, n_trees=SEARCH_TREES):
    model = RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=min_samples_leaf, max_features=max_features,
                                   class_weight="balanced", max_samples=0.5, n_jobs=-1, random_state=0)
    return model.fit(X, y)


def final_fit(X, y, **settings):
    return fit(X, y, n_trees=FINAL_TREES, **settings)


def score(model, X):
    return model.predict_proba(X)[:, 1]


raw_score = score


if __name__ == "__main__":
    pipeline.run("random_forest", GRID, fit, score, raw_score=raw_score, final_fit=final_fit,
                 note=f"{FINAL_TREES} trees ({SEARCH_TREES} while choosing the settings), each on a random half of the windows")
