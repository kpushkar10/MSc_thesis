"""Times one fit plus held-out scoring on fold 0 for YAMNet features.

Usage:
    venv/bin/python after_experiment/yamnet/time_fits.py rf 100 32       (min_samples_leaf, max_features)
    venv/bin/python after_experiment/yamnet/time_fits.py svm 0.0001 10   (gamma, C)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pipeline
import random_forest
import svm

from sklearn.model_selection import GroupKFold

if __name__ == "__main__":
    kind, a, b = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    X, y, groups = pipeline.common.split_table(pipeline.YAMNET_SETUP, "train")
    fit_rows, check_rows = next(GroupKFold(n_splits=pipeline.N_FOLDS).split(X, y, groups))
    if kind == "rf":
        fit, score, settings = random_forest.fit, random_forest.score, {"min_samples_leaf": int(a), "max_features": int(b)}
    else:
        fit, score, settings = svm.fit, svm.score, {"gamma": a, "C": b}
    start = time.time()
    r = pipeline.one_fit(fit, score, settings, 0, X, y, fit_rows, check_rows)
    print(kind, r, f"total {time.time() - start:.0f} s", flush=True)
