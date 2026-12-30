"""Chooses C by GroupKFold(5) on the train matches: the smallest C within one standard error of the best AP.

Usage: python handcrafted_features/models/logistic_regression/sweep.py run
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "handcrafted_features"))
from utils import utils
import model_1

C_VALUES = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
N_FOLDS = 5
RESULTS_DIR = utils.RESULTS_DIR
SWEEP_CSV = "logreg_c_sweep.csv"
CHOICE_JSON = "logreg_c.json"


def sweep():
    """Fits every C on every fold and returns AP and AUC per fit."""
    X, y, groups = model_1.scaled_train_table()
    folds = list(GroupKFold(n_splits=N_FOLDS).split(X, y, groups))
    rows = []
    for c in C_VALUES:
        for fold, (fit_rows, check_rows) in enumerate(folds):
            start = time.time()
            model = model_1.fit(X[fit_rows], y[fit_rows], c)
            probabilities = model_1.goal_probability(model, X[check_rows])
            rows.append({
                "C": c,
                "fold": fold,
                "check_matches": len(np.unique(groups[check_rows])),
                "ap": average_precision_score(y[check_rows], probabilities),
                "auc": roc_auc_score(y[check_rows], probabilities),
                "biggest_weight": float(np.abs(model.coef_).max()),
                "steps": int(model.n_iter_[0]),
                "seconds": time.time() - start,
            })
            r = rows[-1]
            print(f"C={c:<7g} fold {fold}: AP {r['ap']:.3f}  AUC {r['auc']:.3f}  "
                  f"biggest weight {r['biggest_weight']:.2f}  ({r['steps']} steps, {r['seconds']:.1f} s)")
    return pd.DataFrame(rows)


def summarise(per_fold):
    """Returns the mean AP per C and its paired difference from the best C."""
    summary = per_fold.groupby("C").agg(
        ap_mean=("ap", "mean"), ap_min=("ap", "min"), ap_max=("ap", "max"),
        auc_mean=("auc", "mean"), biggest_weight=("biggest_weight", "mean"),
    )
    table = per_fold.pivot(index="C", columns="fold", values="ap")
    best_c = summary["ap_mean"].idxmax()
    difference = table.sub(table.loc[best_c], axis=1)
    summary["diff_mean"] = difference.mean(axis=1)
    summary["diff_se"] = difference.std(axis=1) / np.sqrt(N_FOLDS)
    summary["not_worse"] = summary["diff_mean"] + summary["diff_se"] >= 0
    return summary.reset_index(), best_c


def choose_c(summary):
    """Returns the smallest C that is not clearly worse than the best."""
    return float(summary.loc[summary["not_worse"], "C"].min())


def run():
    start = time.time()
    per_fold = sweep()
    assert len(per_fold) == len(C_VALUES) * N_FOLDS
    assert np.isfinite(per_fold[["ap", "auc", "biggest_weight"]].to_numpy()).all()

    summary, best_c = summarise(per_fold)
    print(f"\n{len(per_fold)} fits in {time.time() - start:.0f} s\n")
    print(summary.to_string(index=False, float_format="{:.4f}".format,
                            formatters={"C": "{:g}".format}))

    print("\nAP of every fit (rows: C, columns: fold). The folds differ much more than the C values do:")
    print(per_fold.pivot(index="C", columns="fold", values="ap").round(3).to_string())

    chosen = choose_c(summary)
    chosen_row = summary[summary["C"] == chosen].iloc[0]
    best_row = summary[summary["C"] == best_c].iloc[0]
    print(f"\nbest mean AP: C={best_c:g} with {best_row['ap_mean']:.4f}")
    print(f"chosen: C={chosen:g} with {chosen_row['ap_mean']:.4f}  (the smallest C not clearly worse: "
          f"difference {chosen_row['diff_mean']:+.4f}, standard error {chosen_row['diff_se']:.4f})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(RESULTS_DIR / SWEEP_CSV, index=False)
    (RESULTS_DIR / CHOICE_JSON).write_text(json.dumps({
        "C": chosen,
        "rule": "smallest C with (mean AP difference from best C, per fold) + 1 standard error >= 0",
        "tuned_on": f"train, GroupKFold({N_FOLDS}) by match",
        "mean_ap": round(float(chosen_row["ap_mean"]), 4),
        "difference_from_best": round(float(chosen_row["diff_mean"]), 4),
        "difference_se": round(float(chosen_row["diff_se"]), 4),
        "best_C_by_mean": float(best_c),
        "best_mean_ap": round(float(best_row["ap_mean"]), 4),
    }, indent=2))
    print(f"saved {RESULTS_DIR / SWEEP_CSV} and {RESULTS_DIR / CHOICE_JSON}")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "run":
        run()
