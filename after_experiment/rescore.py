"""Re-evaluates the saved models with median-max scaling, after checking min-max reproduces the saved F1.

Usage: venv/bin/python after_experiment/rescore.py
"""
import json
import sys
from pathlib import Path

import pipeline
import joblib
import pandas as pd

import logistic_regression
import random_forest
import svm

MODELS = [  # (features, name, module, setup, results folder, min-max folder)
    ("31 features", "logistic_regression", logistic_regression, pipeline.SETUP, pipeline.RESULTS_DIR, pipeline.RESULTS_DIR / "min_max"),
    ("31 features", "random_forest", random_forest, pipeline.SETUP, pipeline.RESULTS_DIR, pipeline.RESULTS_DIR / "min_max"),
    ("31 features", "svm", svm, pipeline.SETUP, pipeline.RESULTS_DIR, pipeline.RESULTS_DIR / "min_max"),
    ("YAMNet", "logistic_regression", logistic_regression, pipeline.YAMNET_SETUP, pipeline.YAMNET_RESULTS_DIR,
     pipeline.YAMNET_RESULTS_DIR / "min_max"),
]
SCRATCH = pipeline.RESULTS_DIR / "rescore_check"


def rescore(features, name, module, setup, results_dir, min_max_dir):
    saved = json.loads((min_max_dir / name / "summary.json").read_text())
    assert saved["cut_off"] == "scores scaled per match", saved["cut_off"]
    model = joblib.load(results_dir / name / "model.joblib")
    keep = {k: saved[k] for k in ["final_fit_seconds", "minutes_this_run"]}
    args = (name, model, saved["settings"], saved["cv_ap"], module.score, module.raw_score, setup, saved["note"])

    pipeline.SCALING = "min-max"
    check = pipeline.evaluate(SCRATCH / features.replace(" ", "_") / name, *args, extra=keep)
    assert (check["val_f1"], check["threshold"]) == (saved["val_f1"], saved["threshold"]), (check, saved)
    print(f"OK  {features} {name}: min-max again gives the saved F1 {saved['val_f1']}", flush=True)

    pipeline.SCALING = "median-max"
    new = pipeline.evaluate(results_dir / name, *args, extra=keep)

    old_f1 = pd.read_csv(min_max_dir / name / "val_per_match.csv").set_index("game")["f1"]
    new_f1 = pd.read_csv(results_dir / name / "val_per_match.csv").set_index("game")["f1"].loc[old_f1.index]
    difference = new_f1 - old_f1
    low, high = pipeline.common.threshold.bootstrap_range(difference)
    return {"features": features, "model": name,
            "threshold_min_max": saved["threshold"], "threshold_median_max": new["threshold"],
            "f1_min_max": saved["val_f1"], "f1_median_max": new["val_f1"],
            "f1_difference": round(float(difference.mean()), 4), "low": round(float(low), 4), "high": round(float(high), 4),
            "better": int((difference > 1e-9).sum()), "worse": int((difference < -1e-9).sum()),
            "verdict": "clearly better" if low > 0 else "clearly worse" if high < 0 else "no clear difference",
            "events_min_max": saved["events_per_match"], "events_median_max": new["events_per_match"],
            "no_event_matches_median_max": new["matches_without_event"]}


if __name__ == "__main__":
    rows = [rescore(*m) for m in MODELS]
    table = pd.DataFrame(rows)
    table.to_csv(pipeline.RESULTS_DIR / "rescore_median_max.csv", index=False)
    print("\nmedian-max minus min-max scaling (79 val matches, 95 % bootstrap range)")
    print(table.to_string(index=False))
