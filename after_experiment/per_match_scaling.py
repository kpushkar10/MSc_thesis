"""Compares a fixed cut-off with min-max per-match score scaling for the three saved models on val.

Usage: venv/bin/python after_experiment/per_match_scaling.py
"""
import json

import pipeline
import compare
import logistic_regression
import random_forest
import svm
import numpy as np
import pandas as pd

common, utils = pipeline.common, pipeline.utils
OUT_DIR = pipeline.RESULTS_DIR / "per_match_scaling"
FIXED_DIR = pipeline.RESULTS_DIR / "fixed_cutoff"
MODULES = {"logistic_regression": logistic_regression, "random_forest": random_forest, "svm": svm}


def curves(name, model, scaled):
    parts = []
    for game, halves in FEATURES.items():
        raw = {h: MODULES[name].raw_score(model, x) for h, x in halves.items()}
        on_0_1 = pipeline.scale_match(raw, how="min-max")
        for h, r in raw.items():
            if scaled:
                s = on_0_1[h]
            else:
                s = r if name == "random_forest" else 1 / (1 + np.exp(-r))
            parts.append(pd.DataFrame({"game": game, "half": h, "time": common.window_times(len(r), pipeline.SETUP),
                                       "score": s}))
    return pd.concat(parts, ignore_index=True)


def difference(f1, a, b):
    """Paired F1 difference a minus b with a 95 % bootstrap range."""
    d = f1[a] - f1[b].loc[f1[a].index]
    low, high = common.threshold.bootstrap_range(d)
    return {"compared": f"{a} minus {b}", "f1_difference": d.mean(), "low": low, "high": high,
            "better": int((d > 1e-9).sum()), "worse": int((d < -1e-9).sum()),
            "verdict": "clearly better" if low > 0 else "clearly worse" if high < 0 else "no clear difference"}


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FEATURES = {g: common.match_features(pipeline.SETUP, g) for g in utils.games_in("val")}
    rows, f1 = [], {}
    for name in compare.MODELS:
        model = pipeline.joblib.load(pipeline.RESULTS_DIR / name / "model.joblib")
        summary = json.loads((FIXED_DIR / name / "summary.json").read_text())
        for scaled in [False, True]:
            key = f"{name}, {'scaled' if scaled else 'fixed'}"
            per_match, _ = pipeline.sweep_thresholds(curves(name, model, scaled))
            by_threshold = pipeline.baseline.summarise(per_match)
            t, best = pipeline.baseline.choose_threshold(by_threshold)
            chosen = per_match[per_match["threshold"] == t]
            if scaled:
                by_threshold.to_csv(OUT_DIR / f"{name}_val_by_threshold.csv", index=False)
                chosen.to_csv(OUT_DIR / f"{name}_val_per_match.csv", index=False)
                near = by_threshold[by_threshold["f1"] > best["f1"] - 0.01]["threshold"]
                print(f"{key}: threshold {t}; F1 within 0.01 of the best for {near.min()} to {near.max()}")
            else:
                assert t == summary["threshold"] and round(float(best["f1"]), 4) == summary["val_f1"], key
                print(f"OK  {key}: the same threshold and F1 as the saved result")
            rows.append(compare.describe(key, t, chosen))
            f1[key] = chosen.set_index("game")["f1"]
    t, per_match = compare.load_baseline()
    f1["baseline"] = per_match.set_index("game")["f1"]

    pairs = [difference(f1, f"{m}, scaled", f"{m}, fixed") for m in compare.MODELS]
    pairs += [difference(f1, f"{m}, scaled", "baseline") for m in compare.MODELS]
    pairs += [difference(f1, "random_forest, scaled", "logistic_regression, scaled"),
              difference(f1, "svm, scaled", "logistic_regression, scaled"),
              difference(f1, "svm, scaled", "random_forest, scaled")]
    table, pairs = pd.DataFrame(rows).drop(columns="cv_ap").round(4), pd.DataFrame(pairs).round(4)
    table.to_csv(OUT_DIR / "comparison.csv", index=False)
    pairs.to_csv(OUT_DIR / "comparison_pairs.csv", index=False)
    print("\n" + table.to_string(index=False) + "\n\n" + pairs.to_string(index=False))
