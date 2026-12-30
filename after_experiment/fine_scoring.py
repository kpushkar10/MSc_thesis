"""Scores the saved models on 4 s windows every 0.5 s (smoothed, min-max scaled) and compares with every 2 s.

Usage: venv/bin/python after_experiment/fine_scoring.py
"""
import pipeline
import compare
import logistic_regression
import random_forest
import svm
import pandas as pd
from joblib import Parallel, delayed
from per_match_scaling import difference
from scipy.ndimage import uniform_filter1d

common, utils = pipeline.common, pipeline.utils
FINE = common.Setup("4 s window", window_s=4.0)
OUT_DIR = pipeline.RESULTS_DIR / "fine_scoring"
MODULES = {"logistic_regression": logistic_regression, "random_forest": random_forest, "svm": svm}


def game_curve(name, model, game):
    raw = {h: MODULES[name].raw_score(model, x) for h, x in common.match_features(FINE, game).items()}
    smooth = {h: uniform_filter1d(r.astype(float), size=common.smooth_size(FINE), mode="nearest") for h, r in raw.items()}
    return pd.concat([pd.DataFrame({"game": game, "half": h, "time": common.window_times(len(s), FINE), "score": s})
                      for h, s in pipeline.scale_match(smooth, how="min-max").items()])


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, f1 = [], {}
    for name in compare.MODELS:
        old = pd.read_csv(pipeline.RESULTS_DIR / name / "val_per_match.csv")
        model = pipeline.joblib.load(pipeline.RESULTS_DIR / name / "model.joblib")
        jobs = 8 if name == "svm" else 1
        curves = pd.concat(Parallel(n_jobs=jobs)(delayed(game_curve)(name, model, g) for g in utils.games_in("val")),
                           ignore_index=True)
        per_match, _ = pipeline.sweep_thresholds(curves)
        by_threshold = pipeline.baseline.summarise(per_match)
        t, _ = pipeline.baseline.choose_threshold(by_threshold)
        new = per_match[per_match["threshold"] == t]
        by_threshold.to_csv(OUT_DIR / f"{name}_val_by_threshold.csv", index=False)
        new.to_csv(OUT_DIR / f"{name}_val_per_match.csv", index=False)
        for label, at, d in [("every 2 s", old["threshold"].iloc[0], old), ("every 0.5 s", t, new)]:
            rows.append(compare.describe(f"{name}, {label}", at, d))
            f1[f"{name}, {label}"] = d.set_index("game")["f1"]
        print(name, "done", flush=True)
    both = pd.read_csv(common.RESULTS_DIR / "recheck_per_match_scaling" / "setups" / "4_s_window.csv")
    rows.append(compare.describe("logistic_regression, TRAINED and scored every 0.5 s", both["threshold"].iloc[0], both))
    f1["LR trained every 0.5 s"] = both.set_index("game")["f1"]

    fine = [f"{m}, every 0.5 s" for m in compare.MODELS]
    pairs = [difference(f1, f"{m}, every 0.5 s", f"{m}, every 2 s") for m in compare.MODELS]
    pairs += [difference(f1, "LR trained every 0.5 s", fine[0]), difference(f1, fine[1], fine[0]),
              difference(f1, fine[2], fine[0]), difference(f1, fine[2], fine[1])]
    table, pairs = pd.DataFrame(rows).drop(columns="cv_ap").round(4), pd.DataFrame(pairs).round(4)
    table.to_csv(OUT_DIR / "comparison.csv", index=False)
    pairs.to_csv(OUT_DIR / "comparison_pairs.csv", index=False)
    print("\n" + table.to_string(index=False) + "\n\n" + pairs.to_string(index=False))
