"""Re-scores the Q3, Q6, Q7 and Q8 setups with min-max per-match score scaling.

Usage: venv/bin/python experiments/recheck_per_match_scaling.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "after_experiment"))
import pipeline
import common
import compare
import logistic_regression
import random_forest
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

import q3_overlap
import q3_overlap_4s
import q6_q7_combined
import q6_window_length
import q7_context
import q7_context_4s
import q8_feature_groups as q8

OUT_DIR = common.RESULTS_DIR / "recheck_per_match_scaling"
REFERENCE, FOUR_S = common.REFERENCE, q3_overlap_4s.FOUR_S
HALF_OVERLAP, SMOOTHED, NO_OVERLAP = q3_overlap_4s.NEW_SETUPS

# results folder of every setup
SAVED = {}
for module, setups in [(q6_window_length, q6_window_length.SETUPS), (q3_overlap, q3_overlap.SETUPS[1:]),
                       (q7_context, q7_context.SETUPS[1:]), (q6_q7_combined, [q6_q7_combined.COMBINED]),
                       (q3_overlap_4s, q3_overlap_4s.NEW_SETUPS), (q7_context_4s, [q7_context_4s.NEIGHBOURS])]:
    for s in setups:
        SAVED[s] = module.OUT_DIR / s.name.replace(" ", "_").replace("/", "-").replace("±", "pm")

# first setup of each question is the reference
QUESTIONS = {
    "Q6 window length (0.5 s hop)": [REFERENCE, *[s for s in q6_window_length.SETUPS if s != REFERENCE]],
    "Q3 overlap, 1 s windows": [REFERENCE, q3_overlap.SETUPS[1]],
    "Q3 overlap, 4 s windows": [HALF_OVERLAP, NO_OVERLAP, SMOOTHED, FOUR_S],
    "Q7 context, 1 s windows": [REFERENCE, *q7_context.SETUPS[1:]],
    "Q6 + Q7 combined, against the 4 s window": [FOUR_S, q6_q7_combined.COMBINED],
    "Q7 context, 4 s windows": [HALF_OVERLAP, q7_context_4s.NEIGHBOURS],
    "final choice against the first setup": [REFERENCE, HALF_OVERLAP],
}


def best(per_match):
    """Returns the threshold with the best mean F1 and its rows."""
    t, _ = pipeline.baseline.choose_threshold(pipeline.baseline.summarise(per_match))
    return t, per_match[per_match["threshold"] == t]


def curves(raw_by_game, setup, scaled):
    """Returns the val window scores, scaled per match or as fixed probabilities."""
    parts = []
    for game, raw in raw_by_game.items():
        size = common.smooth_size(setup)
        if scaled:
            s = pipeline.scale_match({h: uniform_filter1d(r, size=size, mode="nearest") for h, r in raw.items()}, how="min-max")
        else:
            s = {h: uniform_filter1d(1 / (1 + np.exp(-r)), size=size, mode="nearest") for h, r in raw.items()}
        for h, v in s.items():
            parts.append(pd.DataFrame({"game": game, "half": h, "time": common.window_times(len(v), setup), "score": v}))
    return pd.concat(parts, ignore_index=True)


def recheck_setup(setup):
    """Refits a setup's logistic regression, checks the saved fixed result, then scores it scaled per match."""
    file = OUT_DIR / "setups" / f"{SAVED[setup].name}.csv"
    if file.exists():
        per_match = pd.read_csv(file)
        return float(per_match["threshold"].iloc[0]), per_match
    saved = json.loads((SAVED[setup] / "summary.json").read_text())
    X, y, _ = common.split_table(setup, "train")
    model = logistic_regression.fit(X, y, saved["C"])
    del X, y
    raw = {}
    for game in pipeline.utils.games_in("val"):
        raw[game] = {h: logistic_regression.raw_score(model, x).astype(float)
                     for h, x in common.match_features(setup, game).items()}
    t, fixed = best(pipeline.sweep_thresholds(curves(raw, setup, scaled=False))[0])
    assert t == saved["threshold"] and abs(fixed["f1"].mean() - saved["val_f1"]) < 1e-3, (setup.name, t, fixed["f1"].mean())
    t, per_match = best(pipeline.sweep_thresholds(curves(raw, setup, scaled=True))[0])
    file.parent.mkdir(parents=True, exist_ok=True)
    per_match.to_csv(file, index=False)
    print(f"OK  {setup.name}: fixed F1 {fixed['f1'].mean():.4f} as saved; scaled per match {per_match['f1'].mean():.4f}", flush=True)
    return t, per_match


def recheck_groups():
    """Scores the saved Q8 feature-group models scaled per match."""
    result = {}
    for model_name, module in q8.MODELS.items():
        for group in ["rms_only", "mfcc_only", "mfcc_no_loudness", "all_features"]:
            folder = pipeline.RESULTS_DIR / model_name if group == "all_features" else q8.OUT_DIR / model_name / group
            cols = list(range(len(q8.NAMES))) if group == "all_features" else q8.GROUPS[group]
            model = pipeline.joblib.load(folder / "model.joblib")
            scores = pipeline.val_curves(model, None, lambda m, X: module.raw_score(m, X[:, cols]))
            result[f"{model_name}: {group}"] = best(pipeline.sweep_thresholds(scores)[0])
    return result


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scaled = {s: recheck_setup(s) for s in SAVED}

    rows, pairs = [], []
    for question, setups in QUESTIONS.items():
        f1 = {s.name: scaled[s][1].set_index("game")["f1"] for s in setups}
        for s in setups:
            saved = json.loads((SAVED[s] / "summary.json").read_text())
            rows.append({"question": question, "fixed_f1": saved["val_f1"],
                         **compare.describe(s.name, *scaled[s])})
            if s != setups[0]:
                old = pd.read_csv(SAVED[s] / "val_per_match.csv").set_index("game")["f1"]
                old_first = pd.read_csv(SAVED[setups[0]] / "val_per_match.csv").set_index("game")["f1"]
                before = q8.difference({"a": old, "b": old_first}, "a", "b")["verdict"]
                pairs.append({"question": question, **q8.difference(f1, s.name, setups[0].name), "verdict_fixed": before})

    groups = recheck_groups()
    f1 = {name: per_match.set_index("game")["f1"] for name, (t, per_match) in groups.items()}
    t, rule = q8.loudness_rule_4s()
    f1["baseline, 4 s windows"] = rule.set_index("game")["f1"]
    old_table = pd.read_csv(q8.OUT_DIR / "comparison.csv").set_index("model")["f1"]
    old_pairs = pd.read_csv(q8.OUT_DIR / "comparison_pairs.csv").set_index("compared")["verdict"]
    for name, (t, per_match) in groups.items():
        rows.append({"question": "Q8 features", "fixed_f1": old_table[name], **compare.describe(name, t, per_match)})
    for m in q8.MODELS:
        for a, b in [("rms_only", None), ("mfcc_only", "rms_only"), ("mfcc_no_loudness", "rms_only"),
                     ("all_features", "rms_only"), ("all_features", "mfcc_only"), ("mfcc_only", "mfcc_no_loudness")]:
            d = q8.difference(f1, f"{m}: {a}", f"{m}: {b}" if b else "baseline, 4 s windows")
            pairs.append({"question": "Q8 features", **d, "verdict_fixed": old_pairs[d["compared"]]})

    table = pd.DataFrame(rows).drop(columns="cv_ap").round(4)
    pairs = pd.DataFrame(pairs).round(4)
    pairs["answer_changed"] = pairs["verdict"] != pairs["verdict_fixed"]
    table.to_csv(OUT_DIR / "comparison.csv", index=False)
    pairs.to_csv(OUT_DIR / "comparison_pairs.csv", index=False)
    print("\n" + table.to_string(index=False) + "\n\n" + pairs.to_string(index=False))


if __name__ == "__main__":
    main()
