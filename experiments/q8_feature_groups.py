"""Q8: compares feature groups (RMS only, MFCCs only, MFCCs without MFCC 1, all) with LR and RF, plus loudness rules.

Usage: venv/bin/python experiments/q8_feature_groups.py check|run|explain
"""
import json
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "after_experiment"))
import pipeline
import compare
import logistic_regression
import random_forest
import common
import numpy as np
import pandas as pd

OUT_DIR = common.RESULTS_DIR / "q8_feature_groups"
NAMES = common.windows.WINDOW_FEATURE_NAMES


def columns(wanted):
    return [i for i, name in enumerate(NAMES) if wanted(name)]


GROUPS = {
    "rms_only": columns(lambda n: n.startswith("rms")),
    "mfcc_only": columns(lambda n: n.startswith(("mfcc", "delta"))),
    "mfcc_no_loudness": columns(lambda n: n.startswith(("mfcc", "delta")) and n not in ("mfcc_1_mean", "delta_1_mean")),
}
MODELS = {"logistic_regression": logistic_regression, "random_forest": random_forest}


def forest_grid(n_features):
    """Returns the random forest grid with a third of the group's features per split."""
    return [{"min_samples_leaf": leaf, "max_features": max(1, round(n_features / 3))}
            for leaf in [1000, 300, 100, 30, 10, 3]]


def fit_columns(X, y, module_fit, cols, **settings):
    return module_fit(X[:, cols], y, **settings)


def score_columns(model, X, module_score, cols):
    return module_score(model, X[:, cols])


def loudness_rule_4s():
    """Applies the loudness rule to rms_db_mean of the 4 s windows, threshold chosen on val."""
    parts = []
    for game in pipeline.utils.games_in("val"):
        raw = {h: common.load_raw(pipeline.SETUP, game, h)[:, NAMES.index("rms_db_mean")] for h in pipeline.utils.HALVES}
        low, high = min(r.min() for r in raw.values()), max(r.max() for r in raw.values())
        for h, r in raw.items():
            parts.append(pd.DataFrame({"game": game, "half": h, "time": common.window_times(len(r), pipeline.SETUP),
                                       "score": (r - low) / (high - low)}))
    per_match, _ = pipeline.sweep_thresholds(pd.concat(parts, ignore_index=True))
    t, _ = pipeline.baseline.choose_threshold(pipeline.baseline.summarise(per_match))
    return t, per_match[per_match["threshold"] == t]


def check():
    assert [len(c) for c in GROUPS.values()] == [3, 26, 24]
    for group, cols in GROUPS.items():
        print(f"OK  {group}: {len(cols)} numbers: {', '.join(NAMES[i] for i in cols)}")
    # with all columns the wrapper must equal the saved model
    X, y, _ = common.split_table(pipeline.SETUP, "train")
    every = list(range(len(NAMES)))
    model = fit_columns(X, y, logistic_regression.fit, every, C=0.1)
    saved = pipeline.joblib.load(pipeline.RESULTS_DIR / "logistic_regression" / "model.joblib")
    assert np.allclose(model.coef_, saved.coef_)
    print("OK  all 31 columns through this file = the saved logistic regression")


def difference(f1, a, b):
    """Paired F1 difference a minus b with a bootstrap range."""
    d = f1[a] - f1[b].loc[f1[a].index]
    low, high = common.threshold.bootstrap_range(d)
    return {"compared": f"{a} minus {b}", "f1_difference": d.mean(), "low": low, "high": high,
            "better": int((d > 1e-9).sum()), "worse": int((d < -1e-9).sum()),
            "verdict": "clearly better" if low > 0 else "clearly worse" if high < 0 else "no clear difference"}


def run():
    for model_name, module in MODELS.items():
        for group, cols in GROUPS.items():
            grid = forest_grid(len(cols)) if module is random_forest else module.GRID
            final = getattr(module, "final_fit", None)
            if (OUT_DIR / model_name / group / "summary.json").exists():
                print(f"{model_name} / {group}: already done")
                continue
            pipeline.run(group, grid, partial(fit_columns, module_fit=module.fit, cols=cols),
                         partial(score_columns, module_score=module.score, cols=cols),
                         final_fit=final and partial(fit_columns, module_fit=final, cols=cols),
                         note=f"{len(cols)} of the 31 features: {', '.join(NAMES[i] for i in cols)}",
                         results_dir=OUT_DIR / model_name)

    rows, f1 = [], {}
    for name, (t, per_match) in {"baseline (O3)": compare.load_baseline(), "baseline, 4 s windows": loudness_rule_4s()}.items():
        rows.append(compare.describe(name, t, per_match))
        f1[name] = per_match.set_index("game")["f1"]
    pairs = [difference(f1, "baseline, 4 s windows", "baseline (O3)")]
    for model_name in MODELS:
        for group in [*GROUPS, "all_features"]:
            folder = pipeline.RESULTS_DIR / "fixed_cutoff" / model_name if group == "all_features" else OUT_DIR / model_name / group
            summary = json.loads((folder / "summary.json").read_text())
            per_match = pd.read_csv(folder / "val_per_match.csv")
            name = f"{model_name}: {group}"
            rows.append({**compare.describe(name, summary["threshold"], per_match, summary["cv_ap"]),
                         "settings": pipeline.label(summary["settings"])})
            f1[name] = per_match.set_index("game")["f1"]
        m = model_name + ": "
        pairs += [difference(f1, m + "rms_only", "baseline (O3)"), difference(f1, m + "rms_only", "baseline, 4 s windows"),
                  difference(f1, m + "mfcc_only", m + "rms_only"), difference(f1, m + "mfcc_no_loudness", m + "rms_only"),
                  difference(f1, m + "all_features", m + "rms_only"), difference(f1, m + "all_features", m + "mfcc_only"),
                  difference(f1, m + "mfcc_only", m + "mfcc_no_loudness")]
    table, pairs = pd.DataFrame(rows).round(4), pd.DataFrame(pairs).round(4)
    table.to_csv(OUT_DIR / "comparison.csv", index=False)
    pairs.to_csv(OUT_DIR / "comparison_pairs.csv", index=False)
    print("\n" + table.to_string(index=False) + "\n\n" + pairs.to_string(index=False))


def explain():
    """Separates the effect of learning and of per-match scaling for RMS only."""
    model = pipeline.joblib.load(OUT_DIR / "logistic_regression" / "rms_only" / "model.joblib")
    features = {g: common.match_features(pipeline.SETUP, g) for g in pipeline.utils.games_in("val")}
    with logistic_regression.model_1.quiet_matmul():
        learned = {g: {h: model.decision_function(x[:, GROUPS["rms_only"]]) for h, x in halves.items()}
                   for g, halves in features.items()}
    loudness = {g: {h: x[:, NAMES.index("rms_db_mean")].astype(float) for h, x in halves.items()}
                for g, halves in features.items()}
    rows, f1 = [], {}
    for name, scores, per_match_scale in [("loudness rule, scaled per match (= baseline, 4 s windows)", loudness, True),
                                          ("loudness rule, fixed cut-off", loudness, False),
                                          ("learned RMS only, fixed cut-off (as in Q8)", learned, False),
                                          ("learned RMS only, scaled per match", learned, True)]:
        parts = []
        for game, halves in scores.items():
            low, high = min(v.min() for v in halves.values()), max(v.max() for v in halves.values())
            for h, v in halves.items():
                parts.append(pd.DataFrame({"game": game, "half": h, "time": common.window_times(len(v), pipeline.SETUP),
                                           "score": (v - low) / (high - low) if per_match_scale else 1 / (1 + np.exp(-v))}))
        per_match, _ = pipeline.sweep_thresholds(pd.concat(parts, ignore_index=True))
        t, _ = pipeline.baseline.choose_threshold(pipeline.baseline.summarise(per_match))
        chosen = per_match[per_match["threshold"] == t]
        rows.append(compare.describe(name, t, chosen))
        f1[name] = chosen.set_index("game")["f1"]
    table = pd.DataFrame(rows).round(4).drop(columns="cv_ap")
    table.to_csv(OUT_DIR / "why_rms_only_is_low.csv", index=False)
    names = list(f1)
    print(table.to_string(index=False))
    print(pd.DataFrame([difference(f1, names[3], names[0]), difference(f1, names[3], names[2])]).round(4).to_string(index=False))


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check":
        check()
    elif action == "run":
        run()
    elif action == "explain":
        explain()
