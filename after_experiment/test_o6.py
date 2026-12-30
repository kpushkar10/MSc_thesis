"""Scores the baseline and the six saved models on the test matches with frozen thresholds, and compares them.

Usage: venv/bin/python after_experiment/test_o6.py
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import pipeline
import joblib
import numpy as np
import pandas as pd

import logistic_regression as lr
import random_forest as rf
import svm
from baseline import baseline

common, utils = pipeline.common, pipeline.utils
OUT = pipeline.RESULTS_DIR / "test"

# name, results folder, module, setup
MODELS = [
    ("31 features, logistic regression", pipeline.RESULTS_DIR / "logistic_regression", lr, pipeline.SETUP),
    ("31 features, random forest", pipeline.RESULTS_DIR / "random_forest", rf, pipeline.SETUP),
    ("31 features, SVM", pipeline.RESULTS_DIR / "svm", svm, pipeline.SETUP),
    ("YAMNet, logistic regression", pipeline.YAMNET_RESULTS_DIR / "logistic_regression", lr, pipeline.YAMNET_SETUP),
    ("YAMNet, random forest", pipeline.YAMNET_RESULTS_DIR / "random_forest", rf, pipeline.YAMNET_SETUP),
    ("YAMNet, SVM", pipeline.YAMNET_RESULTS_DIR / "svm", svm, pipeline.YAMNET_SETUP),
]
BASELINE = "loudness baseline"


def model_events(model, raw_score, setup, split, threshold):
    """Returns {game: {half: [event times]}} for one split."""
    events = {}
    for game in utils.games_in(split):
        x = common.match_features(setup, game)
        scaled = pipeline.scale_match({h: raw_score(model, x[h]) for h in utils.HALVES})
        events[game] = {h: common.detect(common.window_times(len(s), setup), s, threshold) for h, s in scaled.items()}
    return events


def baseline_events(split, threshold):
    return {game: baseline.detect_match(baseline.loudness_curve(game), threshold) for game in utils.games_in(split)}


def score(events):
    return pd.DataFrame([{"game": g, **utils.score_match(utils.load_goals(g), e)} for g, e in events.items()])


def check_val(name, events, saved_file):
    """Asserts the re-scored val matches equal the saved val result."""
    now = score(events).set_index("game")
    saved = pd.read_csv(saved_file).set_index("game")
    assert set(now.index) == set(saved.index) and len(now) == 79, name
    for k in ["tp", "fp", "fn"]:
        assert (now[k] == saved.loc[now.index, k]).all(), f"{name}: val {k} differs from the saved result"
    print(f"  OK  val reproduced: F1 {now['f1'].mean():.4f} (saved {saved['f1'].mean():.4f})", flush=True)


def describe(name, threshold, per_match, val_f1):
    tp, fp, fn = (int(per_match[k].sum()) for k in ["tp", "fp", "fn"])
    low, high = common.threshold.bootstrap_range(per_match["f1"])
    return {"model": name, "threshold": threshold, "val_f1": val_f1,
            "test_f1": per_match["f1"].mean(), "test_f1_low": low, "test_f1_high": high,
            "change_from_val": per_match["f1"].mean() - val_f1,
            "precision": per_match["precision"].mean(), "recall": per_match["recall"].mean(),
            "pooled_f1": 2 * tp / (2 * tp + fp + fn), "goals_found": tp, "goals_missed": fn, "false_alarms": fp,
            "events_per_match": (tp + fp) / len(per_match),
            "no_event_matches": int(((per_match["tp"] + per_match["fp"]) == 0).sum()),
            "matches_with_f1_0": int((per_match["f1"] == 0).sum())}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    assert pipeline.SCALING == "median-max"
    test_games = utils.games_in("test")
    assert len(test_games) == 83
    rows, f1, all_events = [], {}, []

    print(f"\n== {BASELINE}", flush=True)
    b = json.loads((utils.RESULTS_DIR / "baseline_threshold.json").read_text())
    saved_val = pd.read_csv(utils.RESULTS_DIR / "threshold_sweep_val_per_match.csv")
    saved_val = saved_val[saved_val["threshold"] == b["threshold"]]
    saved_val.to_csv(OUT / "_baseline_val_saved.csv", index=False)
    check_val(BASELINE, baseline_events("val", b["threshold"]), OUT / "_baseline_val_saved.csv")
    (OUT / "_baseline_val_saved.csv").unlink()
    events = baseline_events("test", b["threshold"])
    per_match = score(events)
    rows.append(describe(BASELINE, b["threshold"], per_match, b["mean_f1"]))
    f1[BASELINE] = per_match.set_index("game")["f1"]
    per_match.assign(model=BASELINE).to_csv(OUT / "per_match_baseline.csv", index=False)
    all_events += [{"model": BASELINE, "game": g, "half": h, "time": t} for g, e in events.items() for h in e for t in e[h]]
    print(f"  test F1 {rows[-1]['test_f1']:.4f}", flush=True)

    for name, folder, module, setup in MODELS:
        print(f"\n== {name}", flush=True)
        summary = json.loads((folder / "summary.json").read_text())
        assert summary["cut_off"] == "scores scaled per match (median-max)", name
        model = joblib.load(folder / "model.joblib")
        t = summary["threshold"]
        check_val(name, model_events(model, module.raw_score, setup, "val", t), folder / "val_per_match.csv")
        events = model_events(model, module.raw_score, setup, "test", t)
        per_match = score(events)
        rows.append(describe(name, t, per_match, summary["val_f1"]))
        f1[name] = per_match.set_index("game")["f1"]
        file = "per_match_" + ("yamnet_" if setup is pipeline.YAMNET_SETUP else "31_") + folder.name + ".csv"
        per_match.assign(model=name).to_csv(OUT / file, index=False)
        all_events += [{"model": name, "game": g, "half": h, "time": t} for g, e in events.items() for h in e for t in e[h]]
        print(f"  test F1 {rows[-1]['test_f1']:.4f}", flush=True)

    table = pd.DataFrame(rows)
    pairs = []
    for a, b_ in combinations(f1, 2):
        assert set(f1[a].index) == set(f1[b_].index) == set(test_games)
        difference = f1[b_] - f1[a].loc[f1[b_].index]
        low, high = common.threshold.bootstrap_range(difference)
        pairs.append({"compared": f"{b_} minus {a}", "f1_difference": difference.mean(), "low": low, "high": high,
                      "better": int((difference > 1e-9).sum()), "worse": int((difference < -1e-9).sum()),
                      "verdict": "clearly better" if low > 0 else "clearly worse" if high < 0 else "no clear difference"})
    pairs = pd.DataFrame(pairs)
    table.round(4).to_csv(OUT / "test_summary.csv", index=False)
    pairs.round(4).to_csv(OUT / "test_pairs.csv", index=False)
    pd.DataFrame(all_events).to_csv(OUT / "test_events.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n", table.round(4).to_string(index=False), "\n\n", pairs.round(4).to_string(index=False), sep="")
