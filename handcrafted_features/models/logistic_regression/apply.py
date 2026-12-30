"""Freezes the O4 logistic regression and applies it to all matches (scores train and val only).

Usage:
    python handcrafted_features/models/logistic_regression/apply.py freeze
    python handcrafted_features/models/logistic_regression/apply.py apply
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path.cwd()))                            
sys.path.insert(0, str(Path.cwd() / "handcrafted_features"))    
from utils import utils
from baseline import baseline         
import windows                        
import sweep                          
import events                         
import threshold                      

USED_SPLITS = ["train", "val", "test"]
MODEL_FILE = "logreg_model.joblib"
EVENTS_CSV = "logreg_events.csv"
SCORES_CSV = "logreg_scores_train_val.csv"


def freeze():
    """Trains the final model and saves it with its C, threshold and settings."""
    out = sweep.RESULTS_DIR
    chosen = json.loads((out / threshold.THRESHOLD_JSON).read_text())
    assert chosen["C"] == events.load_c(), "the threshold was chosen for a different C"

    model = threshold.final_model()
    bundle = {
        "model": model,
        "C": chosen["C"],
        "threshold": chosen["threshold"],
        "feature_names": windows.WINDOW_FEATURE_NAMES,
        "scaling": "z-score per match (mean and std of all windows of the match, both halves)",
        "smoothing_windows": baseline.SMOOTH_WINDOWS,
        "merge_s": baseline.MERGE_S,
        "trained_on": f"train ({len(utils.games_in('train'))} matches), ignored windows left out",
        "threshold_tuned_on": f"{chosen['tuned_on']} ({chosen['n_matches']} matches), mean F1 {chosen['mean_f1']}",
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, out / MODEL_FILE)

    loaded = joblib.load(out / MODEL_FILE)
    assert np.array_equal(loaded["model"].coef_, model.coef_)
    assert np.array_equal(loaded["model"].intercept_, model.intercept_)
    size_kb = (out / MODEL_FILE).stat().st_size / 1000
    print(f"saved {out / MODEL_FILE} ({size_kb:.1f} kB): C = {bundle['C']}, threshold = {bundle['threshold']}")
    print("OK  read back: the same 31 weights and starting number")


def load_bundle():
    """Loads the frozen model and its settings."""
    return joblib.load(sweep.RESULTS_DIR / MODEL_FILE)


def apply_all():
    """Detects events in all matches with the frozen model; scores train and val only."""
    out = sweep.RESULTS_DIR
    bundle = load_bundle()
    model, chosen = bundle["model"], bundle["threshold"]
    rows, scores = [], []
    for split in USED_SPLITS:
        for game in utils.games_in(split):
            detected = events.detect_match(events.probability_curve(model, game), chosen)
            for half in utils.HALVES:
                for t in detected[half]:
                    rows.append({"game": game, "split": split, "half": half, "time_s": t, "threshold": chosen})
            if split != "test":
                scores.append({"game": game, "split": split, **utils.score_match(utils.load_goals(game), detected)})
        print(f"{split:5s} done ({len(utils.games_in(split))} matches)")

    table = pd.DataFrame(rows)
    scores = pd.DataFrame(scores)
    table.to_csv(out / EVENTS_CSV, index=False)
    scores.to_csv(out / SCORES_CSV, index=False)

    print(f"\nC = {bundle['C']}, threshold = {chosen}  (from {MODEL_FILE})")
    print("\nevents per split:")
    print(table.groupby("split").agg(matches=("game", "nunique"), events=("time_s", "size"))
          .reindex(USED_SPLITS).to_string())
    all_games = [g for split in USED_SPLITS for g in utils.games_in(split)]
    silent = [g for g in all_games if g not in set(table["game"])]
    print(f"\nmatches with no event at all: {len(silent)}")
    for game in silent:
        print("  ", game)

    val_f1 = scores[scores["split"] == "val"]["f1"].mean()
    tuned_f1 = json.loads((out / threshold.THRESHOLD_JSON).read_text())["mean_f1"]
    assert abs(val_f1 - tuned_f1) < 0.001, "val F1 differs: something changed"
    print(f"\nOK  val F1 {val_f1:.3f} is the same as in previous")
    assert "test" not in set(scores["split"]), "test matches must not be scored yet"
    print("OK  no test match was scored")

    # compare with the baseline (train and val)
    base = pd.read_csv(baseline.RESULTS_DIR / "baseline_scores_train_val.csv")
    print("\nmean per match (train: LR learned from these matches; val: both thresholds were chosen on these matches)")
    print(f"  {'split':5s} {'model':20s} {'precision':>9s} {'recall':>7s} {'F1':>6s} {'events/match':>13s}")
    for split in ["train", "val"]:
        for name, s in [("logistic regression", scores), ("baseline", base)]:
            s = s[s["split"] == split]
            print(f"  {split:5s} {name:20s} {s['precision'].mean():9.3f} {s['recall'].mean():7.3f} "
                  f"{s['f1'].mean():6.3f} {(s['tp'] + s['fp']).mean():13.1f}")
    print(f"\nsaved {EVENTS_CSV} and {SCORES_CSV} in {out}/")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "freeze":
        freeze()
    elif action == "apply":
        apply_all()
