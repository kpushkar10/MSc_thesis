"""Chooses the O4 logistic regression threshold on val and compares it with the baseline.

Usage: python handcrafted_features/models/logistic_regression/threshold.py tune
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))  
sys.path.insert(0, str(Path.cwd() / "handcrafted_features"))    
from utils import utils
from baseline import baseline 
import model_1
import sweep
import events

TUNE_SPLIT = "val"
THRESHOLDS = baseline.THRESHOLDS    
N_BOOTSTRAP = 10_000
PER_MATCH_CSV = "logreg_threshold_sweep_val_per_match.csv"
SUMMARY_CSV = "logreg_threshold_sweep_val.csv"
PLOT_PNG = "logreg_threshold_sweep_val.png"
THRESHOLD_JSON = "logreg_threshold.json"
BASELINE_SCORES = baseline.RESULTS_DIR / "baseline_scores_train_val.csv"


def final_model():
    """Trains the model on all train matches."""
    X, y, groups = model_1.scaled_train_table()
    return model_1.fit(X, y, events.load_c())


def threshold_sweep(model, split):
    """Scores every threshold on every match of a split."""
    assert split != "test", "never tune on the test matches"
    rows = []
    for game in utils.games_in(split):
        curve = events.probability_curve(model, game)
        goals = utils.load_goals(game)
        for threshold in THRESHOLDS:
            score = utils.score_match(goals, events.detect_match(curve, threshold))
            rows.append({"game": game, "threshold": threshold, **score})
    return pd.DataFrame(rows)


def bootstrap_range(values, seed=0):
    """Returns the 95 % bootstrap range of the mean over matches."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    means = values[picks].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def short_name(game):
    """Returns the match name without league and date."""
    return game.split("/")[-1].split(" - ", 1)[1][6:]


def compare_with_baseline(per_match, threshold):
    """Compares LR and the baseline on the same val matches, match by match."""
    lr = per_match[per_match["threshold"] == threshold].set_index("game")
    base = pd.read_csv(BASELINE_SCORES)
    base = base[base["split"] == TUNE_SPLIT].set_index("game")
    both = lr[["tp", "fp", "fn", "f1"]].join(base[["tp", "fp", "fn", "f1"]], lsuffix="_lr", rsuffix="_base")
    assert len(both) == len(lr) == len(base), "the two models were not scored on the same matches"
    difference = both["f1_lr"] - both["f1_base"]

    print(f"\nmatch by match (val, F1): logistic regression at {threshold:.2f} vs baseline at {baseline.load_threshold():.2f}")
    print(f"  {'match':34s} {'goals':>5s} {'LR tp/fp':>9s} {'F1':>5s}   {'base tp/fp':>10s} {'F1':>5s}   difference")
    for game, row in both.sort_values("f1_lr", ascending=False).iterrows():
        goals = int(row["tp_lr"] + row["fn_lr"])
        print(f"  {short_name(game)[:34]:34s} {goals:5d} {int(row['tp_lr']):5d}/{int(row['fp_lr']):<3d} {row['f1_lr']:5.2f}"
              f"   {int(row['tp_base']):6d}/{int(row['fp_base']):<3d} {row['f1_base']:5.2f}   {difference[game]:+.2f}")

    wins, losses = int((difference > 0).sum()), int((difference < 0).sum())
    print(f"\n  LR better in {wins} matches, worse in {losses}, the same in {len(difference) - wins - losses}")
    for name, values in [("logistic regression", both["f1_lr"]), ("baseline", both["f1_base"]), ("difference (LR - baseline)", difference)]:
        low, high = bootstrap_range(values)
        print(f"  mean F1 {name:27s} {values.mean():+.3f}   95% bootstrap range {low:+.3f} to {high:+.3f}")
    return both


def tune():
    model = final_model()
    print(f"trained on all {len(utils.games_in('train'))} train matches with C = {events.load_c()}")
    per_match = threshold_sweep(model, TUNE_SPLIT)
    summary = baseline.summarise(per_match)
    threshold, best = baseline.choose_threshold(summary)

    out = sweep.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    per_match.to_csv(out / PER_MATCH_CSV, index=False)
    summary.to_csv(out / SUMMARY_CSV, index=False)
    baseline.plot_sweep(summary, threshold, out / PLOT_PNG)
    (out / THRESHOLD_JSON).write_text(json.dumps({
        "threshold": threshold,
        "C": events.load_c(),
        "tuned_on": TUNE_SPLIT,
        "n_matches": int(per_match["game"].nunique()),
        "mean_f1": round(float(best["f1"]), 4),
        "mean_precision": round(float(best["precision"]), 4),
        "mean_recall": round(float(best["recall"]), 4),
        "mean_events_per_match": round(float(best["events"]), 2),
    }, indent=2))

    print("\nevery 5th threshold (mean over the val matches):")
    print(summary.iloc[::5].round(3).to_string(index=False))
    print(f"\nchosen threshold: {threshold:.2f}  (mean F1 {best['f1']:.3f}, precision {best['precision']:.3f}, "
          f"recall {best['recall']:.3f}, {best['events']:.1f} events per match)")
    if threshold in (THRESHOLDS[0], THRESHOLDS[-1]):
        print("WARNING: the best threshold is at the edge of the range; try a wider range")
    else:
        print("OK  the best threshold is inside the range, not at an edge")

    compare_with_baseline(per_match, threshold)
    print(f"\nsaved {PER_MATCH_CSV}, {SUMMARY_CSV}, {PLOT_PNG}, {THRESHOLD_JSON} in {out}/")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "tune":
        tune()
