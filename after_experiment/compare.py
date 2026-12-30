"""Compares the baseline and the three models on the val matches, with paired bootstrap ranges.

Usage: venv/bin/python after_experiment/compare.py
"""
import json
from itertools import combinations

import pipeline
import pandas as pd

MODELS = ["logistic_regression", "random_forest", "svm"]


def load_baseline():
    """Loads the baseline per-match val scores at its chosen threshold."""
    folder = pipeline.utils.RESULTS_DIR
    t = json.loads((folder / "baseline_threshold.json").read_text())["threshold"]
    per_match = pd.read_csv(folder / "threshold_sweep_val_per_match.csv")
    return t, per_match[per_match["threshold"] == t]


def describe(name, threshold, per_match, cv_ap=None):
    tp, fp, fn = (int(per_match[k].sum()) for k in ["tp", "fp", "fn"])
    return {"model": name, "cv_ap": cv_ap, "threshold": threshold, "f1": per_match["f1"].mean(),
            "precision": per_match["precision"].mean(), "recall": per_match["recall"].mean(),
            "pooled_f1": 2 * tp / (2 * tp + fp + fn), "goals_found": tp, "goals_missed": fn, "false_alarms": fp,
            "events_per_match": (tp + fp) / len(per_match),
            "no_event_matches": int(((per_match["tp"] + per_match["fp"]) == 0).sum())}


if __name__ == "__main__":
    t, per_match = load_baseline()
    rows, f1 = [describe("baseline", t, per_match)], {"baseline": per_match.set_index("game")["f1"]}
    for name in MODELS:
        folder = pipeline.RESULTS_DIR / name
        summary = json.loads((folder / "summary.json").read_text())
        per_match = pd.read_csv(folder / "val_per_match.csv")
        rows.append(describe(name, summary["threshold"], per_match, summary["cv_ap"]))
        f1[name] = per_match.set_index("game")["f1"]
    table = pd.DataFrame(rows).round(4)

    pairs = []
    for a, b in combinations(f1, 2):
        assert set(f1[a].index) == set(f1[b].index) and len(f1[a]) == 79
        difference = f1[b] - f1[a].loc[f1[b].index]
        low, high = pipeline.common.threshold.bootstrap_range(difference)
        pairs.append({"compared": f"{b} minus {a}", "f1_difference": difference.mean(), "low": low, "high": high,
                      "better": int((difference > 1e-9).sum()), "worse": int((difference < -1e-9).sum()),
                      "verdict": "clearly better" if low > 0 else "clearly worse" if high < 0 else "no clear difference"})
    pairs = pd.DataFrame(pairs).round(4)
    table.to_csv(pipeline.RESULTS_DIR / "comparison.csv", index=False)
    pairs.to_csv(pipeline.RESULTS_DIR / "comparison_pairs.csv", index=False)
    print(table.to_string(index=False), "\n\n", pairs.to_string(index=False), sep="")
