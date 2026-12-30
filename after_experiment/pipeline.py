"""Shared training and validation pipeline for the 4 s / 2 s window models.

Steps: per-match z-scored features, window labels, GroupKFold(5) settings search on train (one-standard-error rule),
final fit on train, per-match median-max score scaling, events above a threshold, threshold chosen on val.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
import common

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from baseline import baseline
from utils import utils

SETUP = common.Setup("4 s window, 2 s hop, no smoothing", window_s=4.0, hop_s=2.0)
RESULTS_DIR = Path("after_experiment/results")
YAMNET_SETUP = common.Setup("YAMNet, 4 s window, 2 s hop, no smoothing", window_s=4.0, hop_s=2.0, features="yamnet")
YAMNET_RESULTS_DIR = RESULTS_DIR / "yamnet"
N_FOLDS = 5
THRESHOLDS = np.round(np.concatenate([np.arange(0.01, 1.0, 0.01), np.arange(0.991, 0.9995, 0.001)]), 3)


def label(settings):
    """Formats settings as "C=1, gamma=0.01"."""
    return ", ".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in settings.items())


def one_fit(fit, score, settings, fold, X, y, fit_rows, check_rows):
    """Fits on four folds and returns AP and AUC on the held-out fold."""
    start = time.time()
    model = fit(X[fit_rows], y[fit_rows], **settings)
    s = score(model, X[check_rows])
    return {"setting": label(settings), "fold": fold, "ap": average_precision_score(y[check_rows], s),
            "auc": roc_auc_score(y[check_rows], s), "seconds": round(time.time() - start, 1)}


def cross_validate(fit, score, grid, X, y, groups, folder, jobs):
    """Runs every setting on every fold, saving each fit so an interrupted run resumes."""
    file = folder / "cv_per_fold.csv"
    rows = pd.read_csv(file).to_dict("records") if file.exists() else []
    done = {(r["setting"], r["fold"]) for r in rows}
    folds = list(GroupKFold(n_splits=N_FOLDS).split(X, y, groups))
    todo = [(s, k) for s in grid for k in range(N_FOLDS) if (label(s), k) not in done]
    print(f"  {len(grid)} settings x {N_FOLDS} folds: {len(todo)} fits to do, {len(done)} already done", flush=True)
    fits = Parallel(n_jobs=jobs, return_as="generator_unordered")(
        delayed(one_fit)(fit, score, s, k, X, y, *folds[k]) for s, k in todo)
    for r in fits:
        rows.append(r)
        pd.DataFrame(rows).to_csv(file, index=False)
        print(f"    {r['setting']}  fold {r['fold']}: AP {r['ap']:.4f}  ({r['seconds']:.0f} s)", flush=True)
    return pd.DataFrame(rows)


def choose_settings(per_fold, grid):
    """Returns the simplest setting within one standard error of the best, and the summary table."""
    table = per_fold.pivot(index="setting", columns="fold", values="ap").loc[[label(s) for s in grid]]
    best = table.mean(axis=1).idxmax()
    difference = table.sub(table.loc[best], axis=1)
    summary = pd.DataFrame({"ap_mean": table.mean(axis=1), "diff_mean": difference.mean(axis=1),
                            "diff_se": difference.std(axis=1) / np.sqrt(N_FOLDS)})
    summary["not_worse"] = summary["diff_mean"] + summary["diff_se"] >= 0
    chosen = summary.index[summary["not_worse"]][0]
    summary["best"], summary["chosen"] = summary.index == best, summary.index == chosen
    return next(s for s in grid if label(s) == chosen), summary.reset_index()


SCALING = "median-max"


def scale_match(raw, how=None):
    """Scales both halves of a match to 0-1: median-max (median to 0, clipped) or min-max."""
    how = how or SCALING
    both = np.concatenate(list(raw.values()))
    low, high = (np.median(both) if how == "median-max" else both.min()), both.max()
    assert how in ("median-max", "min-max") and high > low
    return {h: np.clip((r - low) / (high - low), 0, 1) for h, r in raw.items()}


def val_curves(model, score, raw_score=None, setup=SETUP):
    """Returns one row per val window with its score, scaled per match when raw_score is given."""
    parts = []
    for game in utils.games_in("val"):
        x = common.match_features(setup, game)
        scores = {h: (raw_score or score)(model, x[h]) for h in utils.HALVES}
        if raw_score:
            scores = scale_match(scores)
        for half, s in scores.items():
            assert np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1
            parts.append(pd.DataFrame({"game": game, "half": half,
                                       "time": common.window_times(len(s), setup), "score": s}))
    return pd.concat(parts, ignore_index=True)


def sweep_thresholds(curves):
    """Scores every threshold on every match; returns per-match scores and events per (game, threshold)."""
    rows, events = [], {}
    for game, g in curves.groupby("game", sort=False):
        goals = utils.load_goals(game)
        halves = {h: g[g["half"] == h] for h in utils.HALVES}
        halves = {h: (d["time"].to_numpy(), d["score"].to_numpy()) for h, d in halves.items()}
        for t in THRESHOLDS:
            found = {h: common.detect(times, s, t) for h, (times, s) in halves.items()}
            rows.append({"game": game, "threshold": t, **utils.score_match(goals, found)})
            events[game, t] = found
    return pd.DataFrame(rows), events


def run(name, grid, fit, score, jobs=1, note="", final_fit=None, results_dir=RESULTS_DIR, raw_score=None, setup=SETUP):
    """Chooses settings by cross-validation, trains the final model, then evaluates it on val."""
    folder = results_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    start = time.time()
    X, y, groups = common.split_table(setup, "train")
    print(f"\n== {name}: {len(X):,} train windows x {X.shape[1]} numbers, {int(y.sum()):,} goal windows", flush=True)

    per_fold = cross_validate(fit, score, grid, X, y, groups, folder, jobs)
    settings, summary = choose_settings(per_fold, grid)
    summary.to_csv(folder / "cv_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"  chosen: {label(settings)}", flush=True)

    fit_start = time.time()
    model = (final_fit or fit)(X, y, **settings)
    fit_seconds = time.time() - fit_start
    joblib.dump(model, folder / "model.joblib", compress=3)
    cv_ap = round(float(summary.loc[summary["chosen"], "ap_mean"].iloc[0]), 4)
    return evaluate(folder, name, model, settings, cv_ap, score, raw_score, setup, note,
                    {"final_fit_seconds": round(fit_seconds, 1), "minutes_this_run": round((time.time() - start) / 60, 1)})


def evaluate(folder, name, model, settings, cv_ap, score, raw_score=None, setup=SETUP, note="", extra=None):
    """Scores val, chooses the threshold and saves the summary and per-match files."""
    folder.mkdir(parents=True, exist_ok=True)
    curves = val_curves(model, score, raw_score, setup)
    per_match, events = sweep_thresholds(curves)
    by_threshold = baseline.summarise(per_match)
    t, best = baseline.choose_threshold(by_threshold)
    chosen = per_match[per_match["threshold"] == t]
    low, high = common.threshold.bootstrap_range(chosen["f1"])
    tp, fp, fn = (int(chosen[k].sum()) for k in ["tp", "fp", "fn"])
    result = {
        "model": name, "settings": settings, "note": note,
        "cut_off": f"scores scaled per match ({SCALING})" if raw_score else "fixed",
        "cv_ap": cv_ap,
        "threshold": t, "threshold_at_edge": bool(t in (THRESHOLDS[0], THRESHOLDS[-1])),
        "val_matches": int(chosen["game"].nunique()),
        "val_f1": round(float(best["f1"]), 4), "val_f1_range": [round(float(low), 4), round(float(high), 4)],
        "val_precision": round(float(best["precision"]), 4), "val_recall": round(float(best["recall"]), 4),
        "pooled_f1": round(2 * tp / (2 * tp + fp + fn), 4),
        "events_per_match": round(float(best["events"]), 2), "goals_found": tp, "goals_missed": fn, "false_alarms": fp,
        "matches_without_event": int(((chosen["tp"] + chosen["fp"]) == 0).sum()),
        **(extra or {}),
    }
    by_threshold.to_csv(folder / "val_by_threshold.csv", index=False)
    chosen.to_csv(folder / "val_per_match.csv", index=False)
    pd.DataFrame([{"game": g, "half": h, "time": time_s} for g in utils.games_in("val") for h in utils.HALVES
                  for time_s in events[g, t][h]]).to_csv(folder / "val_events.csv", index=False)
    (folder / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if result["threshold_at_edge"]:
        print("  WARNING: the threshold is at the edge of the range")
    return result
