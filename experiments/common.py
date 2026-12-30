"""Shared code for the window experiments (Q3 overlap, Q6 window length, Q7 context) and the later models."""
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("DATASET", "all")          # set before utils is imported

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "handcrafted_features"))
sys.path.insert(0, str(Path.cwd() / "handcrafted_features" / "models" / "logistic_regression"))
from utils import utils
from baseline import baseline
import features
import windows
import extract
import labels
import model_1
import sweep
import threshold

RESULTS_DIR = Path("experiment_results") if utils.DATASET == "all" else Path("experiment_results") / utils.DATASET
FEATURES_DIR = Path("data/features_experiments")
SPLITS = ["train", "val"]
SMOOTH_SIDE_S = 1.0                                 # seconds smoothed on each side
THRESHOLDS = np.round(np.concatenate([baseline.THRESHOLDS, np.arange(0.991, 1.0, 0.001)]), 3)
N_FEATURES = len(windows.WINDOW_FEATURE_NAMES)


@dataclass(frozen=True)
class Setup:
    name: str
    window_s: float = 1.0
    hop_s: float = 0.5
    context: tuple = field(default=())    # ("stack", s), ("blocks", s), ("sides", s) or ()
    smooth_side_s: float = SMOOTH_SIDE_S
    features: str = "handcrafted"         # "handcrafted" or "yamnet"

    def window_samples(self):
        return int(round(self.window_s * utils.SAMPLE_RATE))

    def hop_samples(self):
        return int(round(self.hop_s * utils.SAMPLE_RATE))


REFERENCE = Setup("1 s window, 0.5 s hop (current)")


def n_windows(n_samples, setup):
    """Returns how many whole windows fit into n_samples."""
    return 1 + (n_samples - setup.window_samples()) // setup.hop_samples()


def window_times(n, setup):
    """Returns the centre time (s) of each of n windows."""
    return np.arange(n) * setup.hop_s + setup.window_s / 2


def frames_per_window(window_s):
    """Returns how many 25 ms / 10 ms-hop frames fit in one window."""
    return 1 + (int(round(window_s * utils.SAMPLE_RATE)) - features.FRAME) // features.FRAME_HOP


def to_windows(frames, setup, n):
    """Turns frame features (29, frames) into window features (n, 31)."""
    per_window = frames_per_window(setup.window_s)
    per_hop = setup.hop_samples() // features.FRAME_HOP
    rows = np.empty((n, N_FEATURES), dtype="float32")
    for i in range(n):
        w = frames[:, i * per_hop:i * per_hop + per_window]
        rms = w[windows.RMS_ROW]
        rows[i, :26] = w[0:26].mean(axis=1)                          # 13 MFCC means + 13 delta means
        rows[i, 26:29] = rms.mean(), rms.max(), rms.std()             # RMS mean, max, std
        rows[i, 29] = w[windows.CENTROID_ROW].mean()
        rows[i, 30] = w[windows.ZCR_ROW].mean()
    return rows


def feature_path(setup, game, half):
    """Returns the cached feature file of one half for a setup."""
    return FEATURES_DIR / f"w{setup.window_s}_h{setup.hop_s}" / game / f"{half}.npy"


EMBEDDINGS_DIR = Path("data/embeddings")
YAMNET_HOP_S = 0.48
YAMNET_CENTRE_S = 0.4875                              # centre of patch k: 0.48 k + 0.4875 s


def yamnet_windows(setup, game, half):
    """Returns the mean YAMNet embedding of the patches centred in each window, cached on disk."""
    file = FEATURES_DIR / f"yamnet_w{setup.window_s}_h{setup.hop_s}" / game / f"{half}.npy"
    if file.exists():
        return np.load(file)
    patches = np.load(EMBEDDINGS_DIR / "yamnet" / game / f"{half}.npy")
    n = n_windows(sf.info(str(utils.audio_path(game, half))).frames, setup)
    centres = np.arange(len(patches)) * YAMNET_HOP_S + YAMNET_CENTRE_S
    starts = np.arange(n) * setup.hop_s
    first = np.searchsorted(centres, starts)
    end = np.searchsorted(centres, starts + setup.window_s)
    assert (end - first >= int(setup.window_s / YAMNET_HOP_S)).all() and end[-1] <= len(patches), (game, half)
    running = np.vstack([np.zeros((1, patches.shape[1])), np.cumsum(patches, axis=0, dtype="float64")])
    rows = ((running[end] - running[first]) / (end - first)[:, None]).astype("float32")
    file.parent.mkdir(parents=True, exist_ok=True)
    np.save(file, rows)
    return rows


def load_raw(setup, game, half):
    """Returns the unscaled window features of one half for a setup."""
    if setup.features == "yamnet":
        return yamnet_windows(setup, game, half)
    if (setup.window_s, setup.hop_s) == (1.0, 0.5):
        return extract.load_features(game, half)
    if (setup.window_s, setup.hop_s) == (1.0, 1.0):
        return extract.load_features(game, half)[::2]
    if setup.window_s == 4.0 and setup.hop_s in (2.0, 4.0):
        return np.load(feature_path(Setup("", window_s=4.0), game, half))[::int(setup.hop_s / 0.5)]
    return np.load(feature_path(setup, game, half))


def z_score_match(raw, step=1):
    """Z-scores both halves with the match's mean and std (taken from every step-th window)."""
    both = np.concatenate([raw[h][::step] for h in utils.HALVES])
    mean, std = both.mean(axis=0), both.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    return {h: (raw[h] - mean) / std for h in utils.HALVES}


def shift(x, k):
    """Returns x shifted by k rows, repeating the edge rows."""
    index = np.clip(np.arange(len(x)) + k, 0, len(x) - 1)
    return x[index]


def add_context(x, setup):
    """Appends neighbouring windows to each window: ('stack', s) or ('blocks', s)."""
    if not setup.context:
        return x
    kind, side_s = setup.context
    per_second = int(round(1 / setup.hop_s))
    if kind == "stack":
        offsets = [k * per_second for k in range(-int(side_s), int(side_s) + 1)]
        return np.hstack([shift(x, k) for k in offsets])
    if kind == "blocks":
        n_side = int(round(side_s / setup.hop_s))
        before = np.mean([shift(x, -k) for k in range(1, n_side + 1)], axis=0)
        after = np.mean([shift(x, k) for k in range(1, n_side + 1)], axis=0)
        return np.hstack([before, x, after])
    raise ValueError(setup.context)


def match_features(setup, game):
    """Returns the scaled features (with context) of both halves of a match."""
    if setup.context and setup.context[0] == "sides":
        step, k = int(round(setup.hop_s / 0.5)), int(round(setup.context[1] / 0.5))
        fine = z_score_match({h: load_raw(Setup("", window_s=setup.window_s), game, h) for h in utils.HALVES}, step)
        return {h: np.hstack([shift(fine[h], -k), fine[h], shift(fine[h], k)])[::step].astype("float32")
                for h in utils.HALVES}
    raw = {h: load_raw(setup, game, h) for h in utils.HALVES}
    scaled = z_score_match(raw)
    return {h: add_context(scaled[h], setup).astype("float32") for h in utils.HALVES}


def label_windows(goal_times, times):
    """Labels windows by centre: 1 goal, 0 not a goal, -1 ignored (5-30 s after a goal)."""
    y = np.full(len(times), labels.NOT_GOAL, dtype=np.int8)
    for goal in goal_times:
        after = times - goal
        y[(after > utils.TOLERANCE_S) & (after <= labels.IGNORE_AFTER_S)] = labels.IGNORE
    for goal in goal_times:
        y[np.abs(times - goal) <= utils.TOLERANCE_S] = labels.GOAL
    return y


def split_table(setup, split):
    """Returns X, y, groups for all windows of a split, without ignored windows."""
    assert split in SPLITS, "never the test matches"
    X_parts, y_parts, group_parts = [], [], []
    for number, game in enumerate(utils.games_in(split)):
        goals = utils.load_goals(game)
        x = match_features(setup, game)
        for half in utils.HALVES:
            y = label_windows(goals[half], window_times(len(x[half]), setup))
            keep = y != labels.IGNORE
            X_parts.append(x[half][keep])
            y_parts.append(y[keep])
            group_parts.append(np.full(keep.sum(), number, dtype=np.int16))
    return np.concatenate(X_parts), np.concatenate(y_parts), np.concatenate(group_parts)


def smooth_size(setup):
    """Returns the number of windows to smooth over."""
    return 1 + 2 * int(setup.smooth_side_s / setup.hop_s + 1e-9)


def detect(times, curve, threshold_value):
    """Returns event times: first window of each stretch above the threshold, merged within 60 s."""
    above = curve > threshold_value
    if not above.any():
        return []
    starts = np.flatnonzero(above & ~np.concatenate([[False], above[:-1]]))
    ends = np.flatnonzero(above & ~np.concatenate([above[1:], [False]]))
    peaks = [curve[s:e + 1].max() for s, e in zip(starts, ends)]
    merged = []
    for t, peak in zip(times[starts], peaks):
        if merged and t - merged[-1][0] < baseline.MERGE_S:
            if peak > merged[-1][1]:
                merged[-1] = [t, peak]
        else:
            merged.append([t, peak])
    return [float(t) for t, peak in merged]


def c_sweep(setup, X, y, groups):
    """Cross-validates every C value with GroupKFold and returns AP per fold."""
    folds = list(GroupKFold(n_splits=sweep.N_FOLDS).split(X, y, groups))
    rows = []
    for c in sweep.C_VALUES:
        for fold, (fit_rows, check_rows) in enumerate(folds):
            model = model_1.fit(X[fit_rows], y[fit_rows], c)
            p = model_1.goal_probability(model, X[check_rows])
            rows.append({"C": c, "fold": fold, "ap": average_precision_score(y[check_rows], p),
                         "auc": roc_auc_score(y[check_rows], p),
                         "biggest_weight": float(np.abs(model.coef_).max())})
        print(f"    C={c:<7g} mean AP {np.mean([r['ap'] for r in rows[-sweep.N_FOLDS:]]):.4f}")
    return pd.DataFrame(rows)


def val_sweep(setup, model):
    """Scores every threshold on every val match."""
    rows = []
    for game in utils.games_in("val"):
        goals = utils.load_goals(game)
        x = match_features(setup, game)
        curve, times = {}, {}
        for half in utils.HALVES:
            p = model_1.goal_probability(model, x[half])
            curve[half] = uniform_filter1d(p, size=smooth_size(setup), mode="nearest")
            times[half] = window_times(len(p), setup)
        for t in THRESHOLDS:
            found = {h: detect(times[h], curve[h], t) for h in utils.HALVES}
            rows.append({"game": game, "threshold": t, **utils.score_match(goals, found)})
    return pd.DataFrame(rows)


def run_setup(setup, out_dir):
    """Runs the whole pipeline for one setup and saves the results (skips finished setups)."""
    folder = out_dir / setup.name.replace(" ", "_").replace("/", "-").replace("±", "pm")
    if (folder / "summary.json").exists():
        print(f"\n== {setup.name}: already done, loading {folder}")
        return json.loads((folder / "summary.json").read_text()), pd.read_csv(folder / "val_per_match.csv")

    print(f"\n== {setup.name}")
    start = time.time()
    X, y, groups = split_table(setup, "train")
    print(f"  train table: {X.shape[0]:,} windows x {X.shape[1]} numbers, {int(y.sum()):,} goal windows")

    per_fold = c_sweep(setup, X, y, groups)
    summary, best_c = sweep.summarise(per_fold)
    c = sweep.choose_c(summary)
    cv_ap = float(summary.loc[summary["C"] == c, "ap_mean"].iloc[0])
    print(f"  chosen C = {c:g} (cross-validated AP {cv_ap:.4f})")

    model = model_1.fit(X, y, c)
    del X, y, groups
    per_match = val_sweep(setup, model)
    by_threshold = baseline.summarise(per_match)
    t, best = baseline.choose_threshold(by_threshold)
    at_edge = t in (THRESHOLDS[0], THRESHOLDS[-1])
    chosen = per_match[per_match["threshold"] == t]
    low, high = threshold.bootstrap_range(chosen["f1"])

    result = {
        "setup": setup.name, "window_s": setup.window_s, "hop_s": setup.hop_s, "context": list(setup.context),
        "n_features": int(model.coef_.shape[1]), "C": c, "cv_ap": round(cv_ap, 4),
        "threshold": t, "threshold_at_edge": bool(at_edge),
        "val_matches": int(chosen["game"].nunique()),
        "val_f1": round(float(best["f1"]), 4), "val_f1_range": [round(low, 4), round(high, 4)],
        "val_precision": round(float(best["precision"]), 4), "val_recall": round(float(best["recall"]), 4),
        "events_per_match": round(float(best["events"]), 2),
        "goals_found": int(chosen["tp"].sum()), "false_alarms": int(chosen["fp"].sum()),
        "matches_without_event": int(((chosen["tp"] + chosen["fp"]) == 0).sum()),
        "minutes": round((time.time() - start) / 60, 1),
    }
    print(f"  threshold {t} -> val F1 {result['val_f1']:.4f} (precision {result['val_precision']:.3f}, "
          f"recall {result['val_recall']:.3f}, {result['events_per_match']} events per match)"
          + ("   WARNING: the threshold is at the edge of the range" if at_edge else ""))

    folder.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(folder / "c_sweep.csv", index=False)
    by_threshold.to_csv(folder / "val_by_threshold.csv", index=False)
    chosen.to_csv(folder / "val_per_match.csv", index=False)
    (folder / "summary.json").write_text(json.dumps(result, indent=2))
    print(f"  done in {result['minutes']} min, saved {folder}")
    return result, chosen


def compare(results, out_dir, title, file_name="comparison.csv"):
    """Compares every setup with the first one, match by match, and saves the table."""
    reference_name = results[0][0]["setup"]
    reference = results[0][1].set_index("game")["f1"]
    rows = []
    for summary, per_match in results:
        f1 = per_match.set_index("game")["f1"].loc[reference.index]
        difference = f1 - reference
        low, high = threshold.bootstrap_range(difference)
        rows.append({
            "setup": summary["setup"], "numbers_per_window": summary["n_features"],
            "C": summary["C"], "cv_ap": summary["cv_ap"], "threshold": summary["threshold"],
            "val_f1": summary["val_f1"], "precision": summary["val_precision"], "recall": summary["val_recall"],
            "events_per_match": summary["events_per_match"], "goals_found": summary["goals_found"],
            "false_alarms": summary["false_alarms"], "no_event_matches": summary["matches_without_event"],
            "f1_difference": round(float(difference.mean()), 4),
            "difference_low": round(float(low), 4), "difference_high": round(float(high), 4),
            "better": int((difference > 1e-9).sum()), "worse": int((difference < -1e-9).sum()),
        })
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / file_name, index=False)

    print(f"\n{title}  (79 val matches; difference = setup minus '{reference_name}', 95% bootstrap range)")
    print(table[["setup", "numbers_per_window", "C", "cv_ap", "threshold", "val_f1", "precision", "recall",
                 "events_per_match", "goals_found", "false_alarms", "no_event_matches"]].to_string(index=False))
    print()
    for _, r in table.iloc[1:].iterrows():
        clear = "clearly better" if r["difference_low"] > 0 else "clearly worse" if r["difference_high"] < 0 else "no clear difference"
        print(f"  {r['setup']:38s} F1 {r['f1_difference']:+.4f}  ({r['difference_low']:+.4f} to {r['difference_high']:+.4f})"
              f"  better in {r['better']}, worse in {r['worse']}  -> {clear}")
    print(f"\nsaved {out_dir / file_name}")
    return table


def check_reference():
    """Checks the experiment code matches O3/O4 for the reference setup."""
    game = utils.games_in("train")[0]
    goals = utils.load_goals(game)
    x = extract.load_features(game, 1)
    times = window_times(len(x), REFERENCE)
    assert np.allclose(times, utils.window_times(len(x)))
    assert np.array_equal(label_windows(goals[1], times), labels.label_windows(goals[1], len(x)))
    assert smooth_size(REFERENCE) == baseline.SMOOTH_WINDOWS
    curve = uniform_filter1d(x[:, windows.WINDOW_FEATURE_NAMES.index("rms_db_mean")], size=5)
    curve = (curve - curve.min()) / (curve.max() - curve.min())
    for t in [0.5, 0.8, 0.9, 0.96]:
        assert detect(times, curve, t) == baseline.detect(curve, t), t
    print("OK  window times, labels, smoothing and detect() are the same as in O3/O4 for the reference setup")
