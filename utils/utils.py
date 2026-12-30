"""Shared paths, goal loading, window timing and match scoring."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

# dataset: "100" (first 100 matches, results/) or "all" (all usable games, results/all/)
DATASET = os.environ.get("DATASET", "100")
MATCHES_CSV = Path(f"matches_{DATASET}.csv")
RESULTS_DIR = Path("results") if DATASET == "100" else Path("results") / DATASET
LABELS_DIR = Path("data/labels")
AUDIO_DIR = Path("data/audio")

SAMPLE_RATE = 16000

WINDOW_S = 1.0
HOP_S = 0.5

WINDOW = int(WINDOW_S * SAMPLE_RATE)
HOP = int(HOP_S * SAMPLE_RATE)

HALVES = [1, 2]
TOLERANCE_S = 5.0 # max distance (s) between a hit and a goal

def games_in(split):
    """Returns the games in one split."""
    matches = pd.read_csv(MATCHES_CSV)
    return matches[matches["split"] == split]["game"].tolist()

def audio_path(game, half):
    return AUDIO_DIR / game / f"{half}.flac"

def load_goals(game):
    """Returns goal times per half: {1: [seconds], 2: [seconds]}."""
    labels = json.loads((LABELS_DIR / game / "Labels-v2.json").read_text())
    goals = {1: [], 2: []}
    for a in labels["annotations"]:
        if a["label"] == "Goal":
            half = int(a["gameTime"].split(" - ")[0])
            goals[half].append(int(a["position"]) / 1000)
    return {half: sorted(times) for half, times in goals.items()}

def n_windows(n_samples):
    """Returns how many whole windows fit into n_samples."""
    return 1 + (n_samples - WINDOW) // HOP

def window_times(n):
    """Returns the centre time (s) of each of n windows."""
    return np.arange(n) * HOP_S + WINDOW_S / 2

def mmss(seconds):
    """Formats seconds as mm:ss."""
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"

def count_hits(goal_times, detection_times, tolerance=TOLERANCE_S):
    """Counts goals of one half matched by a detection within the tolerance (one detection per goal)."""
    unused = list(detection_times)
    hits = 0
    for goal in sorted(goal_times):
        close = [d for d in unused if abs(d - goal) <= tolerance]
        if close:
            nearest = min(close, key=lambda d: abs(d - goal))
            unused.remove(nearest)
            hits += 1
    return hits

def score_match(goals, detections, tolerance=TOLERANCE_S):
    """Returns tp, fp, fn, precision, recall and F1 for one match."""
    tp = sum(count_hits(goals.get(h, []), detections.get(h, []), tolerance) for h in HALVES)
    n_goals = sum(len(goals.get(h, [])) for h in HALVES)
    n_detections = sum(len(detections.get(h, [])) for h in HALVES)

    fp = n_detections - tp
    fn = n_goals - tp

    precision = tp / n_detections if n_detections > 0 else 0.0
    recall = tp / n_goals if n_goals > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}

def check_scoring():
    """Checks score_match on hand-made cases."""
    goals = {1: [100.0], 2: []}
    cases = [
        # (description, detections, expected tp, fp, fn)
        ("exact hit",                       {1: [100.0]},              1, 0, 0),
        ("hit exactly 5 s away",            {1: [105.0]},              1, 0, 0),
        ("5.5 s away = too far",            {1: [105.5]},              0, 1, 1),
        ("two detections for one goal",     {1: [99.0, 102.0]},        1, 1, 0),
        ("right time, wrong half",          {2: [100.0]},              0, 1, 1),
        ("no detections at all",            {},                        0, 0, 1),
    ]
    for name, detections, tp, fp, fn in cases:
        s = score_match(goals, detections)
        assert (s["tp"], s["fp"], s["fn"]) == (tp, fp, fn), name
        print(f"OK  {name:32s} tp={s['tp']} fp={s['fp']} fn={s['fn']}  "
              f"P={s['precision']:.2f} R={s['recall']:.2f} F1={s['f1']:.2f}")

    # one detection between two goals 8 s apart counts once
    s = score_match({1: [100.0, 108.0]}, {1: [104.0]})
    assert (s["tp"], s["fp"], s["fn"]) == (1, 0, 1)
    print(f"OK  {'one detection, two close goals':32s} tp={s['tp']} fp={s['fp']} fn={s['fn']}  "
          f"P={s['precision']:.2f} R={s['recall']:.2f} F1={s['f1']:.2f}")


if __name__ == "__main__":
    # goal times and window counts for one training match
    game = next(g for g in games_in("train") if audio_path(g, 1).exists() and audio_path(g, 2).exists())
    goals = load_goals(game)
    print(game)
    print("---> Goals",goals)
    for half in [1, 2]:
        n_samples = sf.info(str(audio_path(game, half))).frames
        n = n_windows(n_samples)
        times = window_times(n)
        print(f"\nhalf {half}: {n_samples / SAMPLE_RATE:.1f} s of audio -> {n} windows")
        print(f"  first window centres: {times[:3]} ... last: {times[-1]:.1f} s")
        print(f"  goals: {[mmss(t) for t in goals[half]]}  ({goals[half]} s)")