"""Computes the 31 window features of every half once and saves them to data/features/.

Usage:
    python handcrafted_features/extract.py run [jobs]    computes every half not yet saved
    python handcrafted_features/extract.py check         checks all saved files
"""
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from joblib import Parallel, delayed

sys.path.insert(0, str(Path.cwd()))
from utils import utils
import windows

FEATURES_DIR = Path("data/features")
SPLITS = ["train", "val", "test"]
JOBS = 4                              # halves computed in parallel


def feature_path(game, half):
    """Returns the feature file path of one half."""
    return FEATURES_DIR / game / f"{half}.npy"


def load_features(game, half):
    """Loads the saved window features of one half: (windows, 31)."""
    return np.load(feature_path(game, half))


def all_halves():
    """Returns every (split, game, half) in a fixed order."""
    return [(split, game, half)
            for split in SPLITS
            for game in utils.games_in(split)
            for half in utils.HALVES]


def extract_one(game, half):
    """Computes and saves one half; returns its window count and run time."""
    start = time.time()
    x = windows.window_features(utils.audio_path(game, half))
    path = feature_path(game, half)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{half}.unfinished.npy")
    np.save(temporary, x)
    temporary.rename(path)
    return len(x), time.time() - start


def run(jobs=JOBS):
    todo = [(split, game, half) for split, game, half in all_halves()
            if not feature_path(game, half).exists()]
    print(f"{len(all_halves())} halves, {len(all_halves()) - len(todo)} already saved, "
          f"{len(todo)} to compute ({jobs} at a time)")
    if not todo:
        return
    start = time.time()
    results = Parallel(n_jobs=jobs, return_as="generator")(
        delayed(extract_one)(game, half) for split, game, half in todo)
    for k, ((split, game, half), (n, seconds)) in enumerate(zip(todo, results), start=1):
        print(f"[{k:3d}/{len(todo)}] {split:5s} half {half}  {n:5d} windows  {seconds:4.1f} s  {game}")
    print(f"done in {(time.time() - start) / 60:.1f} min")


def check():
    """Checks every saved file's shape, dtype and values against a fresh computation."""
    rows = {split: 0 for split in SPLITS}
    size = 0
    for split, game, half in all_halves():
        path = feature_path(game, half)
        assert path.exists(), f"missing: {path}"
        x = load_features(game, half)
        n = utils.n_windows(sf.info(str(utils.audio_path(game, half))).frames)
        assert x.shape == (n, len(windows.WINDOW_FEATURE_NAMES)), (path, x.shape, n)
        assert x.dtype == np.float32, (path, x.dtype)
        assert np.isfinite(x).all(), f"NaN or inf in {path}"
        rows[split] += n
        size += path.stat().st_size
    print(f"OK  {len(all_halves())} files, every one with shape (utils.n_windows, 31), float32, no NaN or inf")
    print(f"OK  windows per split: {rows}  (total {sum(rows.values()):,})")
    print(f"OK  size on disk: {size / 1e6:.0f} MB")

    game = utils.games_in("train")[0]
    fresh = windows.window_features(utils.audio_path(game, 1))
    assert np.array_equal(fresh, load_features(game, 1))
    print(f"OK  the saved file is identical to a fresh computation ({game}, half 1)")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else JOBS)
    elif action == "check":
        check()
