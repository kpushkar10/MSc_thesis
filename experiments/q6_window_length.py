"""Q6: compares window lengths of 0.5, 1, 2 and 4 s, all with a 0.5 s hop.

Usage: venv/bin/python experiments/q6_window_length.py extract|check|run
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common

import numpy as np
import soundfile as sf
from joblib import Parallel, delayed

from utils import utils
import extract
import mfcc

OUT_DIR = common.RESULTS_DIR / "q6_window_length"
SETUPS = [
    common.REFERENCE,
    common.Setup("0.5 s window", window_s=0.5),
    common.Setup("2 s window", window_s=2.0),
    common.Setup("4 s window", window_s=4.0),
]
NEW_SETUPS = [s for s in SETUPS if s.window_s != 1.0]
EXTRACT_SPLITS = ["train", "val", "test"]


def extract_one(game, half):
    """Computes the frames of one half once and saves the windows of every new length."""
    start = time.time()
    samples, sr = sf.read(str(utils.audio_path(game, half)), dtype="float32")
    frames = mfcc.frame_features(samples)
    for setup in NEW_SETUPS:
        x = common.to_windows(frames, setup, common.n_windows(len(samples), setup))
        path = common.feature_path(setup, game, half)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{half}.unfinished.npy")
        np.save(temporary, x)
        temporary.rename(path)
    return time.time() - start


def run_extract(jobs=extract.JOBS):
    halves = [(game, half) for split in EXTRACT_SPLITS for game in utils.games_in(split) for half in utils.HALVES]
    todo = [(g, h) for g, h in halves if not all(common.feature_path(s, g, h).exists() for s in NEW_SETUPS)]
    print(f"{len(halves)} halves, {len(todo)} to compute ({jobs} at a time)")
    start = time.time()
    results = Parallel(n_jobs=jobs, return_as="generator")(delayed(extract_one)(g, h) for g, h in todo)
    for k, ((game, half), seconds) in enumerate(zip(todo, results), start=1):
        print(f"[{k:3d}/{len(todo)}] half {half} {seconds:4.1f} s  {game}")
    print(f"done in {(time.time() - start) / 60:.1f} min")


def check():
    """Checks the general to_windows() reproduces the saved 1 s features and the saved file shapes."""
    common.check_reference()
    game = utils.games_in("train")[0]
    samples, sr = sf.read(str(utils.audio_path(game, 1)), dtype="float32")
    frames = mfcc.frame_features(samples)
    x = common.to_windows(frames, common.REFERENCE, common.n_windows(len(samples), common.REFERENCE))
    assert np.array_equal(x, extract.load_features(game, 1))
    print("OK  the general to_windows() gives the saved 1 s features exactly")
    for setup in NEW_SETUPS:
        print(f"OK  {setup.name}: {common.frames_per_window(setup.window_s)} frames per window")

    n_files = 0
    for split in EXTRACT_SPLITS:
        for game in utils.games_in(split):
            for half in utils.HALVES:
                n = common.n_windows(sf.info(str(utils.audio_path(game, half))).frames, common.REFERENCE)
                for setup in NEW_SETUPS:
                    x = common.load_raw(setup, game, half)
                    assert x.shape[1] == 31 and np.isfinite(x).all(), (setup.name, game, half)
                    assert abs(len(x) - n) <= 7, (setup.name, game, half, len(x), n)
                    n_files += 1
    print(f"OK  {n_files} saved files: 31 columns, no NaN or inf, about as many windows as the 1 s setup")


def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = [common.run_setup(setup, OUT_DIR) for setup in SETUPS]
    common.compare(results, OUT_DIR, "Q6 window length")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "extract":
        run_extract(int(sys.argv[2]) if len(sys.argv) > 2 else extract.JOBS)
    elif action == "check":
        check()
    elif action == "run":
        run()
