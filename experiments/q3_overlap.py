"""Q3: compares 1 s windows every 0.5 s with 1 s windows every 1 s.

Usage: venv/bin/python experiments/q3_overlap.py check|run
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common

import numpy as np
import soundfile as sf

from utils import utils
import mfcc

OUT_DIR = common.RESULTS_DIR / "q3_overlap"
SETUPS = [
    common.REFERENCE,
    common.Setup("1 s window, 1 s hop (no overlap)", hop_s=1.0),
]


def check():
    common.check_reference()
    no_overlap = SETUPS[1]
    game = utils.games_in("train")[0]
    samples, sr = sf.read(str(utils.audio_path(game, 1)), dtype="float32")
    direct = common.to_windows(mfcc.frame_features(samples), no_overlap, common.n_windows(len(samples), no_overlap))
    assert np.array_equal(direct, common.load_raw(no_overlap, game, 1))
    print(f"OK  every 2nd saved window = 1 s windows computed directly every 1 s ({len(direct)} windows)")
    print(f"OK  smoothing: {common.smooth_size(SETUPS[0])} windows at a 0.5 s hop, "
          f"{common.smooth_size(no_overlap)} windows at a 1 s hop (both: centres within 1 s)")


def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = [common.run_setup(setup, OUT_DIR) for setup in SETUPS]
    common.compare(results, OUT_DIR, "Q3 overlap")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check":
        check()
    elif action == "run":
        run()
