"""Q3 for 4 s windows: compares a hop of 0.5 s, 2 s (with and without smoothing) and 4 s.

Usage: venv/bin/python experiments/q3_overlap_4s.py check|run
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common

import numpy as np
import soundfile as sf

from utils import utils
import mfcc
import q6_window_length

OUT_DIR = common.RESULTS_DIR / "q3_overlap_4s"
FOUR_S = next(s for s in q6_window_length.SETUPS if s.window_s == 4.0)
NEW_SETUPS = [
    common.Setup("4 s window, 2 s hop, no smoothing", window_s=4.0, hop_s=2.0),
    common.Setup("4 s window, 2 s hop, 3 windows averaged", window_s=4.0, hop_s=2.0, smooth_side_s=2.0),
    common.Setup("4 s window, 4 s hop (no overlap)", window_s=4.0, hop_s=4.0),
]
HALF_OVERLAP, NO_OVERLAP = NEW_SETUPS[0], NEW_SETUPS[2]


def check():
    common.check_reference()
    game = utils.games_in("train")[0]
    samples, sr = sf.read(str(utils.audio_path(game, 1)), dtype="float32")
    frames = mfcc.frame_features(samples)
    for setup, centres in [(HALF_OVERLAP, [2.0, 4.0, 6.0]), (NO_OVERLAP, [2.0, 6.0, 10.0])]:
        direct = common.to_windows(frames, setup, common.n_windows(len(samples), setup))
        assert np.array_equal(direct, common.load_raw(setup, game, 1))
        assert list(common.window_times(len(direct), setup)[:3]) == centres
        print(f"OK  {setup.name}: the same as computing it directly ({len(direct)} windows, centres {centres} ... s)")
    assert [common.smooth_size(s) for s in [FOUR_S] + NEW_SETUPS] == [5, 1, 3, 1]
    assert common.smooth_size(common.Setup("", hop_s=1.0)) == 3
    print("OK  smoothing over 5 windows (0.5 s hop), 1 and 3 windows (2 s hop), 1 window (4 s hop)")


def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = [common.run_setup(FOUR_S, q6_window_length.OUT_DIR)]
    results += [common.run_setup(setup, OUT_DIR) for setup in NEW_SETUPS]
    results.append(common.run_setup(common.REFERENCE, q6_window_length.OUT_DIR))
    common.compare(results, OUT_DIR, "4 s windows: how much overlap")
    by_name = {summary["setup"]: (summary, per_match) for summary, per_match in results}
    common.compare([by_name[NO_OVERLAP.name], by_name[HALF_OVERLAP.name]], OUT_DIR,
                   "4 s windows: no overlap or 50 % overlap", "no_overlap_vs_50.csv")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check":
        check()
    elif action == "run":
        run()
