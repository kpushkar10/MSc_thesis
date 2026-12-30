"""Q7 for 4 s windows every 2 s: compares the window alone with neighbours 3 s before and after.

Usage: venv/bin/python experiments/q7_context_4s.py check|run
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common

import numpy as np

from utils import utils
import q3_overlap_4s

OUT_DIR = common.RESULTS_DIR / "q7_context_4s"
ALONE = q3_overlap_4s.HALF_OVERLAP
NEIGHBOURS = common.Setup("4 s window, 2 s hop, neighbours ±3 s", window_s=4.0, hop_s=2.0, context=("sides", 3.0))


def check():
    """Checks the neighbour blocks of a real match against the 0.5 s hop windows."""
    common.check_reference()
    game = utils.games_in("train")[0]
    alone, with_sides = common.match_features(ALONE, game), common.match_features(NEIGHBOURS, game)
    raw = {h: common.load_raw(ALONE, game, h) for h in utils.HALVES}
    both = np.concatenate([raw[h] for h in utils.HALVES])
    mean, std = both.mean(axis=0), both.std(axis=0)
    for half in utils.HALVES:
        a, c = alone[half], with_sides[half]
        fine = common.load_raw(common.Setup("", window_s=4.0), game, half)
        fine_times = common.window_times(len(fine), common.Setup("", window_s=4.0))
        times = common.window_times(len(c), NEIGHBOURS)
        assert c.shape == (len(a), 93) and np.array_equal(c[:, 31:62], a)
        for i in [5, len(c) // 2, len(c) - 5]:
            for block, side in [(0, -3.0), (2, 3.0)]:
                row = int(np.flatnonzero(np.isclose(fine_times, times[i] + side))[0])
                assert np.allclose(c[i, block * 31:(block + 1) * 31], (fine[row] - mean) / std, atol=1e-5)
    print("OK  middle block = the 4 s window alone; the other two = the windows centred 3 s before and after; 93 numbers")


def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = [common.run_setup(ALONE, q3_overlap_4s.OUT_DIR), common.run_setup(NEIGHBOURS, OUT_DIR)]
    common.compare(results, OUT_DIR, "Q7 on 4 s windows: neighbours 3 s before and after")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check":
        check()
    elif action == "run":
        run()
