"""Q7: compares the window alone with stacked neighbours (+-1 s, +-2 s) and +-5 s averaged blocks.

Usage: venv/bin/python experiments/q7_context.py check|run
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common

import numpy as np

OUT_DIR = common.RESULTS_DIR / "q7_context"
SETUPS = [
    common.REFERENCE,
    common.Setup("stacked ±1 s", context=("stack", 1.0)),
    common.Setup("stacked ±2 s", context=("stack", 2.0)),
    common.Setup("±5 s blocks", context=("blocks", 5.0)),
]


def check():
    """Checks add_context on a synthetic half whose rows equal their window numbers."""
    common.check_reference()
    x = np.tile(np.arange(20, dtype=float)[:, None], (1, 31))
    one = common.add_context(x, SETUPS[1])
    assert one.shape == (20, 93)
    assert list(one[10, [0, 31, 62]]) == [8, 10, 12]
    assert list(one[0, [0, 31, 62]]) == [0, 0, 2]
    two = common.add_context(x, SETUPS[2])
    assert two.shape == (20, 155) and list(two[10, ::31]) == [6, 8, 10, 12, 14]
    blocks = common.add_context(x, SETUPS[3])
    assert blocks.shape == (20, 93)
    assert blocks[10, 0] == np.mean(range(0, 10)) and blocks[10, 31] == 10 and blocks[10, 62] == np.mean(list(range(11, 20)) + [19])
    print("OK  stacked ±1 s: window 10 sees windows 8, 10, 12; window 0 sees 0, 0, 2")
    print("OK  stacked ±2 s: window 10 sees windows 6, 8, 10, 12, 14")
    print(f"OK  ±5 s blocks: window 10 sees the mean of windows 0-9 ({blocks[10, 0]}), itself, "
          f"and the mean of windows 11-20 with the last one repeated ({blocks[10, 62]:.1f})")


def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = [common.run_setup(setup, OUT_DIR) for setup in SETUPS]
    common.compare(results, OUT_DIR, "Q7 context")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check":
        check()
    elif action == "run":
        run()
