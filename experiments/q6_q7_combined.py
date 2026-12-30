"""Q6 + Q7: 4 s windows with stacked neighbours at +-1 s and +-2 s, compared with each alone.

Usage: venv/bin/python experiments/q6_q7_combined.py check|run
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common

import numpy as np
import pandas as pd

import q6_window_length
import q7_context

OUT_DIR = common.RESULTS_DIR / "q6_q7_combined"
FOUR_S = next(s for s in q6_window_length.SETUPS if s.window_s == 4.0)
STACKED_2S = next(s for s in q7_context.SETUPS if s.context == ("stack", 2.0))
COMBINED = common.Setup("4 s window + stacked ±2 s", window_s=4.0, context=("stack", 2.0))


def check():
    """Checks the combined features of a real half against the 4 s windows."""
    common.check_reference()
    game = common.utils.games_in("train")[0]
    alone = common.match_features(FOUR_S, game)
    combined = common.match_features(COMBINED, game)
    for half in common.utils.HALVES:
        a, c = alone[half], combined[half]
        assert c.shape == (len(a), 5 * common.N_FEATURES)
        i = len(a) // 2
        for block, k in enumerate([-4, -2, 0, 2, 4]):
            assert np.array_equal(c[i, block * 31:(block + 1) * 31], a[i + k])
        times = common.window_times(len(a), COMBINED)
        assert times[0] == 2.0 and np.isclose(times[i + 4] - times[i], 2.0)
    print("OK  combined: the 4 s windows centred at -2, -1, 0, +1, +2 s, 155 numbers, first centre at 2.0 s")


def against_winners(results):
    """Compares the combination with each winner, match by match."""
    f1 = {summary["setup"]: per_match.set_index("game")["f1"] for summary, per_match in results}
    rows = []
    for winner in [FOUR_S, STACKED_2S]:
        difference = f1[COMBINED.name] - f1[winner.name].loc[f1[COMBINED.name].index]
        low, high = common.threshold.bootstrap_range(difference)
        rows.append({"combined_minus": winner.name, "f1_difference": round(float(difference.mean()), 4),
                     "difference_low": round(float(low), 4), "difference_high": round(float(high), 4),
                     "better": int((difference > 1e-9).sum()), "worse": int((difference < -1e-9).sum())})
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "combined_vs_winners.csv", index=False)
    print("\nThe combination against each winner")
    print(table.to_string(index=False))


def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = [
        common.run_setup(common.REFERENCE, q6_window_length.OUT_DIR),
        common.run_setup(FOUR_S, q6_window_length.OUT_DIR),
        common.run_setup(STACKED_2S, q7_context.OUT_DIR),
        common.run_setup(COMBINED, OUT_DIR),
    ]
    common.compare(results, OUT_DIR, "Q6 + Q7 combined")
    against_winners(results)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check":
        check()
    elif action == "run":
        run()
