"""Window features: 31 numbers per 1 s window (0.5 s hop) from the 29 frame features.

Usage: python handcrafted_features/windows.py match 2
"""


import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path.cwd()))
from utils import utils
from baseline import baseline
import features
import mfcc

RMS_ROW, CENTROID_ROW, ZCR_ROW = 26, 27, 28      # rows in mfcc.frame_features()

WINDOW_FEATURE_NAMES = (
    [f"mfcc_{k}_mean" for k in range(1, 14)]
    + [f"delta_{k}_mean" for k in range(1, 14)]
    + ["rms_db_mean", "rms_db_max", "rms_db_std"]
    + ["centroid_mean", "zcr_mean"]
)

def to_windows(frames, n_windows):
    """Turns frame features (29, frames) into window features (n_windows, 31)."""
    rows = []
    for i in range(n_windows):
        start = i * features.FRAMES_PER_HOP
        w = frames[:, start:start + features.FRAMES_PER_WINDOW]
        rms = w[RMS_ROW]
        rows.append(np.concatenate([
            w[0:26].mean(axis=1),
            [rms.mean(), rms.max(), rms.std()],    # RMS mean, max, std
            [w[CENTROID_ROW].mean(), w[ZCR_ROW].mean()],
        ]))
    return np.array(rows, dtype="float32")

def window_features(audio_file):
    """Returns the 31 window features of one half."""
    samples, sr = sf.read(str(audio_file), dtype="float32")
    frames = mfcc.frame_features(samples)
    return to_windows(frames, utils.n_windows(len(samples)))

def check_made_up():
    """Checks to_windows on frames whose values equal their frame number."""
    n_windows = 4
    n_frames = (n_windows - 1) * features.FRAMES_PER_HOP + features.FRAMES_PER_WINDOW
    frames = np.tile(np.arange(n_frames, dtype=float), (29, 1))
    out = to_windows(frames, n_windows)

    assert out.shape == (4, 31), out.shape
    assert np.allclose(out[:, 0], [48.5, 98.5, 148.5, 198.5]), out[:, 0]
    assert np.allclose(out[:, 27], [97, 147, 197, 247]), out[:, 27]
    assert np.allclose(out[:, 28], np.arange(98).std(), atol=1e-4)
    print("OK  shape", out.shape)
    print("OK  window means", out[:, 0], "= 50 x i + 48.5")
    print("OK  window maxima", out[:, 27], "= 50 x i + 97")
    print(f"OK  window std {out[0, 28]:.2f} (the same for every window)")


def check_match(number):
    """Checks a real half: shape, no NaN, and the RMS mean matches the baseline."""
    game = utils.games_in("train")[number]
    path = utils.audio_path(game, 1)
    x = window_features(path)
    n = utils.n_windows(sf.info(str(path)).frames)
    print(game, "half 1")
    print(f"window features: shape {x.shape}, utils.n_windows = {n}, NaN or inf: {(~np.isfinite(x)).sum()}")
    assert x.shape == (n, 31)
    assert np.isfinite(x).all()

    ours = x[:, WINDOW_FEATURE_NAMES.index("rms_db_mean")]
    theirs = baseline.window_db(path)
    print(f"\nRMS mean (ours) vs baseline window_db: correlation {np.corrcoef(ours, theirs)[0, 1]:.4f}, "
          f"ours is {np.mean(theirs - ours):.1f} dB lower on average")
    for shift in [1, 2, 10]:
        r = np.corrcoef(ours[shift:], theirs[:-shift])[0, 1]
        print(f"  shifted by {shift} window(s): correlation {r:.4f}")

    print("\nfirst window:")
    for name, value in zip(WINDOW_FEATURE_NAMES, x[0]):
        print(f"  {name:15s} {value:10.3f}")

if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check":
        check_made_up()
    elif action == "match":
        number = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        check_match(number)