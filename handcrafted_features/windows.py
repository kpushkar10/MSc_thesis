"""
31 numbers per window (1 s long, every 0.5 s): the same windows as the labels and the baseline

usage:
    python handcrafted_features/windows.py match 2     (training match 2, half 1)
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

RMS_ROW, CENTROID_ROW, ZCR_ROW = 26, 27, 28      # where these sit in mfcc.frame_features()

WINDOW_FEATURE_NAMES = (
    [f"mfcc_{k}_mean" for k in range(1, 14)]      # 13
    + [f"delta_{k}_mean" for k in range(1, 14)]   # 13
    + ["rms_db_mean", "rms_db_max", "rms_db_std"] # 3
    + ["centroid_mean", "zcr_mean"]               # 2
)

def to_windows(frames, n_windows):
    """(29, number of frames) -> (n_windows, 31): one row of 31 numbers per window."""
    rows = []
    for i in range(n_windows):
        start = i * features.FRAMES_PER_HOP                       # window i starts at frame i x 50
        w = frames[:, start:start + features.FRAMES_PER_WINDOW]
        rms = w[RMS_ROW]
        rows.append(np.concatenate([
            w[0:26].mean(axis=1),                  # 13 MFCC means + 13 delta means
            [rms.mean(), rms.max(), rms.std()],    # loudness: mean, loudest instant, how much it jumps
            [w[CENTROID_ROW].mean(), w[ZCR_ROW].mean()],
        ]))
    return np.array(rows, dtype="float32")

def window_features(audio_file):
    """The 31 window features of one half: shape (number of windows, 31)."""
    samples, sr = sf.read(str(audio_file), dtype="float32")
    frames = mfcc.frame_features(samples)                  # (29, about 270,000)
    return to_windows(frames, utils.n_windows(len(samples)))

def check_made_up():
    """Frames whose value is simply their own frame number, so every answer is known."""
    n_windows = 4
    n_frames = (n_windows - 1) * features.FRAMES_PER_HOP + features.FRAMES_PER_WINDOW   # 248 frames
    frames = np.tile(np.arange(n_frames, dtype=float), (29, 1))   # every row: 0, 1, 2, ..., 247
    out = to_windows(frames, n_windows)

    assert out.shape == (4, 31), out.shape
    # window i holds frames 50i ... 50i + 97, so its mean is 50i + 48.5 and its max is 50i + 97
    assert np.allclose(out[:, 0], [48.5, 98.5, 148.5, 198.5]), out[:, 0]
    assert np.allclose(out[:, 27], [97, 147, 197, 247]), out[:, 27]
    assert np.allclose(out[:, 28], np.arange(98).std(), atol=1e-4)   # the std of 98 numbers in a row: 28.29
    print("OK  shape", out.shape)
    print("OK  window means", out[:, 0], "= 50 x i + 48.5")
    print("OK  window maxima", out[:, 27], "= 50 x i + 97")
    print(f"OK  window std {out[0, 28]:.2f} (the same for every window)")


def check_match(number):
    """Chunk 15 check on real audio: shape, no NaN, and the RMS mean follows the baseline's window_db()."""
    game = utils.games_in("train")[number]
    path = utils.audio_path(game, 1)
    x = window_features(path)
    n = utils.n_windows(sf.info(str(path)).frames)
    print(game, "half 1")
    print(f"window features: shape {x.shape}, utils.n_windows = {n}, NaN or inf: {(~np.isfinite(x)).sum()}")
    assert x.shape == (n, 31)
    assert np.isfinite(x).all()

    ours = x[:, WINDOW_FEATURE_NAMES.index("rms_db_mean")]
    theirs = baseline.window_db(path)                     # dB of the RMS of the whole second
    print(f"\nRMS mean (ours) vs baseline window_db: correlation {np.corrcoef(ours, theirs)[0, 1]:.4f}, "
          f"ours is {np.mean(theirs - ours):.1f} dB lower on average")
    for shift in [1, 2, 10]:                              # if the windows were misaligned, it would look like this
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