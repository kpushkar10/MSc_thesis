"""Frame features: RMS loudness, zero-crossing rate and spectral centroid (25 ms frames, 10 ms hop).

Usage: python handcrafted_features/features.py frames 0
"""

import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path.cwd()))
from utils import utils

FRAME = 400          # 25 ms
FRAME_HOP = 160      # 10 ms
FLOOR_DB = -80.0     # dB floor

FRAMES_PER_WINDOW = 1 + (utils.WINDOW - FRAME) // FRAME_HOP
FRAMES_PER_HOP = utils.HOP // FRAME_HOP

def frame_rms_db(samples):
    """Returns the RMS loudness of every frame in dB."""
    rms = librosa.feature.rms(y=samples, frame_length=FRAME, hop_length=FRAME_HOP, center=False)[0]
    floor = 10 ** (FLOOR_DB / 20)
    return 20 * np.log10(np.maximum(rms, floor))

def frame_zcr(samples):
    """Returns the zero-crossing rate of every frame."""
    return librosa.feature.zero_crossing_rate(samples, frame_length=FRAME, hop_length=FRAME_HOP, center=False)[0]

def frame_centroid(samples):
    """Returns the spectral centroid of every frame in Hz."""
    return librosa.feature.spectral_centroid(
        y=samples, sr=utils.SAMPLE_RATE, n_fft=FRAME, hop_length=FRAME_HOP, center=False,
    )[0]

def window_frames(values, i):
    """Returns the frame values of window i."""
    start = i * FRAMES_PER_HOP
    return values[start:start + FRAMES_PER_WINDOW]

def describe(name, i, time, features):
    """Prints a summary of the three features in window i."""
    print(f"\n{name}: window {i}, {utils.mmss(time)} into the half")
    for feature, values in features.items():
        v = window_frames(values, i)
        print(f"  {feature:10s} {len(v)} frames   mean {v.mean():8.3f}   min {v.min():8.3f}   max {v.max():8.3f}")


def check_frames(number):
    """Compares the features at a goal with a calm moment in a training match."""
    game = utils.games_in("train")[number]
    goals = utils.load_goals(game)
    half = 1 if goals[1] else 2
    goal = goals[half][0]


    samples, sr = sf.read(str(utils.audio_path(game, half)), dtype="float32")

    features = {
        "rms_db": frame_rms_db(samples),
        "zcr": frame_zcr(samples),
        "centroid": frame_centroid(samples),
    }

    n_frames = len(features["rms_db"])
    n_windows = utils.n_windows(len(samples))

    print(game)
    print(f"half {half}: {len(samples) / sr:.1f} s -> {n_frames} frames, {n_windows} windows, "
            f"{FRAMES_PER_WINDOW} frames per window, next window every {FRAMES_PER_HOP} frames")
    last = window_frames(features["rms_db"], n_windows - 1)
    assert len(last) == FRAMES_PER_WINDOW, "the last window does not have 98 frames"

    times = utils.window_times(n_windows)
    calm = goal - 120 if goal >= 120 else goal + 120             # 2 minutes before the goal (after, if the goal is early)
    goal_window = int(np.argmin(np.abs(times - (goal + 1))))
    calm_window = int(np.argmin(np.abs(times - calm)))
    print(f"goal at {utils.mmss(goal)}")
    describe("at the goal", goal_window, times[goal_window], features)
    describe("2 minutes away", calm_window, times[calm_window], features)


if __name__ == "__main__":
    action = sys.argv[1]
    number = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if action == "frames":
        check_frames(number)