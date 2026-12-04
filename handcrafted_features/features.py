"""
cut audio into short frames and compute three simple features per frame:
RMS loudness, zero-crossing rate and spectral centroid

when running from the project folder:
    python handcrafted/features.py frames 0     (training match 0)
"""

import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path.cwd()))
from utils import utils

FRAME = 400          # 400 samples = 25 ms: one frame
FRAME_HOP = 160      # 160 samples = 10 ms
FLOOR_DB = -80.0     # anythiny below this we don't consider, becasue it will be too silient

FRAMES_PER_WINDOW = 1 + (utils.WINDOW - FRAME) // FRAME_HOP   # 98 frames fit in one 1 s window
FRAMES_PER_HOP = utils.HOP // FRAME_HOP

def frame_rms_db(samples):
    """Loudness of every frame, in dB."""
    rms = librosa.feature.rms(y=samples, frame_length=FRAME, hop_length=FRAME_HOP, center=False)[0]
    floor = 10 ** (FLOOR_DB / 20)                    # -80 dB as an RMS value = 0.0001
    return 20 * np.log10(np.maximum(rms, floor))

def frame_zcr(samples):
    """Zero-crossing rate of every frame: how many times the wave changes sign / the frame length."""
    return librosa.feature.zero_crossing_rate(samples, frame_length=FRAME, hop_length=FRAME_HOP, center=False)[0]

def frame_centroid(samples):
    """Spectral centroid of every frame, in Hz: the 'centre of mass' of its frequencies."""
    return librosa.feature.spectral_centroid(
        y=samples, sr=utils.SAMPLE_RATE, n_fft=FRAME, hop_length=FRAME_HOP, center=False,
    )[0]

def window_frames(values, i):
    """The 98 frame values that belong to window i."""
    start = i * FRAMES_PER_HOP
    return values[start:start + FRAMES_PER_WINDOW]

def describe(name, i, time, features):
    """Print a short summary of the three features in window i (whose centre is at `time` seconds)."""
    print(f"\n{name}: window {i}, {utils.mmss(time)} into the half")
    for feature, values in features.items():
        v = window_frames(values, i)
        print(f"  {feature:10s} {len(v)} frames   mean {v.mean():8.3f}   min {v.min():8.3f}   max {v.max():8.3f}")


def check_frames(number):
    """compare one second at a goal with one ordinary second, in a training match"""
    game = utils.games_in("train")[number]
    goals = utils.load_goals(game)
    half = 1 if goals[1] else 2 # choosing a half that has a goal
    goal = goals[half][0]


    samples, sr = sf.read(str(utils.audio_path(game, half)), dtype="float32")

    # get the features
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
    calm = goal - 120 if goal >= 120 else goal + 120             # 2 minutes before (or after, if the goal is early)
    goal_window = int(np.argmin(np.abs(times - (goal + 1))))      # 1 s after the goal: about when the crowd peaks
    calm_window = int(np.argmin(np.abs(times - calm)))            # the window whose centre is closest to `calm`
    print(f"goal at {utils.mmss(goal)}")
    describe("at the goal", goal_window, times[goal_window], features)
    describe("2 minutes away", calm_window, times[calm_window], features)


if __name__ == "__main__":
    action = sys.argv[1]
    number = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if action == "frames":
        check_frames(number)