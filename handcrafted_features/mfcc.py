"""Frame features: 13 MFCCs, 13 deltas, RMS, spectral centroid and zero-crossing rate (29 per frame).

Usage:
    python handcrafted_features/mfcc.py check
    python handcrafted_features/mfcc.py plot 2
"""


import sys
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path.cwd()))
from utils import utils
import features

N_MFCC = 13
N_MELS = 40          # mel bands
DELTA_WIDTH = 9      # frames per delta

RESULTS_DIR = utils.RESULTS_DIR
TEXT_COLOR = "#52514e"
LINE_COLOR = "#2a78d6"
GOAL_COLOR = "#eb6834"
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_orange", ["#2a78d6", "#f0efec", "#eb6834"])

def frame_mfcc(samples):
    """Returns 13 MFCCs per frame: (13, frames)."""
    return librosa.feature.mfcc(
        y=samples,
        sr=utils.SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=features.FRAME,
        hop_length=features.FRAME_HOP,
        center=False,
        n_mels=N_MELS,
    )

def frame_delta(mfcc):
    """Returns the deltas of the MFCCs."""
    return librosa.feature.delta(mfcc, width=DELTA_WIDTH)


def frame_features(samples):
    """Returns all 29 frame features of one half: (29, frames)."""
    mfcc = frame_mfcc(samples)
    return np.vstack([
        mfcc,
        frame_delta(mfcc),
        features.frame_rms_db(samples),
        features.frame_centroid(samples),
        features.frame_zcr(samples),
    ])


def check_mfcc():
    """Checks the deltas and feature shapes on synthetic input."""
    # a steady ramp has a constant delta
    ramp = np.array([np.arange(20) * 2.0])
    delta = frame_delta(ramp)
    assert np.allclose(delta, 2.0), delta
    print("OK  a row rising by 2 per frame has delta 2:", delta[0, :5].round(3), "...")

    # a constant row has delta 0
    flat = np.full((1, 20), 7.0)
    assert np.allclose(frame_delta(flat), 0.0)
    print("OK  a row that never changes has delta 0")

    # one second of a tone gives 29 rows
    t = np.arange(utils.SAMPLE_RATE) / utils.SAMPLE_RATE
    tone = (0.1 * np.sin(2 * np.pi * 440 * t)).astype("float32")
    f = frame_features(tone)
    assert f.shape == (29, features.FRAMES_PER_WINDOW), f.shape
    assert np.isfinite(f).all()
    print(f"OK  1 s of a 440 Hz beep -> shape {f.shape}, no NaN; "
          f"centroid {f[27].mean():.0f} Hz, rms {f[26].mean():.1f} dB")


def plot_around_goal(number):
    """Plots RMS, MFCCs and deltas from 30 s before to 30 s after a goal."""
    game = utils.games_in("train")[number]
    goals = utils.load_goals(game)
    half = 1 if goals[1] else 2
    goal = goals[half][0]

    samples, sr = sf.read(str(utils.audio_path(game, half)), dtype="float32")
    f = frame_features(samples)
    print(game)
    print(f"half {half}: {f.shape[0]} features x {f.shape[1]} frames, NaN or inf: {(~np.isfinite(f)).sum()}")

    frame_times = np.arange(f.shape[1]) * features.FRAME_HOP / sr + features.FRAME / sr / 2
    near = np.abs(frame_times - goal) <= 30
    x = frame_times[near] - goal

    def usual(rows):
            """Z-scores each row."""
            return (rows - rows.mean(axis=1, keepdims=True)) / rows.std(axis=1, keepdims=True)
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True,
                                gridspec_kw={"height_ratios": [1, 2, 2]})
    axes[0].plot(x, f[26, near], color=LINE_COLOR, linewidth=0.6)
    axes[0].set_ylabel("RMS (dB)", color=TEXT_COLOR)
    for ax, rows, title in [(axes[1], f[0:13, near], "13 MFCCs"), (axes[2], f[13:26, near], "13 deltas")]:
        image = ax.imshow(usual(rows), aspect="auto", origin="lower", cmap=DIVERGING, vmin=-3, vmax=3,
                            extent=[x[0], x[-1], 0.5, 13.5])
        ax.set_ylabel(title, color=TEXT_COLOR)
        ax.set_yticks([1, 5, 9, 13])
    for ax in axes:
        ax.axvline(0, color=GOAL_COLOR, linestyle="--", linewidth=1.5)
        ax.tick_params(colors=TEXT_COLOR)
    axes[0].text(0, axes[0].get_ylim()[1], " goal", color=TEXT_COLOR, fontsize=9, va="top")
    axes[-1].set_xlabel("seconds from the goal", color=TEXT_COLOR)
    bar = fig.colorbar(image, ax=axes, shrink=0.6)
    bar.set_label("below usual  <-  0  ->  above usual", color=TEXT_COLOR)
    fig.suptitle(f"{game}, half {half}", fontsize=10, color=TEXT_COLOR)

    out_file = RESULTS_DIR / f"mfcc_train_{number}.png"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=120)
    plt.close(fig)
    print("saved", out_file)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "check":
        check_mfcc()
    elif action == "plot":
        number = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        plot_around_goal(number)