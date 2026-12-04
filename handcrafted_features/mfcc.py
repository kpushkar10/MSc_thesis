"""
13 MFCCs and their 13 deltas for every frame, then all 29 frame features together:
13 MFCC + 13 delta + RMS + spectral centroid + zero-crossing rate

usage:
    python handcrafted/mfcc.py check        (small made-up checks)
    python handcrafted/mfcc.py plot 2       (training match 2: MFCCs around a goal)
"""


import sys
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path.cwd()))  # the project folder, so that "utils" can be found
from utils import utils
import features

N_MFCC = 13          # how many MFCCs per frame
N_MELS = 40          # how many mel bands the spectrum is squeezed into first
DELTA_WIDTH = 9      # a delta looks at 9 frames: 4 before, this one, 4 after (90 ms)

RESULTS_DIR = Path("results")
TEXT_COLOR = "#52514e"
LINE_COLOR = "#2a78d6"
GOAL_COLOR = "#eb6834"
# diverging colours: blue = below usual, light grey = usual, orange = above usual
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_orange", ["#2a78d6", "#f0efec", "#eb6834"])

def frame_mfcc(samples):
    """13 MFCCs for every frame: shape (13, number of frames)."""
    return librosa.feature.mfcc(
        y=samples,
        sr=utils.SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=features.FRAME,            # 25 ms frames
        hop_length=features.FRAME_HOP,   # every 10 ms
        center=False,                    # frame 0 starts at sample 0
        n_mels=N_MELS,
    )

def frame_delta(mfcc):
    """How fast each MFCC is changing, frame by frame: the same shape as mfcc."""
    return librosa.feature.delta(mfcc, width=DELTA_WIDTH)


def frame_features(samples):
    """All 29 features for every frame of one half: shape (29, number of frames)."""
    mfcc = frame_mfcc(samples)
    return np.vstack([
        mfcc,                                   # rows 0-12
        frame_delta(mfcc),                      # rows 13-25
        features.frame_rms_db(samples),         # row 26
        features.frame_centroid(samples),       # row 27
        features.frame_zcr(samples),            # row 28
    ])



def check_mfcc():
    """Small made-up checks where the answer is known."""
    # 1. a delta is the slope: a row that goes up by 2 every frame has delta 2 everywhere
    ramp = np.array([np.arange(20) * 2.0])                   # 0, 2, 4, ..., 38
    delta = frame_delta(ramp)
    assert np.allclose(delta, 2.0), delta
    print("OK  a row rising by 2 per frame has delta 2:", delta[0, :5].round(3), "...")

    # 2. a row that does not change has delta 0
    flat = np.full((1, 20), 7.0)
    assert np.allclose(frame_delta(flat), 0.0)
    print("OK  a row that never changes has delta 0")

    # 3. one second of made-up sound gives 29 rows and one column per frame
    t = np.arange(utils.SAMPLE_RATE) / utils.SAMPLE_RATE      # 16000 time points = 1 s
    tone = (0.1 * np.sin(2 * np.pi * 440 * t)).astype("float32")   # a 440 Hz beep
    f = frame_features(tone)
    assert f.shape == (29, features.FRAMES_PER_WINDOW), f.shape
    assert np.isfinite(f).all()
    print(f"OK  1 s of a 440 Hz beep -> shape {f.shape}, no NaN; "
          f"centroid {f[27].mean():.0f} Hz, rms {f[26].mean():.1f} dB")


def plot_around_goal(number):
    """Plot RMS, the 13 MFCCs and the 13 deltas from 30 s before to 30 s after a goal (TRAINING match)."""
    game = utils.games_in("train")[number]
    goals = utils.load_goals(game)
    half = 1 if goals[1] else 2
    goal = goals[half][0]

    samples, sr = sf.read(str(utils.audio_path(game, half)), dtype="float32")
    f = frame_features(samples)
    print(game)
    print(f"half {half}: {f.shape[0]} features x {f.shape[1]} frames, NaN or inf: {(~np.isfinite(f)).sum()}")

    frame_times = np.arange(f.shape[1]) * features.FRAME_HOP / sr + features.FRAME / sr / 2   # centre of each frame
    near = np.abs(frame_times - goal) <= 30                                                  # 30 s each side
    x = frame_times[near] - goal

    def usual(rows):
            """Each row as 'how far from its own usual value' (z-score), so all 13 rows share one colour scale."""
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
    bar = fig.colorbar(image, ax=axes, shrink=0.6)    # ax=axes: all 3 panels shrink the same, so they stay lined up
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