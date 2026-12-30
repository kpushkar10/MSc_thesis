"""Extracts YAMNet patch embeddings (1024 per 0.96 s patch, hop 0.48 s) for every half to data/embeddings/yamnet/.

Usage:
    venv_yamnet/bin/python after_experiment/yamnet/embed.py check      checks patch timing with synthetic clicks
    venv_yamnet/bin/python after_experiment/yamnet/embed.py extract    extracts all halves not yet saved
"""
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import soundfile as sf

YAMNET_HANDLE = "https://tfhub.dev/google/yamnet/1"
SAMPLE_RATE = 16000
PATCH_HOP_S = 0.48
PATCH_CENTRE_S = 0.4875       # centre of patch k: 0.48 k + 0.4875 s
DIM = 1024
AUDIO_DIR = Path("data/audio")
OUT_DIR = Path("data/embeddings/yamnet")
MATCHES_CSV = Path("matches_all.csv")
SPLITS = ["train", "val", "test"]


def load_model():
    import tensorflow_hub as hub
    return hub.load(YAMNET_HANDLE)


def embed(model, samples):
    """Returns the (patches, 1024) embeddings of a 16 kHz mono signal."""
    _scores, embeddings, _spectrogram = model(samples.astype(np.float32))
    return embeddings.numpy()


def check(model):
    """Checks that a click in silence changes only the patches whose span contains it."""
    silence = np.zeros(20 * SAMPLE_RATE, dtype=np.float32)
    quiet = embed(model, silence)
    for click_s in [5.0, 7.3, 10.01, 13.77]:
        x = silence.copy()
        start = int(click_s * SAMPLE_RATE)
        x[start:start + 80] = 0.5
        changed = np.flatnonzero(np.abs(embed(model, x) - quiet).max(axis=1) > 1e-4)
        first, last = changed[0], changed[-1]
        spans = [(k * PATCH_HOP_S, k * PATCH_HOP_S + 0.975) for k in changed]
        inside = all(a - 0.02 <= click_s <= b + 0.02 for a, b in spans)
        print(f"click at {click_s:6.2f} s -> patches {list(changed)} "
              f"(spans {spans[0][0]:.2f}-{spans[0][1]:.2f} ... {spans[-1][0]:.2f}-{spans[-1][1]:.2f} s), "
              f"click inside every changed patch: {inside}")
        assert inside and len(changed) in (2, 3), changed
    n = embed(model, np.zeros(2700 * SAMPLE_RATE, dtype=np.float32)).shape[0]
    print(f"45 min of audio -> {n} patches (one every {PATCH_HOP_S} s: {2700 / PATCH_HOP_S:.0f})")
    print("OK  patch k is centred about 0.48 k + 0.49 s from the start of the half")


def extract(model):
    matches = pd.read_csv(MATCHES_CSV)
    games = matches[matches["split"].isin(SPLITS)]["game"].tolist()
    todo = [(g, h) for g in games for h in (1, 2) if not (OUT_DIR / g / f"{h}.npy").exists()]
    print(f"{len(games)} matches, {len(games) * 2} halves: {len(todo)} to do", flush=True)
    start = time.time()
    for i, (game, half) in enumerate(todo, 1):
        samples, sr = sf.read(str(AUDIO_DIR / game / f"{half}.flac"), dtype="float32")
        assert sr == SAMPLE_RATE and samples.ndim == 1, (game, half, sr, samples.shape)
        e = embed(model, samples)
        assert e.shape[1] == DIM and np.isfinite(e).all(), (game, half, e.shape)
        assert abs(len(e) - len(samples) / SAMPLE_RATE / PATCH_HOP_S) < 3, (game, half, len(e), len(samples))
        out = OUT_DIR / game / f"{half}.npy"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out.with_suffix(".tmp.npy"), e.astype(np.float16))
        out.with_suffix(".tmp.npy").rename(out)
        if i % 20 == 0 or i == len(todo):
            minutes = (time.time() - start) / 60
            print(f"  {i}/{len(todo)} halves, {minutes:.1f} min, about {minutes / i * (len(todo) - i):.0f} min left",
                  flush=True)


if __name__ == "__main__":
    action = sys.argv[1]
    model = load_model()
    if action == "check":
        check(model)
    elif action == "extract":
        extract(model)
