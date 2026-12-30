"""Finds val windows whose YAMNet LR raw score is more than 8 IQRs below the match median, and describes them.

Usage:
    venv/bin/python after_experiment/yamnet/low_windows.py find            lists the windows, saves 20 s clips
    venv_yamnet/bin/python after_experiment/yamnet/low_windows.py classes  adds YAMNet's top 3 classes
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

OUT = Path("after_experiment/results/yamnet/low_windows/low_windows.csv")
CLIPS = Path("data/listen_low_windows")
SPREADS = 8                     # IQRs below the match median
SAMPLE_RATE = 16000


def find():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import joblib
    import pipeline
    import logistic_regression as lr
    import windows
    common, utils = pipeline.common, pipeline.utils
    yamnet = joblib.load(pipeline.YAMNET_RESULTS_DIR / "logistic_regression" / "model.joblib")
    hand = joblib.load(pipeline.RESULTS_DIR / "logistic_regression" / "model.joblib")
    rms_column = windows.WINDOW_FEATURE_NAMES.index("rms_db_mean")

    def spreads_below(raw):
        both = np.concatenate(list(raw.values()))
        q1, median, q3 = np.percentile(both, [25, 50, 75])
        return {h: (median - r) / (q3 - q1) for h, r in raw.items()}

    rows = []
    for game in utils.games_in("val"):
        x, xh = common.match_features(pipeline.YAMNET_SETUP, game), common.match_features(pipeline.SETUP, game)
        below = spreads_below({h: lr.raw_score(yamnet, x[h]) for h in utils.HALVES})
        below_hand = spreads_below({h: lr.raw_score(hand, xh[h]) for h in utils.HALVES})
        for half in utils.HALVES:
            low = np.flatnonzero(below[half] > SPREADS)
            if not len(low):
                continue
            audio, sr = sf.read(str(utils.audio_path(game, half)), dtype="float64")
            times = common.window_times(len(below[half]), pipeline.SETUP)
            rms = common.load_raw(pipeline.SETUP, game, half)[:, rms_column]
            for i in low:
                w = audio[int((times[i] - 2) * sr):int((times[i] + 2) * sr)]
                rows.append({"game": game, "half": half, "time": times[i],
                             "yamnet_spreads_below": round(float(below[half][i]), 1),
                             "hand_spreads_below": round(float(below_hand[half][i]), 1),
                             "rms_db": round(float(rms[i]), 1), "zero_fraction": round(float((w == 0).mean()), 3),
                             "sample_mean": round(float(w.mean()), 4), "sample_std": round(float(w.std()), 5)})
            worst = times[low[np.argmax(below[half][low])]]
            start = max(0, int((worst - 10) * sr))
            CLIPS.mkdir(parents=True, exist_ok=True)
            name = game.split("/")[-1][:40].replace(" ", "_") + f"_h{half}_{int(worst)}s.wav"
            sf.write(CLIPS / name, audio[start:start + 20 * sr].astype("float32"), sr)
    d = pd.DataFrame(rows)
    d["kind"] = np.select([d.zero_fraction > 0.5, d.zero_fraction > 0.01, d.sample_std < 0.001],
                          ["dropout (exact zero)", "partly dropout", "silence on a constant offset"], "real sound (quiet)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, index=False)
    print(f"{len(d)} extremely low windows in {d.game.nunique()} of 79 val matches")
    print(d.kind.value_counts().to_string())
    print(f"the same windows in the 31-feature model: at most {d.hand_spreads_below.max()} spreads below its median")


def classes():
    import csv
    import os
    import warnings
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    warnings.filterwarnings("ignore")
    import tensorflow as tf
    import tensorflow_hub as hub
    model = hub.load("https://tfhub.dev/google/yamnet/1")
    names = [r["display_name"] for r in csv.DictReader(tf.io.gfile.GFile(model.class_map_path().numpy().decode()))]
    d = pd.read_csv(OUT)
    top3 = {}
    for (game, half), g in d.groupby(["game", "half"], sort=False):
        audio, sr = sf.read(f"data/audio/{game}/{half}.flac", dtype="float32")
        for i, r in g.iterrows():
            scores, _, _ = model(audio[int((r.time - 2) * sr):int((r.time + 2) * sr)])
            mean = scores.numpy().mean(axis=0)
            top3[i] = "; ".join(f"{names[k]} {mean[k]:.2f}" for k in np.argsort(mean)[::-1][:3])
    d["yamnet_top3"] = pd.Series(top3)
    d.to_csv(OUT, index=False)
    print(d.groupby("kind")["yamnet_top3"].agg(lambda s: s.str.split(";").str[0].value_counts().head(3).to_dict()).to_string())


if __name__ == "__main__":
    {"find": find, "classes": classes}[sys.argv[1]]()
