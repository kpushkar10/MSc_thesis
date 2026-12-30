"""Trains and evaluates logistic regression on YAMNet window embeddings.

Usage: venv/bin/python after_experiment/yamnet/logistic_regression.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pipeline
import logistic_regression as lr

if __name__ == "__main__":
    pipeline.run("logistic_regression", lr.GRID, lr.fit, lr.score, raw_score=lr.raw_score,
                 results_dir=pipeline.YAMNET_RESULTS_DIR, setup=pipeline.YAMNET_SETUP,
                 note="1024 YAMNet numbers per window (mean of the 0.96 s patches whose centre is in the window)")
