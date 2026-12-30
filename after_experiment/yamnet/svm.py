"""Trains and evaluates an RBF SVM on YAMNet window embeddings.

Usage: venv/bin/python after_experiment/yamnet/svm.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pipeline
import svm

GRID = [{"gamma": g, "C": c} for g in [0.00001, 0.00003, 0.0001, 0.0003] for c in [0.1, 1.0, 10.0]]

if __name__ == "__main__":
    pipeline.run("svm", GRID, svm.fit, svm.score, raw_score=svm.raw_score, jobs=4,
                 results_dir=pipeline.YAMNET_RESULTS_DIR, setup=pipeline.YAMNET_SETUP,
                 note=f"1024 YAMNet numbers per window; RBF kernel, all goal windows + {svm.NEGATIVES_PER_GOAL} others per goal window")
