"""Trains and evaluates a random forest on YAMNet window embeddings.

Usage: venv/bin/python after_experiment/yamnet/random_forest.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pipeline
import random_forest as rf

GRID = [{"min_samples_leaf": leaf, "max_features": m} for leaf in [1000, 300, 100, 30, 10] for m in [32, 100]]

if __name__ == "__main__":
    pipeline.run("random_forest", GRID, rf.fit, rf.score, raw_score=rf.raw_score, final_fit=rf.final_fit,
                 results_dir=pipeline.YAMNET_RESULTS_DIR, setup=pipeline.YAMNET_SETUP,
                 note=f"1024 YAMNet numbers per window; {rf.FINAL_TREES} trees ({rf.SEARCH_TREES} while choosing the settings)")
