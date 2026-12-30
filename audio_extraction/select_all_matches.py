"""Writes matches_all.csv: every usable SoccerNet game with the official train / val / test split.

Usage: python audio_extraction/select_all_matches.py
"""
from pathlib import Path

import pandas as pd
from SoccerNet.utils import getListGames

GAMES_CSV = Path("games.csv")
MATCHES_100_CSV = Path("matches_100.csv")
MATCHES_ALL_CSV = Path("matches_all.csv")
OFFICIAL_SPLITS = {"train": "train", "valid": "val", "test": "test"}


def official_split():
    """Returns {game: split} from SoccerNet's official lists."""
    return {game: ours for theirs, ours in OFFICIAL_SPLITS.items() for game in getListGames([theirs])}


if __name__ == "__main__":
    games = pd.read_csv(GAMES_CSV)
    usable = games[games["eligible"]].drop(columns="eligible").copy()
    usable["split"] = usable["game"].map(official_split())
    assert usable["split"].notna().all(), "a usable game is in none of the official splits"
    usable["problem"] = None

    first_run = pd.read_csv(MATCHES_100_CSV).set_index("game")
    broken = first_run.index[first_run["split"] == "bad"]
    is_broken = usable["game"].isin(broken)
    usable.loc[is_broken, "problem"] = usable.loc[is_broken, "game"].map(first_run["problem"])
    usable.loc[is_broken, "split"] = "bad"

    usable.to_csv(MATCHES_ALL_CSV, index=False)

    print("usable games:", len(usable), "  (broken audio, known from the first run:", int(is_broken.sum()), ")")
    print()
    print("games per split:")
    print(usable["split"].value_counts().reindex(["train", "val", "test", "bad"]).to_string())
    print()
    print("games per league and split:")
    used = usable[usable["split"] != "bad"]
    print(pd.crosstab(used["league"], used["split"], margins=True)[["train", "val", "test", "All"]].to_string())
    print()
    print("saved", MATCHES_ALL_CSV)
