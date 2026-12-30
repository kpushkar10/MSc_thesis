"""Downloads the SoccerNet labels and selects 100 matches split 70/15/15 by league."""
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download
from SoccerNet.utils import getListGames

from sklearn.model_selection import train_test_split

LABELS_DIR = Path("data/labels")
GAMES_CSV = Path("games.csv")
MATCHES_CSV = Path("matches_100.csv")

N_MATCHES = 100
N_TRAIN = 70
SEED = 42

def download_labels():
    """Downloads Labels-v2.json for every SoccerNet game."""
    if Path.exists(LABELS_DIR):
        print("Lables already downloaded!!")
        return
    
    snapshot_download(
        repo_id="SoccerNet/SN-Labels",
        repo_type="dataset",
        allow_patterns=["*/Labels-v2.json"],
        local_dir=LABELS_DIR,
    )

def game_row(game):
    labels = json.loads((LABELS_DIR / game / "Labels-v2.json").read_text())
    
    league, season, _ = game.split("/")
    home_goals, away_goals = labels["gameScore"].split(" - ")
    labelled_goals = sum(1 for a in labels["annotations"] if a["label"] == "Goal")

    return {
        "game": game,
        "league": league,
        "season": season,
        "home": labels["gameHomeTeam"],
        "away": labels["gameAwayTeam"],
        "score": labels["gameScore"],
        "score_goals": int(home_goals) + int(away_goals),
        "labelled_goals": labelled_goals,
    }

def choose_and_split(eligible_matches):
    """Picks N_MATCHES games and splits them 70/15/15, stratified by league."""
    # chosen games and reserves
    chosen_matches, reserve = train_test_split(
        eligible_matches,
        train_size = N_MATCHES,
        stratify = eligible_matches["league"],
        random_state = SEED,
    )

    # chosen games: train and the rest
    train, rest = train_test_split(
        chosen_matches, train_size=N_TRAIN, stratify=chosen_matches["league"], random_state=SEED,
    )

    # the rest: val and test
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest["league"], random_state=SEED,
    )

    return pd.concat([
        train.assign(split="train"),
        val.assign(split="val"),
        test.assign(split="test"),
        reserve.assign(split="reserve"),
    ])

if __name__ == "__main__":
    download_labels()

    games = getListGames(["train", "valid", "test"])
    table = pd.DataFrame([game_row(g) for g in games])

    is_goalless = table["score_goals"] == 0
    is_mismatch = table["labelled_goals"] != table["score_goals"]
    table["eligible"] = ~is_goalless & ~is_mismatch

    table.to_csv(GAMES_CSV, index=False)

    print("games in total:      ", len(table))
    print("0-0 games:           ", is_goalless.sum())
    print("score mismatch games:", (is_mismatch & ~is_goalless).sum())
    print("eligible games:      ", table["eligible"].sum())
    print()
    print("eligible games per league:")
    print(table[table["eligible"]]["league"].value_counts().to_string())
    print()
    print("saved", GAMES_CSV)

    eligible_matches = table[table["eligible"]].drop(columns="eligible")
    matches = choose_and_split(eligible_matches)
    matches.to_csv(MATCHES_CSV, index=False)

    print()
    print("games per split:")
    print(matches["split"].value_counts().to_string())
    print()
    print("chosen games per league and split:")
    chosen = matches[matches["split"] != "reserve"]
    print(pd.crosstab(chosen["league"], chosen["split"], margins=True).to_string())
    print()
    print("saved", MATCHES_CSV)
