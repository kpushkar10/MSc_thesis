"""Downloads the match videos, extracts and checks the audio, deletes the videos, and replaces broken matches with reserves."""

import importlib
import shutil
import sys
from pathlib import Path

import pandas as pd
from SoccerNet.Downloader import SoccerNetDownloader

sys.path.insert(0, str(Path.cwd()))
from utils import utils
MATCHES_CSV = utils.MATCHES_CSV
VIDEO_DIR = Path("data/videos")
AUDIO_DIR = Path("data/audio")

USED_SPLITS = ["train", "val", "test"]

HALVES = [1, 2]
BATCH_SIZE = 10

extract_aud_from_one_vid = importlib.import_module("extract_aud_from_one_vid")

def video_path(game, half):
    return VIDEO_DIR/game/f"{half}_224p.mkv"

def audio_path(game, half):
    return AUDIO_DIR / game / f"{half}.flac"

def half_done(game, half):
    return audio_path(game, half).exists() and not video_path(game, half).exists()

def match_done(game):
    return all(half_done(game, half) for half in HALVES)

def download(game):
    """Downloads the 224p video of every half of a game."""
    files = [video_path(game, half).name for half in HALVES if not half_done(game, half)]
    SoccerNetDownloader(LocalDirectory=str(VIDEO_DIR)).downloadGame(game=game, files=files)

def process(game):
    """Extracts and checks each unfinished half; returns None if fine, else the problem."""
    for half in HALVES:
        if half_done(game, half):
            continue
        video, audio = video_path(game, half), audio_path(game, half)
        extract_aud_from_one_vid.extract_audio(video, audio)
        problem = extract_aud_from_one_vid.audio_problem(audio, video)
        if problem is not None:
            return f"half {half}: {problem}"
        video.unlink()
    return None

def replace(game, problem):
    """Marks a broken game as bad and gives its split to the next reserve of the same league."""
    matches = pd.read_csv(MATCHES_CSV)
    i = matches.index[matches["game"] == game][0]
    league, split = matches.at[i, "league"], matches.at[i, "split"]
    matches.at[i, "split"] = "bad"
    matches.at[i, "problem"] = problem

    spares = matches.index[(matches["split"] == "reserve") & (matches["league"] == league)]
    if len(spares) == 0:
        print("----> no reserve game left for", league)
    else:
        matches.at[spares[0], "split"] = split
        print("----> replaced by", matches.at[spares[0], "game"], f"({split})")
    matches.to_csv(MATCHES_CSV, index=False)

    shutil.rmtree(VIDEO_DIR / game, ignore_errors=True)
    shutil.rmtree(AUDIO_DIR / game, ignore_errors=True) 

def todo_games():
    """Returns the chosen games that are not finished yet."""
    matches = pd.read_csv(MATCHES_CSV)
    chosen = matches[matches["split"].isin(USED_SPLITS)]["game"]
    return [game for game in chosen if not match_done(game)]

def run(limit=None):
    """Processes all unfinished games in batches."""
    while True:
        todo = todo_games()[:limit]
        if not todo:
            break

        for start in range(0, len(todo), BATCH_SIZE):
            batch = todo[start:start + BATCH_SIZE]
            print(f"\n=== batch: games {start + 1}-{start + len(batch)} of {len(todo)} ===")
            for game in batch: # download the batch
                print("download", game)
                download(game)

            for game in batch: # extract, check, delete videos
                problem = process(game)

                if problem is None:
                    print("OK  ", game)

                else:
                    print("BAD ", game, "-", problem)
                    replace(game, problem)

        if limit is not None:
            break

    print("\nunfinished games left:", len(todo_games()))

if __name__ == "__main__":
    
    run()