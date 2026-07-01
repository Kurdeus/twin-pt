"""
twin-pt - predicts what score you'd give an anime, based on your own
AniList completed list.

Usage:
    python main.py                  # predict the default test anime
    python main.py --id 20958       # predict a specific AniList anime ID
    python main.py --logout         # delete the saved session and re-login next run

First run:
    1. Opens your browser to log in to AniList and authorize the app.
    2. Downloads your COMPLETED list and trains a small neural net on it.
    3. Saves the trained model (anime_model.pt) and your session
       (session.pickle) so future runs skip both steps.
"""

from __future__ import annotations

import argparse
import os
import warnings

from app.auth.session import get_authenticated_client
from app.ml.predictor import load_or_train, predict
from app.config.settings import load_config
from app.config.constants import SESSION_PATH
from app.api.anilist import fetch_anime, fetch_json_data
from app.display.report import print_result

warnings.filterwarnings("ignore")

DEFAULT_ANIME_ID = 198113  # AniList ID for "Kimi no Na wa." (Your Name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict your AniList score for an anime.")
    parser.add_argument(
        "--id", type=int, default=DEFAULT_ANIME_ID, help="AniList anime ID to predict"
    )
    parser.add_argument(
        "--logout", action="store_true", help="Delete the saved session and exit"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.logout:
        if os.path.exists(SESSION_PATH):
            os.remove(SESSION_PATH)
            print(f"Removed '{SESSION_PATH}'. You'll be asked to log in again next run.")
        else:
            print("No saved session found.")
        return

    config = load_config()

    print(config.proxies)

    # Reuses session.pickle if present and valid, otherwise runs the
    # browser OAuth login flow and saves a new one.
    session = get_authenticated_client(config, proxies=config.proxies)
    if config.proxies:
        session.proxies = config.proxies

    fetch_json_data(session)
    bundle = load_or_train()

    anime = fetch_anime(args.id, session)
    if anime is None:
        print("[ERROR] Could not fetch anime.")
        return
    print(f"        Found: {anime['TITLE']}")

    result = predict(anime, bundle)
    print_result(result)


if __name__ == "__main__":
    main()
