"""Command-line interface: predict one anime, or rank unseen anime from an AniList search."""
from __future__ import annotations

import argparse
import os

from app.api.anilist import fetch_anime, fetch_json_data, search_unseen
from app.auth.session import get_authenticated_client
from app.config.constants import SESSION_PATH
from app.config.settings import load_config
from app.display.report import print_ranking, print_result
from app.ml.predictor import load_or_train, predict, predict_many

DEFAULT_ANIME_ID = 198113
SORTS = {"popularity": "POPULARITY_DESC", "score": "SCORE_DESC",
         "trending": "TRENDING_DESC", "newest": "START_DATE_DESC"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict your AniList scores.")
    p.add_argument("--id", type=int, default=DEFAULT_ANIME_ID, help="anime to predict")
    p.add_argument("--sync", action="store_true", help="re-download your list and retrain")
    p.add_argument("--logout", action="store_true", help="delete the saved session")
    s = p.add_argument_group("search (anime you have not watched)")
    s.add_argument("--search", action="store_true", help="rank unseen anime")
    s.add_argument("--count", type=int, default=100, help="how many, 1-500 (default: 100)")
    s.add_argument("--query", help="title text")
    s.add_argument("--genre", action="append", help="repeatable")
    s.add_argument("--tag", action="append", help="repeatable")
    s.add_argument("--year", type=int)
    s.add_argument("--season", type=str.upper, choices=["WINTER", "SPRING", "SUMMER", "FALL"])
    s.add_argument("--format", type=str.upper, choices=["TV", "MOVIE", "OVA", "ONA", "SPECIAL"])
    s.add_argument("--min-score", type=int, help="minimum AniList average (0-99)")
    s.add_argument("--sort", choices=SORTS, default="popularity", help="which anime to collect first")
    s.add_argument("--order", choices=["predicted", "source"], default="predicted", help="display order")
    args = p.parse_args(argv)
    if not 1 <= args.count <= 500:
        p.error("--count must be between 1 and 500")
    return args


def build_filters(args: argparse.Namespace) -> dict:
    """Map CLI options to GraphQL variables, omitting unset ones."""
    filters = {
        "search": args.query, "genre_in": args.genre, "tag_in": args.tag,
        "seasonYear": args.year, "season": args.season,
        "format_in": [args.format] if args.format else None,
        "averageScore_greater": None if args.min_score is None else args.min_score - 1,
        "sort": [SORTS[args.sort]],
    }
    return {k: v for k, v in filters.items() if v is not None}


def run(args: argparse.Namespace) -> None:
    config = load_config()
    session = get_authenticated_client(config, proxies=config.proxies)
    if config.proxies:
        session.proxies = config.proxies

    fetch_json_data(session, force=args.sync)
    bundle = load_or_train()

    if not args.search:
        print_result(predict(fetch_anime(args.id, session), bundle))
        return

    items = search_unseen(session, build_filters(args), args.count)
    ranked = list(zip(items, predict_many(items, bundle)))
    if args.order == "predicted":
        ranked.sort(key=lambda pair: pair[1], reverse=True)
    print_ranking(ranked, bundle["mae"])


def main() -> None:
    args = parse_args()
    if args.logout:
        if os.path.exists(SESSION_PATH):
            os.remove(SESSION_PATH)
        print("Logged out.")
        return
    try:
        run(args)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"[ERROR] {error}") from None
