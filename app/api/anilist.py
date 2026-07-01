"""
Helpers for talking to the AniList GraphQL API: fetching a single anime,
collecting the user's COMPLETED list for training, and building the
genre/tag vocabulary used by the ML layer.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Tuple

from app.api.client import RequestSession
from app.config.constants import BASE_URL, DATA_PATH, MEDIA_QUERY, TRAIN_QUERY


def fetch_anime(anime_id: int, session: RequestSession) -> Optional[Dict]:
    """Fetch a single anime's metadata by AniList ID."""
    payload = {"query": MEDIA_QUERY, "variables": {"id": anime_id}}
    try:
        resp = session.force_post(BASE_URL, payload, session.headers)
        data = resp.json()
        media = data.get("data", {}).get("Media")
        if not media:
            print(f"[WARN] No data for ID {anime_id}. Response: {data}")
            return None
        tags = [{"tag": t["name"], "value": t["rank"]} for t in media.get("tags", [])]
        return {
            "ID": media["id"],
            "TITLE": media["title"]["userPreferred"],
            "GENRES": media.get("genres", []),
            "TAGS": tags,
            "AVG_SCORE": media.get("averageScore"),
            "POPULARITY": media.get("popularity"),
            "EPISODES": media.get("episodes"),
            "FORMAT": media.get("format"),
            "STATUS": media.get("status"),
        }
    except Exception as e:
        print(f"[ERROR] fetch_anime({anime_id}): {e}")
        return None


def build_vocabulary(data: List[Dict]) -> Tuple[List[str], List[str]]:
    """Collect the full set of genres/tags seen across the training data."""
    genres_set, tags_set = set(), set()
    for anime in data:
        for g in anime.get("GENRES", []):
            genres_set.add(g.lower())
        for t in anime.get("TAGS", []):
            tags_set.add(t["tag"].lower())
    return sorted(genres_set), sorted(tags_set)


# ══════════════════════════════════════════════════════════════════════════
#  TRAINING DATA COLLECTION
# ══════════════════════════════════════════════════════════════════════════
def parse_anime(raw: dict) -> Optional[dict]:
    """Convert one AniList media entry into training-data format.

    Only entries with status == COMPLETED are kept; everything else
    returns None and is filtered out by the caller.
    """
    entry = raw.get("mediaListEntry") or {}

    if entry.get("status") != "COMPLETED":
        return None

    score = entry.get("score") or 0
    tags = [{"tag": t["name"], "value": t["rank"]} for t in (raw.get("tags") or [])]

    return {
        "ID": raw["id"],
        "TITLE": raw["title"]["userPreferred"],
        "GENRES": raw.get("genres") or [],
        "TAGS": tags,
        "MY_GIVEN_SCORE": float(score),
    }


def get_repeat(raw: dict) -> int:
    entry = raw.get("mediaListEntry") or {}
    return int(entry.get("repeat") or 0)


def fetch_json_data(session: RequestSession) -> None:
    """
    Paginate through the logged-in user's AniList list and save every
    COMPLETED entry (score + genres + tags) to DATA_PATH for training.

    Re-watched entries (repeat > 0) are duplicated in the dataset so the
    model weighs re-watched favorites more heavily.
    """
    if os.path.exists(DATA_PATH):
        return

    all_data = []
    page = 1

    print("Fetching your AniList data (COMPLETED entries only)...\n")

    while True:
        payload = {"query": TRAIN_QUERY, "variables": {"page": page}}

        print(f"  page {page}...", end=" ", flush=True)
        resp = session.force_post(BASE_URL, payload, session.headers)

        if resp is None:
            print("no response received, stopping.")
            break

        body = resp.json()

        if "errors" in body:
            for err in body["errors"]:
                print(f"\n[GraphQL Error] {err.get('message')}")
            break

        page_data = body["data"]["Page"]
        media = page_data["media"]
        has_next = page_data["pageInfo"]["hasNextPage"]

        page_completed = 0
        for raw in media:
            parsed = parse_anime(raw)
            if parsed:
                all_data.append(parsed)
                page_completed += 1
                for _ in range(get_repeat(raw)):
                    all_data.append(parsed)
                    page_completed += 1

        print(f"{page_completed}/{len(media)} completed | total: {len(all_data)}")

        if not has_next:
            print("\nAll pages fetched.")
            break

        page += 1
        time.sleep(0.6)

    if all_data:
        save(all_data, DATA_PATH)

        rated = [a for a in all_data if a["MY_GIVEN_SCORE"] > 0]
        unrated = [a for a in all_data if a["MY_GIVEN_SCORE"] == 0]
        print("\nStats:")
        print(f"   rated   : {len(rated)}")
        print(f"   unrated : {len(unrated)}")
    else:
        print("No data was retrieved. Check your authentication/permissions.")


def save(data: list, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {len(data)} completed anime entries to '{path}'.")
