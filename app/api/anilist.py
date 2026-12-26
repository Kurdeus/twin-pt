"""AniList GraphQL helpers: your full list, single anime and filtered search."""
import json
import os

from app.config.constants import BASE_URL, DATA_PATH, LIST_QUERY, MEDIA_QUERY, SEARCH_QUERY, VIEWER_QUERY

FRANCHISE = {"PREQUEL", "SEQUEL", "PARENT", "SIDE_STORY"}


def _query(session, query, variables=None):
    resp = session.force_post(BASE_URL, {"query": query, "variables": variables or {}}, session.headers)
    if resp is None:
        raise RuntimeError("AniList did not respond (rate limit?). Try again in a minute.")
    body = resp.json()
    if body.get("errors"):
        raise RuntimeError(body["errors"][0].get("message"))
    return body["data"]


def parse_media(m):
    return {
        "ID": m["id"], "TITLE": m["title"]["userPreferred"], "GENRES": m.get("genres") or [],
        "TAGS": [{"tag": t["name"], "value": t["rank"]} for t in m.get("tags") or []],
        "AVG_SCORE": m.get("averageScore"), "POPULARITY": m.get("popularity"),
        "EPISODES": m.get("episodes"), "FORMAT": m.get("format"), "STATUS": m.get("status"),
        "SOURCE": m.get("source"), "YEAR": m.get("seasonYear"),
        "STUDIOS": [s["name"] for s in (m.get("studios") or {}).get("nodes", [])],
        "RELATED": [e["node"]["id"] for e in (m.get("relations") or {}).get("edges", [])
                    if e["relationType"] in FRANCHISE],
        "COVER": (m.get("coverImage") or {}).get("large"),
        "COLOR": (m.get("coverImage") or {}).get("color"),
    }


def fetch_anime(anime_id, session):
    return parse_media(_query(session, MEDIA_QUERY, {"id": anime_id})["Media"])


def fetch_json_data(session, force=False):
    """Save your whole list (every status). Refetches files made by the old format."""
    if not force and os.path.exists(DATA_PATH):
        with open(DATA_PATH, encoding="utf-8") as f:
            if all("MY_STATUS" in a for a in json.load(f)):
                return
    user = _query(session, VIEWER_QUERY)["Viewer"]["id"]
    lists = _query(session, LIST_QUERY, {"user": user})["MediaListCollection"]["lists"]
    items = {}  # custom lists repeat entries
    for entry in (e for lst in lists for e in lst["entries"]):
        items[entry["media"]["id"]] = {
            **parse_media(entry["media"]), "MY_STATUS": entry["status"],
            "MY_GIVEN_SCORE": float(entry["score"] or 0), "REPEAT": entry["repeat"] or 0}
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(list(items.values()), f, ensure_ascii=False)
    print(f"Saved {len(items)} list entries.")


def search_unseen(session, filters, count):
    """Page through search results until `count` anime you haven't watched are collected."""
    with open(DATA_PATH, encoding="utf-8") as f:
        seen = {a["ID"] for a in json.load(f) if a["MY_STATUS"] != "PLANNING"}
    found = {}
    for page in range(1, 41):
        data = _query(session, SEARCH_QUERY, {**filters, "page": page})["Page"]
        for m in data["media"]:
            if m["id"] not in seen:
                found[m["id"]] = parse_media(m)
        if len(found) >= count or not data["pageInfo"]["hasNextPage"]:
            break
    return list(found.values())[:count]
