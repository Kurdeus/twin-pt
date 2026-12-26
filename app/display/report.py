"""
Pretty-printed console report for a prediction result.
"""

from __future__ import annotations

from typing import Dict

W = 65


def print_result(r: Dict) -> None:
    div = "=" * W
    thin = "-" * W

    print(f"\n{div}")
    print(f"  {r['title']}")
    print(
        f"  ID: {r['id']}   "
        f"Format: {r['format'] or '?'}   "
        f"Eps: {r['episodes'] or '?'}   "
        f"Status: {r['status'] or '?'}"
    )
    print(f"  AniList community score: {r['avg_score_site'] or '?'} / 100")
    print(thin)

    print("  GENRES  (your weighted avg score per genre)")
    print(f"  {'GENRE':<25} {'YOUR AVG':>9}  {'SEEN':>5}  SIGNAL")
    print(f"  {'-'*55}")
    for g in r["genre_details"]:
        avg_str = f"{g['avg_score']:>6.1f}/10" if g["avg_score"] is not None else "       ?"
        seen = f"{g['seen_in']:>3}x" if g["seen_in"] > 0 else "  new"
        sig = {"+": "[+] Liked", "~": "[~] Neutral", "-": "[-] Disliked"}.get(g["signal"], "")
        print(f"  {g['name']:<25} {avg_str}  {seen}   {sig}")

    print(thin)

    print("  TAGS  (sorted by relevance to this anime, top 20)")
    print(f"  {'TAG':<32} {'REL%':>4}  {'YOUR AVG':>9}  {'SEEN':>5}  NOTE")
    print(f"  {'-'*61}")
    for t in r["tags"][:20]:
        avg_str = f"{t['avg_score']:>6.1f}/10" if t["avg_score"] is not None else "       ?"
        seen = f"{t['seen_in']:>3}x" if t["seen_in"] > 0 else "  new"
        sig = {"+": "[+]", "~": "[~]", "-": "[-]"}.get(t["signal"], "")
        print(f"  {t['name']:<32} {t['value']:>3}%  {avg_str}  {seen}   {sig}")

    print(thin)

    print("  SCORE BREAKDOWN")
    print(f"    Model output            :  {r['nn_score']:>5.2f} / 10")
    print(f"    Final predicted score  :  {r['predicted_score']:>5.1f} / 10")

    print(thin)

    score = r["predicted_score"]
    mae = r["model_mae"]
    conf = r["confidence"]
    conf_label = "High" if conf >= 80 else ("Medium" if conf >= 55 else "Low")

    stars_filled = round(score / 2)
    stars = "★" * stars_filled + "☆" * (5 - stars_filled)

    print(f"\n  PREDICTED SCORE  :  {score:.1f} / 10   {stars}")
    print(
        f"  Likely range     :  {max(0.0, score - mae):.1f}  to  "
        f"{min(10.0, score + mae):.1f}  (+-{mae:.2f} model MAE)"
    )
    print(f"  Confidence       :  {conf_label} ({conf:.0f}% of tags/genres seen before)")
    print(f"\n{div}\n")


def print_ranking(ranked: list, mae: float) -> None:
    if not ranked:
        print("No unseen anime matched these filters.")
        return
    for i, (a, score) in enumerate(ranked, 1):
        site = f"{a['AVG_SCORE']}%" if a.get("AVG_SCORE") else "-"
        print(f"{i:>3}. {a['TITLE']}")
        print(f"     you: {score:.1f}/10   site: {site}   https://anilist.co/anime/{a['ID']}")
    print(f"\n{len(ranked)} unseen anime. Average model error: +-{mae:.2f}")
