"""Small-data score model: several regressors compared by cross-validation, best three blended.
Target is (your score - AniList average), so the model only learns where your taste differs."""
import json
import math
import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.svm import SVR

from app.config.constants import DATA_PATH, MODEL_PATH

CANDIDATES = {
    "ridge3": lambda: Ridge(alpha=3), "ridge10": lambda: Ridge(alpha=10),
    "ridge30": lambda: Ridge(alpha=30), "svr": lambda: SVR(C=1.0),
    "forest": lambda: RandomForestRegressor(300, min_samples_leaf=3, max_features=0.3, random_state=42, n_jobs=-1),
}


def features(a, known, default_site):
    f = {f"genre:{g}": 1.0 for g in a.get("GENRES", [])}
    f.update({f"tag:{t['tag']}": t["value"] / 100 for t in a.get("TAGS", [])})
    f.update({f"studio:{s}": 0.7 for s in a.get("STUDIOS", [])})
    for key in ("FORMAT", "SOURCE"):
        if a.get(key):
            f[f"{key}:{a[key]}"] = 0.7
    f["site"] = (a.get("AVG_SCORE") or default_site) / 20
    f["popularity"] = math.log1p(a.get("POPULARITY") or 0) / 10
    f["episodes"] = math.log1p(a.get("EPISODES") or 12) / 5
    f["year"] = ((a.get("YEAR") or 2015) - 2015) / 15
    # how you rated prequels/sequels, relative to the community
    rel = [known[i] for i in a.get("RELATED", []) if i in known and i != a.get("ID")]
    if rel:
        f["franchise"], f["has_franchise"] = float(np.mean(rel)), 1.0
    return f


def _fit(name, train, site):
    y = np.array([a["MY_GIVEN_SCORE"] - (a.get("AVG_SCORE") or site) / 10 for a in train])
    w = np.array([1 + 0.5 * min(a.get("REPEAT", 0), 2) for a in train])
    known = {a["ID"]: r for a, r in zip(train, y)}
    vec = DictVectorizer(sparse=False)
    X = vec.fit_transform([features(a, known, site) for a in train])
    offset = float(np.average(y, weights=w))
    model = CANDIDATES[name]().fit(X, y - offset, sample_weight=w)
    return model, vec, known, offset


def _apply(fitted, items, site):
    model, vec, known, offset = fitted
    X = vec.transform([features(a, known, site) for a in items])
    base = np.array([(a.get("AVG_SCORE") or site) / 10 for a in items])
    return np.clip(base + offset + model.predict(X), 0, 10)


def train_model(data):
    rated = [a for a in data if a.get("MY_GIVEN_SCORE", 0) > 0]  # 0 means "not scored"
    if len(rated) < 20:
        raise ValueError(f"Need at least 20 scored anime, found {len(rated)}.")
    site = float(np.mean([a["AVG_SCORE"] for a in rated if a.get("AVG_SCORE")] or [70]))
    y = np.array([a["MY_GIVEN_SCORE"] for a in rated])
    oof = {n: np.zeros(len(rated)) for n in CANDIDATES}
    base = np.zeros(len(rated))
    for tr, te in KFold(10, shuffle=True, random_state=42).split(rated):
        train, test = [rated[i] for i in tr], [rated[i] for i in te]
        base[te] = y[tr].mean()
        for n in CANDIDATES:
            oof[n][te] = _apply(_fit(n, train, site), test, site)
    maes = {n: float(np.abs(p - y).mean()) for n, p in oof.items()}
    best = sorted(maes, key=maes.get)[:3]
    weights = np.array([maes[n] ** -2 for n in best])
    weights /= weights.sum()
    blend = sum(w * oof[n] for w, n in zip(weights, best))
    mae = float(np.abs(blend - y).mean())
    rmse = float(np.sqrt(((blend - y) ** 2).mean()))
    print("[TRAIN] CV MAE:", {n: round(m, 3) for n, m in maes.items()})
    print(f"[TRAIN] blend {best}: MAE={mae:.3f} | always-your-mean MAE={np.abs(base - y).mean():.3f}")

    pref = {}
    for a in rated:
        for key, w in [(f"genre:{g.lower()}", 1) for g in a["GENRES"]] + \
                      [(f"tag:{t['tag'].lower()}", t["value"] / 100) for t in a["TAGS"]]:
            s = pref.setdefault(key, [0, 0, 0])
            s[0] += a["MY_GIVEN_SCORE"] * w
            s[1] += w
            s[2] += 1
    bundle = {
        "models": [_fit(n, rated, site) for n in best], "weights": weights, "site": site,
        "mae": mae, "rmse": rmse, "n": len(rated),
        "pref_map": {k: {"avg_score": s[0] / s[1], "count": s[2]} for k, s in pref.items() if s[1]},
    }
    joblib.dump(bundle, MODEL_PATH)
    return bundle


def load_or_train():
    # retrain whenever the list is newer than the model
    if os.path.exists(MODEL_PATH) and os.path.getmtime(MODEL_PATH) >= os.path.getmtime(DATA_PATH):
        return joblib.load(MODEL_PATH)
    with open(DATA_PATH, encoding="utf-8") as f:
        return train_model(json.load(f))


def predict_many(items, bundle):
    if not items:
        return []
    preds = sum(w * _apply(m, items, bundle["site"]) for w, m in zip(bundle["weights"], bundle["models"]))
    return [round(float(p), 1) for p in preds]


def predict(anime, bundle):
    pref = bundle["pref_map"]

    def detail(kind, name, **extra):
        info = pref.get(f"{kind}:{name.lower()}", {})
        avg = info.get("avg_score")
        return {"name": name, "avg_score": avg, "seen_in": info.get("count", 0),
                "signal": "+" if (avg or 0) >= 7 else "~" if (avg or 0) >= 5.5 else "-", **extra}

    genres = [detail("genre", g) for g in anime.get("GENRES", [])]
    tags = [detail("tag", t["tag"], value=t["value"]) for t in anime.get("TAGS", [])]
    seen = [d["seen_in"] >= 3 for d in genres + tags]
    score = predict_many([anime], bundle)[0]
    return {
        "id": anime["ID"], "title": anime["TITLE"], "format": anime.get("FORMAT"),
        "episodes": anime.get("EPISODES"), "status": anime.get("STATUS"),
        "avg_score_site": anime.get("AVG_SCORE"),
        "genre_details": sorted(genres, key=lambda d: d["avg_score"] or 0, reverse=True),
        "tags": sorted(tags, key=lambda d: d["value"], reverse=True),
        "nn_score": score, "predicted_score": score, "model_mae": bundle["mae"],
        "confidence": round(100 * sum(seen) / max(len(seen), 1)),
    }
