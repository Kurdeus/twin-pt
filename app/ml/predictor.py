
import json
import math
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from app.config.constants import DATA_PATH, MODEL_PATH
from app.api.anilist import build_vocabulary
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    print("[ERROR] PyTorch not installed.  Run: pip install torch")
    raise SystemExit(1)



# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def anime_to_vector(
    anime: Dict,
    genre_vocab: List[str],
    tag_vocab: List[str],
) -> np.ndarray:
    """
    Feature layout:
        [0 .. G-1]      genre one-hot
        [G .. G+T-1]    tag scores (0-1)
        [G+T]           genre count / 10
        [G+T+1]         tag count / 50
    """
    G = len(genre_vocab)
    T = len(tag_vocab)
    vec = np.zeros(G + T + 2, dtype=np.float32)

    genre_lower = [g.lower() for g in anime.get("GENRES", [])]
    for i, g in enumerate(genre_vocab):
        if g in genre_lower:
            vec[i] = 1.0

    tag_map = {t["tag"].lower(): t["value"] / 100.0 for t in anime.get("TAGS", [])}
    for i, tag in enumerate(tag_vocab):
        vec[G + i] = tag_map.get(tag, 0.0)

    vec[G + T]     = len(anime.get("GENRES", [])) / 10.0
    vec[G + T + 1] = len(anime.get("TAGS", [])) / 50.0
    return vec


def build_dataset(
    data: List[Dict],
    genre_vocab: List[str],
    tag_vocab: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for anime in data:
        score = anime.get("MY_GIVEN_SCORE")
        if score is None:
            continue
        try:
            score = float(score)
        except (ValueError, TypeError):
            continue
        if not (0.0 <= score <= 10.0):
            continue
        X.append(anime_to_vector(anime, genre_vocab, tag_vocab))
        y.append(score / 10.0)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════════
#  TAG / GENRE PREFERENCE MAP  (built from training data)
# ══════════════════════════════════════════════════════════════════════════════
def build_preference_map(data: List[Dict]) -> Dict:
    """
    For every genre/tag compute weighted average of your scores.
    Weight = tag relevance (value/100). Genres are weighted 1.0.
    """
    pref: Dict[str, Dict] = defaultdict(
        lambda: {"score_sum": 0.0, "weight_sum": 0.0, "count": 0}
    )
    for anime in data:
        score = anime.get("MY_GIVEN_SCORE")
        if score is None:
            continue
        try:
            score = float(score)
        except (ValueError, TypeError):
            continue

        for g in anime.get("GENRES", []):
            k = f"genre:{g.lower()}"
            pref[k]["score_sum"]  += score
            pref[k]["weight_sum"] += 1.0
            pref[k]["count"]      += 1

        for t in anime.get("TAGS", []):
            w = t["value"] / 100.0
            k = f"tag:{t['tag'].lower()}"
            pref[k]["score_sum"]  += score * w
            pref[k]["weight_sum"] += w
            pref[k]["count"]      += 1

    result = {}
    for name, v in pref.items():
        if v["weight_sum"] > 0:
            result[name] = {
                "avg_score": round(v["score_sum"] / v["weight_sum"], 2),
                "count":     v["count"],
            }
    return result


# ══════════════════════════════════════════════════════════════════════════════
#  NEURAL NETWORK
# ══════════════════════════════════════════════════════════════════════════════
class AnimeNet(nn.Module):
    def __init__(self, input_dim: int, dropout: float = 0.3):
        super().__init__()
        self.input_bn = nn.BatchNorm1d(input_dim)
        self.enc = nn.Sequential(
            nn.Linear(input_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256),       nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
        )
        self.res1 = self._res_block(256, dropout)
        self.res2 = self._res_block(256, dropout)
        self.head = nn.Sequential(
            nn.Linear(256, 64), nn.GELU(), nn.Dropout(dropout / 2),
            nn.Linear(64, 1), nn.Sigmoid(),
        )

    @staticmethod
    def _res_block(dim: int, dropout: float) -> nn.Module:
        return nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim, dim), nn.LayerNorm(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] > 1:
            x = self.input_bn(x)
        x = self.enc(x)
        x = torch.relu(x + self.res1(x))
        x = torch.relu(x + self.res2(x))
        return self.head(x).squeeze(1)


# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING
# ══════════════════════════════════════════════════════════════════════════════
def train_model(data: List[Dict]) -> Dict:
    print(f"\n[TRAIN] Building vocabulary from {len(data)} anime ...")
    genre_vocab, tag_vocab = build_vocabulary(data)
    print(f"        Genres: {len(genre_vocab)}  |  Tags: {len(tag_vocab)}")

    X, y = build_dataset(data, genre_vocab, tag_vocab)
    print(f"[TRAIN] Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"        Scores  min={y.min()*10:.1f}  max={y.max()*10:.1f}  "
          f"mean={y.mean()*10:.2f}  std={y.std()*10:.2f}")

    n     = len(X)
    idx   = np.random.permutation(n)
    split = int(n * 0.85)
    tr, vl = idx[:split], idx[split:]
    X_tr, y_tr = torch.tensor(X[tr]), torch.tensor(y[tr])
    X_vl, y_vl = torch.tensor(X[vl]), torch.tensor(y[vl])
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model   = AnimeNet(X.shape[1]).to(device)
    opt     = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    sched   = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=50)
    loss_fn = nn.HuberLoss(delta=0.1)

    print(f"[TRAIN] Device: {device}  |  Training up to 300 epochs ...\n")
    best_val, best_wts, no_improve = math.inf, None, 0

    for epoch in range(1, 301):
        model.train()
        tr_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item()
        tr_loss /= len(loader)
        sched.step()

        model.eval()
        with torch.no_grad():
            vl_pred = model(X_vl.to(device)).cpu()
            vl_loss = loss_fn(vl_pred, y_vl).item()
            mae     = (vl_pred - y_vl).abs().mean().item() * 10

        if vl_loss < best_val:
            best_val  = vl_loss
            best_wts  = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 25 == 0 or epoch == 1:
            print(f"  Epoch {epoch:>4} | tr={tr_loss:.4f} | val={vl_loss:.4f} | MAE={mae:.3f}")

        if no_improve >= 40:
            print(f"\n  Early stop at epoch {epoch}")
            break

    model.load_state_dict(best_wts)
    model.eval()

    with torch.no_grad():
        vl_pred_np = model(X_vl.to(device)).cpu().numpy() * 10
        vl_true_np = y_vl.numpy() * 10

    mae_f  = float(np.abs(vl_pred_np - vl_true_np).mean())
    rmse_f = float(np.sqrt(((vl_pred_np - vl_true_np) ** 2).mean()))
    print(f"\n[TRAIN] val MAE={mae_f:.3f}   RMSE={rmse_f:.3f}\n")

    pref_map = build_preference_map(data)

    bundle = {
        "model_state": model.state_dict(),
        "genre_vocab": genre_vocab,
        "tag_vocab":   tag_vocab,
        "input_dim":   int(X.shape[1]),
        "mae":         mae_f,
        "rmse":        rmse_f,
        "pref_map":    pref_map,
    }
    torch.save(bundle, MODEL_PATH)
    print(f"[TRAIN] Saved -> {MODEL_PATH}\n")
    return bundle


# ══════════════════════════════════════════════════════════════════════════════
#  LOAD OR TRAIN
# ══════════════════════════════════════════════════════════════════════════════
def load_or_train() -> Dict:
    if os.path.exists(MODEL_PATH):
        print(f"[MODEL] Loading {MODEL_PATH} ...")
        bundle = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        print(f"        val MAE={bundle['mae']:.3f}  RMSE={bundle['rmse']:.3f}")
        return bundle

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Training data not found: {DATA_PATH}")
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    np.random.seed(42)
    torch.manual_seed(42)
    return train_model(data)


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
def predict(anime: Dict, bundle: Dict) -> Dict:
    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    genre_vocab = bundle["genre_vocab"]
    tag_vocab   = bundle["tag_vocab"]
    pref_map    = bundle.get("pref_map", {})

    model = AnimeNet(bundle["input_dim"]).to(device)
    model.load_state_dict(bundle["model_state"])
    model.eval()

    vec = anime_to_vector(anime, genre_vocab, tag_vocab)
    x   = torch.tensor(vec).unsqueeze(0).to(device)
    with torch.no_grad():
        nn_score = model(x).item() * 10.0

    final_score = round(max(0.0, min(10.0, nn_score)), 1)

    # ── Genre contribution from pref_map ──────────────────────────────────
    genre_details = []
    for g in anime.get("GENRES", []):
        key  = f"genre:{g.lower()}"
        info = pref_map.get(key, {})
        avg  = info.get("avg_score", None)
        cnt  = info.get("count", 0)
        genre_details.append({
            "name":      g,
            "avg_score": avg,
            "seen_in":   cnt,
            "signal":    "+" if (avg or 0) >= 7.0 else ("~" if (avg or 0) >= 5.5 else "-"),
        })
    genre_details.sort(key=lambda x: x["avg_score"] or 0, reverse=True)

    # ── Tag contribution from pref_map ────────────────────────────────────
    tag_details = []
    for t in anime.get("TAGS", []):
        key  = f"tag:{t['tag'].lower()}"
        info = pref_map.get(key, {})
        avg  = info.get("avg_score", None)
        cnt  = info.get("count", 0)
        tag_details.append({
            "name":      t["tag"],
            "value":     t["value"],
            "avg_score": avg,
            "seen_in":   cnt,
            "signal":    "+" if (avg or 0) >= 7.0 else ("~" if (avg or 0) >= 5.5 else "-"),
        })
    tag_details.sort(key=lambda x: x["value"], reverse=True)

    # ── Confidence ────────────────────────────────────────────────────────
    seen_count = sum(1 for t in tag_details if t["seen_in"] > 0)
    total_tags = max(len(tag_details), 1)
    confidence = round(min(100.0, (seen_count / total_tags) * 100 + 10), 0)

    return {
        "id":              anime.get("ID"),
        "title":           anime.get("TITLE", "Unknown"),
        "genres":          anime.get("GENRES", []),
        "tags":            tag_details,
        "genre_details":   genre_details,
        "avg_score_site":  anime.get("AVG_SCORE"),
        "episodes":        anime.get("EPISODES"),
        "format":          anime.get("FORMAT"),
        "status":          anime.get("STATUS"),
        "nn_score":        round(nn_score, 2),
        "predicted_score": final_score,
        "confidence":      confidence,
        "model_mae":       round(bundle["mae"], 3),
    }

