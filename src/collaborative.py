"""Collaborative filtering: Surprise SVD when available, else bias fallback (Windows-friendly)."""
from __future__ import annotations

import pickle
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "data" / "models"
PROCESSED = ROOT / "data" / "processed"
COLLAB_PATH = MODELS_DIR / "collab_model.pkl"

try:
    from surprise import Dataset, Reader, SVD

    _HAS_SURPRISE = True
except ImportError:
    Dataset = Reader = SVD = None  # type: ignore
    _HAS_SURPRISE = False


class BiasCollaborativeModel:
    """
    Lightweight fallback when scikit-surprise cannot be installed (e.g. Windows without MSVC).
    Predicted rating ≈ movie_mean + shrink * (user_mean - global_mean), clipped to rating scale.
    """

    def __init__(
        self,
        movie_mean: dict[int, float],
        user_mean: dict[int, float],
        global_mean: float,
        r_min: float,
        r_max: float,
        shrink: float = 0.35,
    ):
        self.movie_mean = movie_mean
        self.user_mean = user_mean
        self.global_mean = global_mean
        self.r_min = r_min
        self.r_max = r_max
        self.shrink = shrink
        self._cineiq_backend = "bias_fallback"

    def predict(self, uid, iid, r_ui=None):
        mm = self.movie_mean.get(int(iid), self.global_mean)
        um = self.user_mean.get(int(uid), self.global_mean)
        est = mm + self.shrink * (um - self.global_mean)
        est = max(self.r_min, min(self.r_max, float(est)))
        return SimpleNamespace(est=est)


def _bias_model_from_bundle(data: dict) -> BiasCollaborativeModel:
    mm = {int(k): float(v) for k, v in data["movie_mean"].items()}
    um = {int(k): float(v) for k, v in data["user_mean"].items()}
    return BiasCollaborativeModel(
        mm,
        um,
        float(data["global_mean"]),
        float(data["r_min"]),
        float(data["r_max"]),
        float(data.get("shrink", 0.35)),
    )


def train_collaborative(ratings_df: pd.DataFrame):
    """Train Surprise SVD, or bias fallback, and save to data/models/collab_model.pkl."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    rmin = float(ratings_df["rating"].min())
    rmax = float(ratings_df["rating"].max())

    if _HAS_SURPRISE:
        reader = Reader(rating_scale=(rmin, rmax))
        data = Dataset.load_from_df(ratings_df[["userId", "movieId", "rating"]], reader)
        trainset = data.build_full_trainset()
        model = SVD(n_epochs=20, n_factors=100, random_state=42)
        model.fit(trainset)
        bundle = {"backend": "surprise", "model": model}
    else:
        g = float(ratings_df["rating"].mean())
        mm = ratings_df.groupby("movieId")["rating"].mean()
        um = ratings_df.groupby("userId")["rating"].mean()
        movie_mean = {int(k): float(v) for k, v in mm.items()}
        user_mean = {int(k): float(v) for k, v in um.items()}
        model = BiasCollaborativeModel(movie_mean, user_mean, g, rmin, rmax)
        # Store only plain dicts (no custom class in pickle) so Streamlit can load from app.py.
        bundle = {
            "backend": "bias_fallback",
            "movie_mean": movie_mean,
            "user_mean": user_mean,
            "global_mean": g,
            "r_min": rmin,
            "r_max": rmax,
            "shrink": 0.35,
        }

    with open(COLLAB_PATH, "wb") as f:
        pickle.dump(bundle, f)
    return model


def get_collab_recommendations(
    user_id: int,
    model,
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    n: int = 10,
) -> pd.DataFrame:
    """Top-n unrated movies from merged catalog only."""
    catalog_ids = set(movies_df["movieId"].unique())
    rated = set(ratings_df.loc[ratings_df["userId"] == user_id, "movieId"])
    candidates = [mid for mid in catalog_ids if mid not in rated]
    preds = []
    for mid in candidates:
        p = model.predict(user_id, mid)
        preds.append((mid, p.est))
    preds.sort(key=lambda x: x[1], reverse=True)
    top = preds[:n]
    id_to_title = movies_df.set_index("movieId")["title"].to_dict()
    rows = [{"movieId": mid, "title": id_to_title.get(mid, str(mid)), "predicted_rating": est} for mid, est in top]
    return pd.DataFrame(rows)


def load_collab_model():
    with open(COLLAB_PATH, "rb") as f:
        bundle = pickle.load(f)

    if isinstance(bundle, dict) and bundle.get("backend") == "bias_fallback" and "movie_mean" in bundle:
        return _bias_model_from_bundle(bundle)

    if isinstance(bundle, dict) and "model" in bundle:
        return bundle["model"]

    return bundle


def load_collab_bundle():
    """Return {backend, model} for inspection; model is always a live object with .predict."""
    with open(COLLAB_PATH, "rb") as f:
        raw = pickle.load(f)

    if isinstance(raw, dict) and raw.get("backend") == "bias_fallback" and "movie_mean" in raw:
        m = _bias_model_from_bundle(raw)
        return {"backend": "bias_fallback", "model": m}

    if isinstance(raw, dict) and "model" in raw:
        return raw

    return {"backend": "surprise", "model": raw}


if __name__ == "__main__":
    ratings = pd.read_parquet(PROCESSED / "ratings_filtered.parquet")
    train_collaborative(ratings)
    if _HAS_SURPRISE:
        print("Saved (Surprise SVD):", COLLAB_PATH)
    else:
        print(
            "Saved (bias fallback — no scikit-surprise). "
            "Install MSVC Build Tools + `pip install scikit-surprise` for full SVD.",
            COLLAB_PATH,
        )
