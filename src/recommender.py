"""Hybrid ensemble + sentiment re-ranking."""
from __future__ import annotations

import difflib

import numpy as np
import pandas as pd

from .collaborative import get_collab_recommendations
from .content_based import get_content_recommendations
from .sentiment import apply_sentiment_reranking
from .svd_model import get_svd_recommendations


def _minmax(series: pd.Series) -> pd.Series:
    s = series.astype(float)
    lo, hi = s.min(), s.max()
    if hi <= lo:
        return pd.Series(0.5, index=s.index)
    return (s - lo) / (hi - lo)


def get_hybrid_recommendations(
    user_id: int | None,
    movie_title: str | None,
    collab_model,
    tfidf_matrix,
    movie_indices: dict,
    svd_bundle: dict,
    movie_mapper: dict,
    movies_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    sentiment_scores: dict[str, float],
    n: int = 10,
) -> pd.DataFrame:
    w_collab, w_content, w_svd = 0.4, 0.35, 0.25
    frames = []

    title_to_mid = movies_df.groupby("title", as_index=False)["movieId"].first().set_index("title")["movieId"].to_dict()

    if user_id is not None and collab_model is not None:
        cdf = get_collab_recommendations(int(user_id), collab_model, ratings_df, movies_df, n=max(n * 5, 50))
        if not cdf.empty:
            cdf = cdf.copy()
            cdf["collab_score"] = _minmax(cdf["predicted_rating"])
            cdf["title"] = cdf["title"].astype(str)
            frames.append(cdf[["movieId", "title", "collab_score", "predicted_rating"]])

    seed = (movie_title or "").strip()
    if seed and tfidf_matrix is not None and movie_indices:
        tdf = get_content_recommendations(seed, movies_df, tfidf_matrix, movie_indices, n=max(n * 5, 50))
        if not tdf.empty:
            tdf = tdf.copy()
            tdf["content_score"] = _minmax(tdf["similarity_score"])
            tdf["movieId"] = tdf["title"].map(lambda t: title_to_mid.get(str(t), np.nan))
            tdf = tdf.dropna(subset=["movieId"])
            tdf["movieId"] = tdf["movieId"].astype(int)
            frames.append(tdf[["movieId", "title", "content_score"]])

    if seed and svd_bundle is not None and movie_mapper is not None:
        sdf = get_svd_recommendations(seed, svd_bundle, movie_mapper, movies_df, n=max(n * 5, 50))
        if not sdf.empty:
            sdf = sdf.copy()
            sdf["svd_score"] = _minmax(sdf["svd_score"])
            sdf["movieId"] = sdf["title"].map(lambda t: title_to_mid.get(str(t), np.nan))
            sdf = sdf.dropna(subset=["movieId"])
            sdf["movieId"] = sdf["movieId"].astype(int)
            frames.append(sdf[["movieId", "title", "svd_score"]])

    if not frames:
        return pd.DataFrame(
            columns=[
                "movieId",
                "title",
                "predicted_rating",
                "ensemble_score",
                "final_score",
                "sentiment_score",
            ]
        )

    merged = frames[0]
    for f in frames[1:]:
        extra = [c for c in f.columns if c not in ("title",)]
        merged = pd.merge(merged, f[extra], on="movieId", how="outer")
    id2t = movies_df.set_index("movieId")["title"].astype(str).to_dict()
    merged["title"] = merged["movieId"].astype(int).map(lambda m: id2t.get(int(m), str(m)))

    for col in ("collab_score", "content_score", "svd_score"):
        if col in merged.columns:
            merged[col] = merged[col].fillna(0.0)
    present = []
    if "collab_score" in merged.columns:
        present.append(("collab_score", w_collab))
    if "content_score" in merged.columns:
        present.append(("content_score", w_content))
    if "svd_score" in merged.columns:
        present.append(("svd_score", w_svd))
    wsum = sum(w for _, w in present) or 1.0
    merged["ensemble_score"] = 0.0
    for col, w in present:
        merged["ensemble_score"] += merged[col] * (w / wsum)

    sources = [c for c in ["collab_score", "content_score", "svd_score"] if c in merged.columns]
    merged["source_count"] = (merged[sources] > 0).sum(axis=1) if sources else 0
    merged["ensemble_score"] = merged["ensemble_score"] + np.minimum(merged["source_count"] - 1, 2) * 0.05

    merged = merged.sort_values("ensemble_score", ascending=False).head(max(n * 3, 30))
    out = apply_sentiment_reranking(merged, sentiment_scores, score_col="ensemble_score")
    return out.head(n)


def fuzzy_resolve_movie_title(query: str, movies_df: pd.DataFrame) -> str | None:
    titles = movies_df["title"].astype(str).unique().tolist()
    if query in titles:
        return query
    m = difflib.get_close_matches(query, titles, n=1, cutoff=0.45)
    return m[0] if m else None
