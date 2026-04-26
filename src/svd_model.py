"""TruncatedSVD on user–item matrix for latent movie similarities."""
from __future__ import annotations

import difflib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "data" / "models"
PROCESSED = ROOT / "data" / "processed"
SVD_PATH = MODELS_DIR / "svd_matrix.pkl"


def build_svd_matrix(ratings_df: pd.DataFrame, n_components: int = 50):
    """Pivot users × movies, TruncatedSVD; movie vectors = components_.T."""
    ratings_df = ratings_df.dropna(subset=["userId", "movieId", "rating"])
    user_ids = ratings_df["userId"].unique()
    movie_ids = ratings_df["movieId"].unique()
    user_mapper = {u: i for i, u in enumerate(user_ids)}
    movie_mapper = {m: j for j, m in enumerate(movie_ids)}
    rows = ratings_df["userId"].map(user_mapper).astype(np.int32)
    cols = ratings_df["movieId"].map(movie_mapper).astype(np.int32)
    vals = ratings_df["rating"].astype(np.float32).values
    mat = sparse.csr_matrix(
        (vals, (rows.to_numpy(), cols.to_numpy())),
        shape=(len(user_mapper), len(movie_mapper)),
    )
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    svd.fit(mat)
    movie_vectors = svd.components_.T
    bundle = {
        "movie_vectors": movie_vectors,
        "svd": svd,
        "user_mapper": user_mapper,
        "movie_mapper": movie_mapper,
        "movie_ids": np.array(movie_ids, dtype=np.int64),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SVD_PATH, "wb") as f:
        pickle.dump(bundle, f)
    return movie_vectors, svd, user_mapper, movie_mapper


def _title_to_movie_id(movie_title: str, movies_df: pd.DataFrame) -> int | None:
    titles = movies_df["title"].astype(str)
    if movie_title in set(titles):
        return int(movies_df.loc[movies_df["title"] == movie_title, "movieId"].iloc[0])
    m = difflib.get_close_matches(movie_title, titles.unique().tolist(), n=1, cutoff=0.5)
    if not m:
        return None
    row = movies_df.loc[movies_df["title"] == m[0]].iloc[0]
    return int(row["movieId"])


def get_svd_recommendations(
    movie_title: str,
    svd_matrix: dict,
    movie_mapper: dict,
    movies_df: pd.DataFrame,
    n: int = 10,
) -> pd.DataFrame:
    """svd_matrix is the pickle dict (movie_vectors, movie_ids, ...)."""
    movie_vectors = svd_matrix["movie_vectors"]
    movie_ids_arr = svd_matrix["movie_ids"]
    mid = _title_to_movie_id(movie_title, movies_df)
    if mid is None or mid not in movie_mapper:
        return pd.DataFrame(columns=["title", "svd_score"])
    col = movie_mapper[mid]
    v = movie_vectors[col : col + 1]
    sims = cosine_similarity(v, movie_vectors).flatten()
    sims[col] = -1.0
    top_idx = np.argsort(sims)[::-1][:n]
    id_to_title = movies_df.set_index("movieId")["title"].to_dict()
    rows = []
    for j in top_idx:
        mid_j = int(movie_ids_arr[j])
        rows.append({"title": id_to_title.get(mid_j, str(mid_j)), "svd_score": float(sims[j])})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ratings = pd.read_parquet(PROCESSED / "ratings_filtered.parquet")
    build_svd_matrix(ratings, n_components=50)
    print("Saved:", SVD_PATH)
