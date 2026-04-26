"""TF-IDF content similarity (plan: vectorizer + indices + tfidf_matrix.npy / sparse npz)."""
from __future__ import annotations

import difflib
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "data" / "models"
PROCESSED = ROOT / "data" / "processed"
TFIDF_NPZ = MODELS_DIR / "tfidf_matrix.npz"
TFIDF_NPY = MODELS_DIR / "tfidf_matrix.npy"
MOVIE_INDICES_PKL = MODELS_DIR / "movie_indices.pkl"
VECTORIZER_PKL = MODELS_DIR / "tfidf_vectorizer.pkl"

# Dense .npy only when small enough (full n×n cosine matrix is infeasible at ML-25M scale).
_DENSE_NPY_MAX_ELEMENTS = int(os.environ.get("CINEIQ_TFIDF_DENSE_NPY_MAX_ELEMENTS", str(12_000_000)))
_SENTINEL_SPARSE = np.array([-1, -1, -1], dtype=np.int64)


def _title_to_index(movies_df: pd.DataFrame) -> dict[str, int]:
    titles = movies_df["title"].astype(str).tolist()
    d: dict[str, int] = {}
    for i, t in enumerate(titles):
        if t not in d:
            d[t] = i
    return d


def _movie_id_to_index(movies_df: pd.DataFrame) -> dict[int, int]:
    out: dict[int, int] = {}
    for i, mid in enumerate(movies_df["movieId"].tolist()):
        m = int(mid)
        if m not in out:
            out[m] = i
    return out


def build_tfidf_matrix(movies_df: pd.DataFrame):
    """
    Fit TF-IDF on content_soup; compute row-wise similarities on demand (full cosine matrix too large).
    Saves:
      - tfidf_matrix.npz (CSR sparse, always)
      - tfidf_matrix.npy (dense TF-IDF if n_rows*n_features small, else sentinel [-1,-1,-1] → use npz)
      - movie_indices.pkl (title_to_idx, movieId_to_idx, titles)
      - tfidf_vectorizer.pkl
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = movies_df.reset_index(drop=True)
    soups = df["content_soup"].fillna("").astype(str)
    n_docs = max(1, len(df))
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        min_df=max(1, min(2, max(1, n_docs // 5000))),
    )
    X = vectorizer.fit_transform(soups)
    X_csr = X.tocsr()
    sparse.save_npz(TFIDF_NPZ, X_csr)

    elems = X_csr.shape[0] * X_csr.shape[1]
    if elems <= _DENSE_NPY_MAX_ELEMENTS:
        np.save(TFIDF_NPY, X_csr.toarray().astype(np.float32))
    else:
        np.save(TFIDF_NPY, _SENTINEL_SPARSE)

    title_to_idx = _title_to_index(df)
    movie_id_to_idx = _movie_id_to_index(df)
    with open(MOVIE_INDICES_PKL, "wb") as f:
        pickle.dump(
            {
                "title_to_idx": title_to_idx,
                "movieId_to_idx": movie_id_to_idx,
                "titles": df["title"].astype(str).tolist(),
            },
            f,
        )
    with open(VECTORIZER_PKL, "wb") as f:
        pickle.dump(vectorizer, f)
    return X_csr, title_to_idx


def _resolve_title(movie_title: str, title_to_idx: dict[str, int], all_titles: list[str]) -> str | None:
    if movie_title in title_to_idx:
        return movie_title
    close = difflib.get_close_matches(movie_title, list(title_to_idx.keys()), n=1, cutoff=0.5)
    if close:
        return close[0]
    close2 = difflib.get_close_matches(movie_title, all_titles, n=1, cutoff=0.5)
    return close2[0] if close2 else None


def get_content_recommendations(
    movie_title: str,
    movies_df: pd.DataFrame,
    tfidf_matrix: sparse.csr_matrix | np.ndarray,
    movie_indices: dict[str, int],
    n: int = 10,
) -> pd.DataFrame:
    """movie_indices: title -> row index (aligned with movies_df row order used at train time)."""
    all_titles = movies_df["title"].astype(str).tolist()
    resolved = _resolve_title(movie_title, movie_indices, all_titles)
    if resolved is None or resolved not in movie_indices:
        return pd.DataFrame(columns=["title", "similarity_score", "genres"])
    idx = movie_indices[resolved]
    if sparse.issparse(tfidf_matrix):
        row = tfidf_matrix[idx : idx + 1]
        sims = cosine_similarity(row, tfidf_matrix).flatten()
    else:
        mat = np.asarray(tfidf_matrix, dtype=np.float32)
        row = mat[idx : idx + 1]
        sims = cosine_similarity(row, mat).flatten()
    sims[idx] = -1.0
    top_idx = np.argsort(sims)[::-1][:n]
    rows = []
    genres_col = "genres_list" if "genres_list" in movies_df.columns else "genres"
    for j in top_idx:
        g = movies_df.iloc[j][genres_col]
        if isinstance(g, list):
            gstr = ", ".join(g)
        else:
            gstr = str(g)
        rows.append(
            {
                "title": movies_df.iloc[j]["title"],
                "similarity_score": float(sims[j]),
                "genres": gstr,
            }
        )
    return pd.DataFrame(rows)


def load_tfidf_artifacts():
    """Load TF-IDF matrix from .npy (dense) or sentinel + .npz (CSR)."""
    if not TFIDF_NPY.exists() and TFIDF_NPZ.exists():
        X = sparse.load_npz(TFIDF_NPZ)
    elif TFIDF_NPY.exists():
        stub = np.load(TFIDF_NPY, allow_pickle=False)
        if stub.shape == (3,) and np.array_equal(stub, _SENTINEL_SPARSE):
            X = sparse.load_npz(TFIDF_NPZ)
        elif stub.ndim == 2:
            X = sparse.csr_matrix(np.asarray(stub, dtype=np.float32))
        elif TFIDF_NPZ.exists():
            X = sparse.load_npz(TFIDF_NPZ)
        else:
            raise FileNotFoundError("Missing tfidf_matrix.npz")
    else:
        raise FileNotFoundError("Missing tfidf_matrix.npy / tfidf_matrix.npz")

    with open(MOVIE_INDICES_PKL, "rb") as f:
        bundle = pickle.load(f)
    title_to_idx = bundle["title_to_idx"]
    with open(VECTORIZER_PKL, "rb") as f:
        vectorizer = pickle.load(f)
    return X, title_to_idx, vectorizer


if __name__ == "__main__":
    movies = pd.read_parquet(PROCESSED / "movies_merged.parquet")
    X, idx = build_tfidf_matrix(movies)
    print("TF-IDF shape:", X.shape)
    print("Saved:", TFIDF_NPY, TFIDF_NPZ, MOVIE_INDICES_PKL, VECTORIZER_PKL)
