"""
Load MovieLens + TMDB, merge, build content_soup, write processed parquets.
Run from repo root `cineiq/`: python src/preprocess.py
"""
from __future__ import annotations

import ast
import difflib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from streamlit import cache_data as _st_cache_data
except ImportError:

    def _st_cache_data(**_kwargs):
        def _decorator(fn):
            return fn

        return _decorator


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "data" / "models"


def _ml_dir() -> Path:
    env = os.environ.get("CINEIQ_ML_DIR")
    if env:
        return Path(env)
    p = ROOT / "data" / "ml-25m"
    if p.is_dir() and (p / "ratings.csv").exists():
        return p
    # Common mistake: unzip/copy created data/ml-25m/ml-25m/ratings.csv
    nested = p / "ml-25m"
    if nested.is_dir() and (nested / "ratings.csv").exists():
        return nested
    alt = ROOT.parent / "Dataset" / "ml-25m"
    if alt.is_dir() and (alt / "ratings.csv").exists():
        return alt
    return p


def _tmdb_movies_path() -> Path | None:
    for key in ("CINEIQ_TMDB_MOVIES",):
        env = os.environ.get(key)
        if env and Path(env).exists():
            return Path(env)
    for name in ("movies_metadata.csv", "tmdb_5000_movies.csv"):
        p = ROOT / "data" / "tmdb" / name
        if p.exists():
            return p
        alt = ROOT.parent / "Dataset" / name
        if alt.exists():
            return alt
    return None


def _tmdb_credits_path() -> Path | None:
    env = os.environ.get("CINEIQ_TMDB_CREDITS")
    if env and Path(env).exists():
        return Path(env)
    p = ROOT / "data" / "tmdb" / "tmdb_5000_credits.csv"
    if p.exists():
        return p
    alt = ROOT.parent / "Dataset" / "tmdb_5000_credits.csv"
    if alt.exists():
        return alt
    return None


def _parse_json_list(cell: Any) -> list[dict]:
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    if isinstance(cell, list):
        return cell
    s = str(cell).strip()
    if not s or s == "nan":
        return []
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(s)
        except (SyntaxError, ValueError):
            return []


def _genre_names_from_cell(cell: Any) -> list[str]:
    items = _parse_json_list(cell)
    out = []
    for it in items:
        if isinstance(it, dict) and "name" in it:
            out.append(str(it["name"]))
    return out


def _keyword_names_from_cell(cell: Any) -> list[str]:
    return _genre_names_from_cell(cell)


def _top_cast_names(cast_cell: Any, n: int = 3) -> list[str]:
    items = _parse_json_list(cast_cell)
    if not items:
        return []
    sorted_items = sorted(
        [x for x in items if isinstance(x, dict) and "name" in x],
        key=lambda x: x.get("order", 999),
    )
    names = []
    for it in sorted_items[:n]:
        names.append(str(it["name"]))
    return names


def _director_from_crew(crew_cell: Any) -> str:
    """First credited Director name from TMDB crew JSON."""
    items = _parse_json_list(crew_cell)
    for it in items:
        if isinstance(it, dict) and str(it.get("job", "")).strip() == "Director" and it.get("name"):
            return str(it["name"]).strip()
    return ""


def _normalize_title_for_match(title: str) -> str:
    t = str(title).strip().lower()
    t = re.sub(r"\s*\(\d{4}\)\s*$", "", t)
    return t.strip()


def _parse_ml_genres(genre_str: str) -> list[str]:
    if pd.isna(genre_str) or not str(genre_str).strip():
        return []
    parts = [g.strip() for g in str(genre_str).split("|") if g.strip() and g != "(no genres listed)"]
    return parts


def _build_content_soup(
    ml_genres: list[str],
    tmdb_genres: list[str],
    cast: list[str],
    keywords: list[str],
) -> str:
    parts: list[str] = []
    for g in ml_genres + tmdb_genres:
        parts.append(str(g).lower())
    for c in cast:
        parts.append(str(c).lower().replace(" ", "_"))
    for k in keywords:
        parts.append(str(k).lower().replace(" ", "_"))
    return " ".join(parts)


def _ratings_chunksize() -> int:
    raw = os.environ.get("CINEIQ_RATINGS_CHUNK", "1000000")
    try:
        return max(100_000, int(raw))
    except ValueError:
        return 1_000_000


def _load_ratings_filtered_chunked(ratings_path: Path) -> tuple[pd.DataFrame, set[int]]:
    """
    MovieLens 25M ratings.csv is huge; a single read_csv looks 'stuck' for many minutes.
    Two passes: (1) count movieId per chunk and aggregate, (2) stream rows for keep_ids only.
    """
    chunksize = _ratings_chunksize()
    print(
        f"Ratings file: {ratings_path} (chunk size={chunksize:,}). "
        "Pass 1/2: counting ratings per movieId — this can take 5–20+ minutes on ML-25M.",
        flush=True,
    )
    counts: Counter[int] = Counter()
    pass1 = 0
    rows_p1 = 0
    for chunk in pd.read_csv(ratings_path, usecols=["movieId"], chunksize=chunksize):
        pass1 += 1
        rows_p1 += len(chunk)
        counts.update(chunk["movieId"].value_counts().to_dict())
        if pass1 % 5 == 0 or len(chunk) < chunksize:
            print(f"  pass 1: chunk {pass1}, {rows_p1:,} rows read", flush=True)

    keep_ids = {int(mid) for mid, c in counts.items() if c >= 50}
    print(f"Pass 1 done. Movies with >=50 ratings: {len(keep_ids):,}", flush=True)

    print("Pass 2/2: writing filtered rating rows (again chunked)...", flush=True)
    parts: list[pd.DataFrame] = []
    pass2 = 0
    rows_p2 = 0
    for chunk in pd.read_csv(ratings_path, chunksize=chunksize):
        pass2 += 1
        rows_p2 += len(chunk)
        sub = chunk.loc[chunk["movieId"].isin(keep_ids)]
        if not sub.empty:
            parts.append(sub)
        if pass2 % 5 == 0 or len(chunk) < chunksize:
            n_kept = sum(len(p) for p in parts)
            print(f"  pass 2: chunk {pass2}, {rows_p2:,} rows read, kept: {n_kept:,}", flush=True)

    ratings = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["userId", "movieId", "rating"])
    print(f"Pass 2 done. Filtered ratings rows: {len(ratings):,}", flush=True)
    return ratings, keep_ids


def run_preprocess() -> tuple[pd.DataFrame, pd.DataFrame]:
    ml_dir = _ml_dir()
    ratings_path = ml_dir / "ratings.csv"
    movies_path = ml_dir / "movies.csv"
    if not ratings_path.exists() or not movies_path.exists():
        raise FileNotFoundError(
            f"MovieLens CSVs not found under {ml_dir}. Set CINEIQ_ML_DIR or copy data to data/ml-25m/."
        )

    ratings, keep_ids = _load_ratings_filtered_chunked(ratings_path)

    movies = pd.read_csv(movies_path)
    movies = movies[movies["movieId"].isin(keep_ids)].copy()
    movies["genres_list"] = movies["genres"].map(_parse_ml_genres)

    tmdb_movies = _tmdb_movies_path()
    if tmdb_movies is None:
        raise FileNotFoundError(
            "TMDB movies CSV not found. Place tmdb_5000_movies.csv or movies_metadata.csv under data/tmdb/."
        )

    tmdb_df = pd.read_csv(tmdb_movies)
    credits_path = _tmdb_credits_path()

    if "movies_metadata.csv" in tmdb_movies.name or "imdb_id" in tmdb_df.columns:
        tmdb_df = tmdb_df.rename(columns=lambda c: c.strip())
        if "title" not in tmdb_df.columns and "original_title" in tmdb_df.columns:
            tmdb_df["title"] = tmdb_df["original_title"]
        cast_col = "cast" if "cast" in tmdb_df.columns else None
    else:
        if credits_path and credits_path.exists():
            credits = pd.read_csv(credits_path)
            if "movie_id" in credits.columns:
                credits = credits.rename(columns={"movie_id": "id"})
            id_col = "id" if "id" in tmdb_df.columns else tmdb_df.columns[0]
            tmdb_df = tmdb_df.merge(credits, on="id", how="left", suffixes=("", "_cred"))
            if "title_cred" in tmdb_df.columns:
                tmdb_df["title"] = tmdb_df["title"].fillna(tmdb_df["title_cred"])
                tmdb_df = tmdb_df.drop(columns=["title_cred"], errors="ignore")
            if "cast_cred" in tmdb_df.columns and "cast" in tmdb_df.columns:
                tmdb_df["cast"] = tmdb_df["cast"].fillna(tmdb_df["cast_cred"])
                tmdb_df = tmdb_df.drop(columns=["cast_cred"], errors="ignore")
            elif "cast_cred" in tmdb_df.columns:
                tmdb_df["cast"] = tmdb_df["cast_cred"]
                tmdb_df = tmdb_df.drop(columns=["cast_cred"], errors="ignore")
            if "crew_cred" in tmdb_df.columns and "crew" in tmdb_df.columns:
                tmdb_df["crew"] = tmdb_df["crew"].fillna(tmdb_df["crew_cred"])
                tmdb_df = tmdb_df.drop(columns=["crew_cred"], errors="ignore")
            elif "crew_cred" in tmdb_df.columns:
                tmdb_df["crew"] = tmdb_df["crew_cred"]
                tmdb_df = tmdb_df.drop(columns=["crew_cred"], errors="ignore")
        cast_col = "cast" if "cast" in tmdb_df.columns else None

    crew_col = "crew" if "crew" in tmdb_df.columns else None

    tmdb_df["tmdb_title"] = tmdb_df["title"].astype(str)
    tmdb_df["norm_key"] = tmdb_df["tmdb_title"].map(_normalize_title_for_match)

    genre_col = "genres" if "genres" in tmdb_df.columns else None
    kw_col = "keywords" if "keywords" in tmdb_df.columns else None
    overview_col = "overview" if "overview" in tmdb_df.columns else None
    tagline_col = "tagline" if "tagline" in tmdb_df.columns else None
    vote_col = "vote_average" if "vote_average" in tmdb_df.columns else None
    date_col = "release_date" if "release_date" in tmdb_df.columns else None

    if genre_col:
        tmdb_df["tmdb_genres_list"] = tmdb_df[genre_col].map(_genre_names_from_cell)
    else:
        tmdb_df["tmdb_genres_list"] = [[] for _ in range(len(tmdb_df))]
    if kw_col:
        tmdb_df["keywords_list"] = tmdb_df[kw_col].map(_keyword_names_from_cell)
    else:
        tmdb_df["keywords_list"] = [[] for _ in range(len(tmdb_df))]
    if cast_col:
        tmdb_df["cast_top3"] = tmdb_df[cast_col].map(lambda c: _top_cast_names(c, 3))
    else:
        tmdb_df["cast_top3"] = [[] for _ in range(len(tmdb_df))]
    if crew_col:
        tmdb_df["director_name"] = tmdb_df[crew_col].map(_director_from_crew)
    else:
        tmdb_df["director_name"] = ""

    tmdb_df["overview"] = tmdb_df[overview_col] if overview_col else ""
    tmdb_df["tagline"] = tmdb_df[tagline_col] if tagline_col else ""
    tmdb_df["vote_average"] = tmdb_df[vote_col] if vote_col else pd.NA
    tmdb_df["release_date"] = tmdb_df[date_col] if date_col else pd.NA

    norm_to_row: dict[str, pd.Series] = {}
    for _, row in tmdb_df.iterrows():
        nk = row["norm_key"]
        if nk and nk not in norm_to_row:
            norm_to_row[nk] = row

    all_norm_titles = list(norm_to_row.keys())

    def match_tmdb_row(ml_title: str) -> pd.Series | None:
        norm = _normalize_title_for_match(ml_title)
        if norm in norm_to_row:
            return norm_to_row[norm]
        matches = difflib.get_close_matches(norm, all_norm_titles, n=1, cutoff=0.6)
        if matches:
            return norm_to_row[matches[0]]
        return None

    tmdb_overview: list[str] = []
    tmdb_tagline: list[str] = []
    tmdb_vote: list[float] = []
    tmdb_release: list[Any] = []
    tmdb_genres_merged: list[list[str]] = []
    tmdb_keywords_merged: list[list[str]] = []
    tmdb_cast_merged: list[list[str]] = []
    tmdb_director: list[str] = []

    for _, m in movies.iterrows():
        row = match_tmdb_row(m["title"])
        if row is None:
            tmdb_overview.append("")
            tmdb_tagline.append("")
            tmdb_vote.append(float("nan"))
            tmdb_release.append(pd.NA)
            tmdb_genres_merged.append([])
            tmdb_keywords_merged.append([])
            tmdb_cast_merged.append([])
            tmdb_director.append("")
        else:
            tmdb_overview.append(str(row.get("overview", "") or ""))
            tmdb_tagline.append(str(row.get("tagline", "") or ""))
            va = row.get("vote_average")
            tmdb_vote.append(float(va) if pd.notna(va) else float("nan"))
            tmdb_release.append(row.get("release_date", pd.NA))
            tmdb_genres_merged.append(list(row.get("tmdb_genres_list", []) or []))
            tmdb_keywords_merged.append(list(row.get("keywords_list", []) or []))
            tmdb_cast_merged.append(list(row.get("cast_top3", []) or []))
            tmdb_director.append(str(row.get("director_name", "") or ""))

    movies["overview"] = tmdb_overview
    movies["tagline"] = tmdb_tagline
    movies["vote_average"] = tmdb_vote
    movies["release_date"] = tmdb_release
    movies["tmdb_genres_list"] = tmdb_genres_merged
    movies["keywords_list"] = tmdb_keywords_merged
    movies["cast_top3"] = tmdb_cast_merged
    movies["director_name"] = tmdb_director

    soups = []
    for _, m in movies.iterrows():
        soups.append(
            _build_content_soup(
                m["genres_list"],
                m["tmdb_genres_list"],
                m["cast_top3"],
                m["keywords_list"],
            )
        )
    movies["content_soup"] = soups

    PROCESSED.mkdir(parents=True, exist_ok=True)
    ratings.to_parquet(PROCESSED / "ratings_filtered.parquet", index=False)
    movies.to_parquet(PROCESSED / "movies_merged.parquet", index=False)
    return ratings, movies


@_st_cache_data(show_spinner=False)
def load_ratings_filtered() -> pd.DataFrame:
    path = PROCESSED / "ratings_filtered.parquet"
    return pd.read_parquet(path)


@_st_cache_data(show_spinner=False)
def load_movies_merged() -> pd.DataFrame:
    path = PROCESSED / "movies_merged.parquet"
    return pd.read_parquet(path)


if __name__ == "__main__":
    r, m = run_preprocess()
    print("ratings_filtered rows:", len(r))
    print("movies_merged rows:", len(m))
    print("Wrote:", PROCESSED / "ratings_filtered.parquet")
    print("Wrote:", PROCESSED / "movies_merged.parquet")
