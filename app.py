"""
CINEIQ — Streamlit app. Run from `cineiq/`: streamlit run app.py
"""
from __future__ import annotations

import os
import pickle
import re
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.collaborative import load_collab_model
from src.content_based import (
    TFIDF_NPY,
    TFIDF_NPZ,
    VECTORIZER_PKL,
    MOVIE_INDICES_PKL,
    get_content_recommendations,
    load_tfidf_artifacts,
)
from src.explainer import explain_recommendation
from src.preprocess import load_movies_merged, load_ratings_filtered
from src.recommender import fuzzy_resolve_movie_title, get_hybrid_recommendations
from src.sentiment import SENTIMENT_PATH
from src.svd_model import SVD_PATH, get_svd_recommendations

PROCESSED_RATING = ROOT / "data" / "processed" / "ratings_filtered.parquet"
PROCESSED_MOVIES = ROOT / "data" / "processed" / "movies_merged.parquet"
COLLAB_PKL = ROOT / "data" / "models" / "collab_model.pkl"


if not os.path.exists(str(PROCESSED_RATING)):
    st.error(
        "Dataset not found. Run: `python src/preprocess.py` first, then train scripts "
        "and ensure `data/processed/` and `data/models/` exist (see README for Cloud deploy with ML-1M)."
    )
    st.stop()
if not os.path.exists(str(PROCESSED_MOVIES)):
    st.error("Missing `data/processed/movies_merged.parquet`. Run `python src/preprocess.py`.")
    st.stop()


@st.cache_data(show_spinner=False)
def ratings_data():
    return load_ratings_filtered()


@st.cache_data(show_spinner=False)
def movies_data():
    return load_movies_merged()


@st.cache_resource(show_spinner=False)
def collab_model_resource():
    if not COLLAB_PKL.exists():
        return None
    return load_collab_model()


@st.cache_resource(show_spinner=False)
def tfidf_resource():
    has_matrix = TFIDF_NPZ.exists() or TFIDF_NPY.exists()
    if not has_matrix or not MOVIE_INDICES_PKL.exists() or not VECTORIZER_PKL.exists():
        return None, None, None
    return load_tfidf_artifacts()


@st.cache_resource(show_spinner=False)
def svd_resource():
    if not SVD_PATH.exists():
        return None
    with open(SVD_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner=False)
def sentiment_resource():
    if not SENTIMENT_PATH.exists():
        return {}
    with open(SENTIMENT_PATH, "rb") as f:
        return pickle.load(f)


def stars_from_rating(r: float, scale_max: float = 5.0) -> str:
    x = max(0.0, min(1.0, float(r) / scale_max))
    n = int(round(x * 5))
    return "\u2605" * n + "\u2606" * (5 - n)


def _genres_list_for_title(movies_df: pd.DataFrame, title: str) -> list[str]:
    g = movies_df.loc[movies_df["title"].astype(str) == str(title), "genres_list"]
    if not g.empty and isinstance(g.iloc[0], list):
        return [str(x) for x in g.iloc[0]]
    g2 = movies_df.loc[movies_df["title"].astype(str) == str(title), "genres"]
    if not g2.empty and isinstance(g2.iloc[0], str):
        return [x.strip() for x in g2.iloc[0].split("|") if x.strip() and x != "(no genres listed)"]
    return []


def _shared_genres_str(movies_df: pd.DataFrame, seed_title: str, other_title: str) -> str:
    a = set(_genres_list_for_title(movies_df, seed_title))
    b = set(_genres_list_for_title(movies_df, other_title))
    shared = sorted(a & b)
    return ", ".join(shared[:8]) if shared else "—"


def year_from_row(row: pd.Series) -> int | None:
    rd = row.get("release_date")
    if pd.notna(rd) and str(rd).strip():
        try:
            return int(str(rd)[:4])
        except ValueError:
            pass
    t = str(row.get("title", ""))
    m = re.search(r"\((\d{4})\)\s*$", t)
    if m:
        return int(m.group(1))
    return None


def page_home(movies_df: pd.DataFrame, ratings_df: pd.DataFrame):
    st.title("CINEIQ — your explainable movie recommender")
    st.markdown(
        "CINEIQ blends **collaborative filtering** (Surprise SVD), **content similarity** (TF–IDF), "
        "and **latent factors** (TruncatedSVD), then re-ranks with **VADER** signals from TMDB text."
    )
    n_movies = movies_df["movieId"].nunique()
    n_ratings = len(ratings_df)
    genres_col = "genres_list" if "genres_list" in movies_df.columns else "genres"
    all_genres = set()
    for g in movies_df[genres_col]:
        if isinstance(g, list):
            all_genres.update(g)
        elif isinstance(g, str) and g:
            all_genres.update([x.strip() for x in g.split("|") if x.strip()])
    c1, c2, c3 = st.columns(3)
    c1.metric("Movies in catalog", f"{n_movies:,}")
    c2.metric("Ratings", f"{n_ratings:,}")
    c3.metric("Distinct genres", len(all_genres))


def page_recommendations(
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    user_id: int,
    fav: str,
    collab_model,
    X_tfidf,
    title_to_idx,
    vectorizer,
    svd_bundle,
    sentiment_scores: dict,
):
    st.header("Get Recommendations")
    seed = fuzzy_resolve_movie_title(fav.strip(), movies_df) if fav.strip() else None
    with st.spinner("Finding your movies..."):
        hybrid = get_hybrid_recommendations(
            user_id=user_id,
            movie_title=seed,
            collab_model=collab_model,
            tfidf_matrix=X_tfidf,
            movie_indices=title_to_idx,
            svd_bundle=svd_bundle,
            movie_mapper=svd_bundle["movie_mapper"] if svd_bundle else None,
            movies_df=movies_df,
            ratings_df=ratings_df,
            sentiment_scores=sentiment_scores,
            n=10,
        )
    if hybrid.empty:
        st.warning("No recommendations. Train models (see README) or adjust user / favourite movie.")
        return
    seed_display = seed or "(no seed title)"
    for _, row in hybrid.iterrows():
        title = str(row["title"])
        g = movies_df.loc[movies_df["title"] == title, "genres_list"]
        if not g.empty and isinstance(g.iloc[0], list):
            gstr = ", ".join(g.iloc[0])
        else:
            gstr = movies_df.loc[movies_df["title"] == title, "genres"].astype(str).head(1)
            gstr = gstr.iloc[0] if len(gstr) else ""
        badge = f'<span style="background:#E50914;color:white;padding:2px 8px;border-radius:4px;font-size:12px;">{gstr}</span>'
        pr = row.get("predicted_rating")
        if pr is not None and pd.notna(pr):
            pred = float(pr)
            star_line = f"Collaborative predicted rating: **{pred:.2f}**/5.0 {stars_from_rating(pred, 5.0)}"
        else:
            pred = float(row.get("final_score", 0.5)) * 5.0
            star_line = f"Hybrid re-ranked score (0–5): **{pred:.2f}**/5.0 {stars_from_rating(pred, 5.0)}"
        expl = explain_recommendation(
            seed_display,
            title,
            movies_df,
            vectorizer,
            title_to_idx,
            sentiment_scores,
        )
        sent = float(row.get("sentiment_score", 0.5))
        with st.expander(f"**{title}**"):
            st.markdown(badge, unsafe_allow_html=True)
            st.markdown(star_line)
            st.caption(expl)
            st.progress(min(1.0, max(0.0, sent)))


def page_taste(ratings_df: pd.DataFrame, movies_df: pd.DataFrame, user_id: int):
    st.header("Taste Dashboard")
    u = ratings_df[ratings_df["userId"] == user_id]
    if u.empty:
        st.warning("No ratings for this user ID.")
        return
    merged = u.merge(movies_df, on="movieId", how="left")
    high = merged[merged["rating"] >= 4]
    genres_col = "genres_list" if "genres_list" in high.columns else "genres"
    genre_counts: dict[str, int] = {}
    for g in high[genres_col]:
        if isinstance(g, list):
            for x in g:
                genre_counts[str(x)] = genre_counts.get(str(x), 0) + 1
        elif isinstance(g, str):
            for x in g.split("|"):
                x = x.strip()
                if x and x != "(no genres listed)":
                    genre_counts[x] = genre_counts.get(x, 0) + 1
    top_genres = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:12]
    if top_genres:
        cats, vals = zip(*top_genres)
        fig = go.Figure(
            data=go.Scatterpolar(
                r=list(vals) + [vals[0]],
                theta=list(cats) + [cats[0]],
                fill="toself",
                name="Highly rated (>=4)",
            )
        )
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True)),
            showlegend=False,
            title="Genre radar (high ratings)",
            paper_bgcolor="#141414",
            plot_bgcolor="#1F1F1F",
            font=dict(color="#FFFFFF"),
        )
        st.plotly_chart(fig, use_container_width=True)

    merged["decade"] = merged.apply(lambda r: (year_from_row(r) // 10) * 10 if year_from_row(r) else None, axis=1)
    dec = merged.dropna(subset=["decade"])
    if not dec.empty:
        dc = dec.groupby("decade").size().reset_index(name="count")
        fig2 = px.bar(dc, x="decade", y="count", title="Ratings by decade")
        fig2.update_layout(paper_bgcolor="#141414", plot_bgcolor="#1F1F1F", font_color="#FFFFFF")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Director / actor affinity")
    directors: dict[str, int] = {}
    for _, r in high.iterrows():
        dname = r.get("director_name", "")
        if isinstance(dname, str) and dname.strip():
            directors[dname.strip()] = directors.get(dname.strip(), 0) + 1
    if directors:
        st.markdown("**Top directors** (from highly-rated films)")
        top_d = sorted(directors.items(), key=lambda x: x[1], reverse=True)[:5]
        for name, c in top_d:
            st.markdown(f"- **{name}** — {c} films")
    else:
        st.caption("No director metadata (TMDB crew merge).")

    actors: dict[str, int] = {}
    for _, r in high.iterrows():
        cast = r.get("cast_top3", [])
        if isinstance(cast, list):
            for a in cast:
                actors[str(a)] = actors.get(str(a), 0) + 1
    if not actors:
        st.caption("No cast metadata for highly-rated titles (TMDB merge).")
    else:
        st.markdown("**Top actors**")
        top_a = sorted(actors.items(), key=lambda x: x[1], reverse=True)[:5]
        for name, c in top_a:
            st.markdown(f"- **{name}** — {c} highly-rated films")


def _content_model_status_markdown() -> str:
    """Explain which TF-IDF files exist (helps debug 'not working' vs training)."""
    lines = [
        "| File | Found |",
        "|------|-------|",
        f"| `tfidf_matrix.npz` | {TFIDF_NPZ.exists()} |",
        f"| `tfidf_matrix.npy` | {TFIDF_NPY.exists()} |",
        f"| `movie_indices.pkl` | {MOVIE_INDICES_PKL.exists()} |",
        f"| `tfidf_vectorizer.pkl` | {VECTORIZER_PKL.exists()} |",
        "",
        f"**Expected folder:** `{TFIDF_NPZ.parent}`",
    ]
    return "\n".join(lines)


def page_similar(movies_df: pd.DataFrame, X_tfidf, title_to_idx, svd_bundle, vectorizer):
    st.header("Similar Movies")
    st.caption(
        "**Working?** After training, you should see two columns of similar titles with scores. "
        "If you see a red box instead, the model files are still missing or Streamlit is using an old cache."
    )
    with st.expander("TF-IDF model file check (debug)", expanded=(X_tfidf is None)):
        st.markdown(_content_model_status_markdown())
        if X_tfidf is None:
            st.info(
                "Run in PowerShell from **`C:\\Aakash\\shiv\\cineiq`** (venv on):\n\n"
                "`python src\\content_based.py`\n\n"
                "Wait until it prints **Saved:**. Then in Streamlit: **⋮ menu → Clear cache**, refresh, try again."
            )

    q = st.text_input("Movie title", key="similar_query")
    if st.button("Find similar", key="similar_btn"):
        if not q.strip():
            st.warning("Enter a title.")
            return
        seed_t = fuzzy_resolve_movie_title(q.strip(), movies_df) or q.strip()
        if X_tfidf is None or not title_to_idx:
            st.error("**Content model not loaded** — train it first, then clear Streamlit cache.")
            st.markdown(_content_model_status_markdown())
            st.code("cd C:\\Aakash\\shiv\\cineiq\n.\\.venv\\Scripts\\Activate.ps1\npython src\\content_based.py", language="text")
            return
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Content-based matches (TF–IDF)")
            cdf = get_content_recommendations(q, movies_df, X_tfidf, title_to_idx, n=10)
            for _, r in cdf.iterrows():
                st.metric(str(r["title"]), f"{float(r['similarity_score']):.3f}")
                st.caption(f"Genres: {r.get('genres', '')}")
                st.caption(f"Shared with query: {_shared_genres_str(movies_df, seed_t, str(r['title']))}")
        with c2:
            st.subheader("Latent factor matches (TruncatedSVD)")
            if svd_bundle is None:
                st.warning("Train SVD: `python src/svd_model.py`")
            else:
                sdf = get_svd_recommendations(
                    q,
                    svd_bundle,
                    svd_bundle["movie_mapper"],
                    movies_df,
                    n=10,
                )
                for _, r in sdf.iterrows():
                    st.metric(str(r["title"]), f"{float(r['svd_score']):.3f}")
                    g = movies_df.loc[movies_df["title"] == r["title"], "genres_list"]
                    gst = ", ".join(g.iloc[0]) if not g.empty and isinstance(g.iloc[0], list) else ""
                    st.caption(f"Genres: {gst}")
                    st.caption(f"Shared with query: {_shared_genres_str(movies_df, seed_t, str(r['title']))}")


def main():
    st.set_page_config(page_title="CINEIQ", layout="wide")
    ratings_df = ratings_data()
    movies_df = movies_data()
    max_uid = int(ratings_df["userId"].max())

    if "user_id" not in st.session_state:
        st.session_state["user_id"] = 1
    if "fav_movie" not in st.session_state:
        st.session_state["fav_movie"] = ""

    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Page", ("Home", "Get Recommendations", "Taste Dashboard", "Similar Movies"))
    uid = st.sidebar.number_input("Your user ID", min_value=1, max_value=max(2, max_uid), value=min(st.session_state["user_id"], max_uid), step=1)
    st.session_state["user_id"] = int(uid)
    fav = st.sidebar.text_input("Favourite movie", value=st.session_state.get("fav_movie", ""), key="fav_movie_input")
    st.session_state["fav_movie"] = fav

    collab_model = collab_model_resource()
    X_tfidf, title_to_idx, vectorizer = tfidf_resource()
    svd_bundle = svd_resource()
    sentiment_scores = sentiment_resource()

    if page == "Home":
        page_home(movies_df, ratings_df)
    elif page == "Get Recommendations":
        page_recommendations(
            ratings_df,
            movies_df,
            st.session_state["user_id"],
            fav,
            collab_model,
            X_tfidf,
            title_to_idx,
            vectorizer,
            svd_bundle,
            sentiment_scores,
        )
    elif page == "Taste Dashboard":
        page_taste(ratings_df, movies_df, st.session_state["user_id"])
    else:
        page_similar(movies_df, X_tfidf, title_to_idx, svd_bundle, vectorizer)


if __name__ == "__main__":
    main()
