"""Rule-based explanation strings for recommendations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def _genres_for_title(title: str, movies_df: pd.DataFrame) -> set[str]:
    row = movies_df.loc[movies_df["title"].astype(str) == str(title)]
    if row.empty:
        return set()
    g = row.iloc[0].get("genres_list", row.iloc[0].get("genres", []))
    if isinstance(g, list):
        return set(str(x) for x in g)
    if isinstance(g, str):
        return {x.strip() for x in g.split("|") if x.strip() and x != "(no genres listed)"}
    return set()


def _top_tfidf_overlap(
    soup_a: str,
    soup_b: str,
    vectorizer: TfidfVectorizer,
    top_k: int = 5,
) -> list[str]:
    if not str(soup_a).strip() or not str(soup_b).strip():
        return []
    va = vectorizer.transform([str(soup_a)])
    vb = vectorizer.transform([str(soup_b)])
    prod = np.asarray(va.multiply(vb).toarray()).ravel()
    names = np.array(vectorizer.get_feature_names_out())
    idx = np.argsort(prod)[::-1][: top_k * 3]
    themes = []
    for i in idx:
        if prod[i] <= 0:
            break
        w = names[i]
        if (len(w) > 2 and w.replace("_", "").isalpha()) or "_" in w:
            themes.append(w.replace("_", " "))
        if len(themes) >= top_k:
            break
    return themes


def explain_recommendation(
    movie_title: str,
    recommended_movie: str,
    movies_df: pd.DataFrame,
    tfidf_vectorizer_or_matrix: TfidfVectorizer | None,
    movie_indices: dict | None,
    sentiment_scores: dict[str, float],
) -> str:
    g_seed = _genres_for_title(movie_title, movies_df)
    g_rec = _genres_for_title(recommended_movie, movies_df)
    shared = sorted(g_seed & g_rec)
    soup_seed = ""
    soup_rec = ""
    rs = movies_df.loc[movies_df["title"].astype(str) == str(movie_title)]
    rr = movies_df.loc[movies_df["title"].astype(str) == str(recommended_movie)]
    if not rs.empty:
        soup_seed = str(rs.iloc[0].get("content_soup", "") or "")
    if not rr.empty:
        soup_rec = str(rr.iloc[0].get("content_soup", "") or "")

    _ = movie_indices  # reserved for index checks / future LIME-style hooks
    if tfidf_vectorizer_or_matrix is not None and soup_seed and soup_rec:
        themes = _top_tfidf_overlap(soup_seed, soup_rec, tfidf_vectorizer_or_matrix)
    else:
        ta = set(soup_seed.split())
        tb = set(soup_rec.split())
        themes = sorted((ta & tb) - set(shared))[:5]

    comp = sentiment_scores.get(str(recommended_movie), 0.0)
    sent_display = max(0.0, min(1.0, (comp + 1.0) / 2.0))

    parts = []
    if shared:
        parts.append(f"shares genres [{', '.join(shared)}] with [{movie_title}]")
    if themes:
        theme_str = ", ".join(themes[:5])
        parts.append(f"similar themes ({theme_str})")
    parts.append(
        f"strong positive audience tone from TMDB text (normalized sentiment: {sent_display:.2f})"
    )
    return "Recommended because: " + ", ".join(parts) + "."
