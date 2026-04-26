"""VADER sentiment on TMDB overview + tagline per movie title."""
from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "data" / "models"
PROCESSED = ROOT / "data" / "processed"
SENTIMENT_PATH = MODELS_DIR / "sentiment_scores.pkl"


def _compound_to_unit(compound: float) -> float:
    """Map VADER compound [-1, 1] to [0, 1] for blending with ensemble scores."""
    return float(max(0.0, min(1.0, (compound + 1.0) / 2.0)))


def train_sentiment_model(movies_df: pd.DataFrame) -> dict[str, float]:
    """Build title -> mean compound (raw VADER compound stored; blending uses normalized)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    analyzer = SentimentIntensityAnalyzer()
    scores: dict[str, float] = {}
    for _, row in movies_df.iterrows():
        title = str(row["title"])
        text = f"{row.get('overview', '') or ''} {row.get('tagline', '') or ''}"
        if not str(text).strip():
            scores[title] = 0.0
            continue
        comp = analyzer.polarity_scores(str(text))["compound"]
        scores[title] = float(comp)
    with open(SENTIMENT_PATH, "wb") as f:
        pickle.dump(scores, f)
    return scores


def apply_sentiment_reranking(
    recommendations_df: pd.DataFrame,
    sentiment_scores: dict[str, float],
    score_col: str = "ensemble_score",
) -> pd.DataFrame:
    if recommendations_df.empty:
        return recommendations_df
    out = recommendations_df.copy()
    raw_sent = []
    for _, r in out.iterrows():
        t = str(r.get("title", ""))
        c = sentiment_scores.get(t, 0.0)
        raw_sent.append(_compound_to_unit(c))
    out["sentiment_score"] = raw_sent
    orig = out[score_col].astype(float)
    o_min, o_max = orig.min(), orig.max()
    if o_max > o_min:
        orig_norm = (orig - o_min) / (o_max - o_min)
    else:
        orig_norm = orig * 0 + 0.5
    out["final_score"] = 0.7 * orig_norm + 0.3 * out["sentiment_score"]
    return out.sort_values("final_score", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    movies = pd.read_parquet(PROCESSED / "movies_merged.parquet")
    train_sentiment_model(movies)
    print("Saved:", SENTIMENT_PATH)
