"""
Log CINEIQ experiment to MLflow. Run from `cineiq/` after training collaborative model.
Uses a random sample of ratings for Surprise cross_validate RMSE (full data is too heavy).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import mlflow
import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import cross_validate

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed" / "ratings_filtered.parquet"
MOVIES = ROOT / "data" / "processed" / "movies_merged.parquet"
COLLAB = ROOT / "data" / "models" / "collab_model.pkl"
SENTIMENT = ROOT / "data" / "models" / "sentiment_scores.pkl"

SAMPLE_N = 300_000
CV_FOLDS = 3


def main():
    ratings = pd.read_parquet(PROCESSED)
    movies = pd.read_parquet(MOVIES)
    if len(ratings) > SAMPLE_N:
        ratings = ratings.sample(n=SAMPLE_N, random_state=42)

    reader = Reader(rating_scale=(ratings["rating"].min(), ratings["rating"].max()))
    data = Dataset.load_from_df(ratings[["userId", "movieId", "rating"]], reader)
    svd = SVD(n_epochs=20, n_factors=100, random_state=42)
    cv = cross_validate(svd, data, measures=["rmse"], cv=CV_FOLDS, verbose=False)
    rmse_value = float(cv["test_rmse"].mean())

    sentiment_scores = {}
    if SENTIMENT.exists():
        with open(SENTIMENT, "rb") as f:
            sentiment_scores = pickle.load(f)

    coverage = len(sentiment_scores) / max(1, len(movies))

    mlflow.set_experiment("cineiq-recommender")
    with mlflow.start_run():
        mlflow.log_param("collab_weight", 0.4)
        mlflow.log_param("content_weight", 0.35)
        mlflow.log_param("svd_weight", 0.25)
        mlflow.log_param("svd_n_components", 50)
        mlflow.log_param("cv_sample_size", len(ratings))
        mlflow.log_param("cv_folds", CV_FOLDS)
        mlflow.log_metric("collab_rmse", rmse_value)
        mlflow.log_metric("sentiment_coverage", coverage)
        if COLLAB.exists():
            mlflow.log_artifact(str(COLLAB))


if __name__ == "__main__":
    main()
    print("MLflow run complete.")
