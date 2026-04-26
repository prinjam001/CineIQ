# CINEIQ

Explainable hybrid movie recommender (collaborative Surprise SVD, TF–IDF content, TruncatedSVD latent factors, VADER sentiment re-ranking) served entirely in **Streamlit**.

## Install (Windows)

1. Create and activate a venv from the `cineiq/` folder, then install **base** deps (no compiler needed):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. **Training extras** (`scikit-surprise`, `mlflow`) — on Windows, `scikit-surprise` often needs **Microsoft C++ Build Tools** ([download](https://visualstudio.microsoft.com/visual-cpp-build-tools/)), then:

```powershell
pip install -r requirements-train.txt
```

**Alternative:** `conda install -c conda-forge scikit-surprise` (then `pip install mlflow` if you want MLflow).

`python src/preprocess.py` only needs **`pip install -r requirements.txt`** (Streamlit is optional at import time for that script).

## Data layout

Place raw files under `cineiq/data/` (run all commands with **current directory = `cineiq/`**):

| Source | Paths |
|--------|--------|
| MovieLens 25M | [GroupLens ML-25M](https://grouplens.org/datasets/movielens/25m/) → `data/ml-25m/ratings.csv`, `data/ml-25m/movies.csv` |
| TMDB 5000 (Kaggle) | `data/tmdb/tmdb_5000_movies.csv` and `data/tmdb/tmdb_5000_credits.csv` **or** a single `data/tmdb/movies_metadata.csv` |
| IMDB 50K (optional EDA) | Kaggle file as `data/imdb/IMDB_Dataset.csv` (or `IMDB Dataset.csv` if you keep the space — see `notebooks/explore.ipynb`). No movie titles in that file; **sentiment** uses VADER on TMDB `overview` + `tagline` per title. |

**Avoid a double `ml-25m` folder:** CSVs must live at `data/ml-25m/ratings.csv` (not `data/ml-25m/ml-25m/ratings.csv`). If you copied the whole zip into `data/ml-25m/` you may have an inner `ml-25m` folder — either **flatten** (move files up one level and delete the inner folder) or leave it; preprocess now also checks `data/ml-25m/ml-25m/` automatically.

**Local shortcut:** copy from a sibling `Dataset/` folder:

- `../Dataset/ml-25m/*` → `data/ml-25m/` (files directly under `data/ml-25m/`, not another `ml-25m` inside it)
- `../Dataset/tmdb_5000_movies.csv` → `data/tmdb/tmdb_5000_movies.csv`
- `../Dataset/tmdb_5000_credits.csv` → `data/tmdb/tmdb_5000_credits.csv`
- Optional: `../Dataset/IMDB Dataset.csv` → `data/imdb/IMDB_Dataset.csv` (rename to remove space if you prefer)

**Environment overrides (optional):**

- `CINEIQ_ML_DIR` — directory containing `ratings.csv` and `movies.csv`
- `CINEIQ_TMDB_MOVIES` — path to TMDB movies CSV
- `CINEIQ_TMDB_CREDITS` — path to TMDB credits CSV (if using two-file layout)

## Execution order (first-time setup)

1. `python src/preprocess.py` — builds `data/processed/*.parquet` (adds `director_name` from TMDB `crew` when credits are merged).

### Why preprocess looks “stuck”

**MovieLens 25M** `ratings.csv` has on the order of **25 million rows**. The script uses **two chunked passes** and prints progress every few chunks (expect roughly **5–25+ minutes** on a typical machine).

- Optional: **`CINEIQ_RATINGS_CHUNK`** (default `1000000`) — smaller chunks = more frequent log lines.

2. `python src/collaborative.py` — writes `data/models/collab_model.pkl` (**Surprise SVD** if `scikit-surprise` is installed; otherwise a **bias fallback** stored as plain dicts so Streamlit can load it). If you still see pickle errors, delete `collab_model.pkl`, rerun this step, then **Clear cache** in Streamlit.
3. `python src/content_based.py` — writes **`tfidf_matrix.npz`** (CSR, always), **`tfidf_matrix.npy`** (dense TF-IDF when `rows × features ≤ CINEIQ_TFIDF_DENSE_NPY_MAX_ELEMENTS`, default 12M; otherwise a sentinel row pointing loaders to the `.npz`), **`movie_indices.pkl`**, **`tfidf_vectorizer.pkl`**
4. `python src/svd_model.py` — `data/models/svd_matrix.pkl`
5. `python src/sentiment.py` — `data/models/sentiment_scores.pkl`
6. `python mlflow_tracking.py` — optional MLflow (`collab_rmse` on a sample, `sentiment_coverage`, artifact log)
7. `streamlit run app.py`

## Streamlit Community Cloud

Parquet and model files are large for ML-25M; they usually **should not** be committed to Git. For Cloud, use **MovieLens 1M** (smaller), run the pipeline locally, then upload artifacts via release assets, Git LFS, or a private bucket URL documented in your fork.

`app.py` stops with a clear error if `data/processed/ratings_filtered.parquet` is missing.

## MLflow note

`mlflow_tracking.py` uses a **fixed-size sample** of ratings for `cross_validate` RMSE so a full 25M pass is not required.
