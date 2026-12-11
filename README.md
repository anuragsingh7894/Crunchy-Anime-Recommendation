# Crunchy Anime Recommendation

A warm, poster-led Streamlit app that uses the content-based nearest-neighbor model built from `anime.ipynb`.

## Run locally

From this project folder, create the serialized model artifacts and start the app:

```powershell
.\anime_env\Scripts\python.exe build_artifacts.py
.\anime_env\Scripts\python.exe -m streamlit run app.py
```

The artifact builder reads `anime.csv` and writes three files into `artifacts/`:

- `anime_model.joblib` — fitted cosine nearest-neighbor model
- `anime_features.joblib` — sparse feature matrix in catalog row order
- `anime_catalog.joblib` — title and display metadata aligned to that matrix

## Deploy from GitHub

The app can rebuild missing joblib files from `anime.csv` on first startup, storing the generated files in the server's temporary directory. Make sure the GitHub branch contains `app.py`, `build_artifacts.py`, `anime.csv`, `requirements.txt`, and `.streamlit/config.toml`. Commit `static/anime-hero.png` to show the illustrated banner; if it is absent, the app displays a gradient fallback. Alternatively, commit all three files from `artifacts/` to skip the first-start build.

The app needs all three artifacts together. If `anime.csv` changes, rerun the artifact builder so the model, features, and catalog stay aligned. `ratings.csv` is not used by this notebook's content-based model.

The model uses the notebook's feature groups and weights: genre 0.75, anime type 0.15, and scaled rating / episode count / member count 0.10. The navigation includes Discover, Recommendations, and Genres. A personal watchlist is omitted because the project has no user accounts or watch-history data.

`static/anime-hero.png` is the original generated hero illustration, loaded as a local Streamlit image. Cover art is requested in one optional AniList GraphQL call for MyAnimeList IDs; recommendations still work when the service is unavailable.
