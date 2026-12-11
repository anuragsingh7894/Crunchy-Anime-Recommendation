"""Build the joblib artifacts used by the Streamlit anime recommender.

The feature engineering below follows the content-based pipeline in anime.ipynb:
genre (0.75), type (0.15), and scaled rating / episode / member metadata (0.10).
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler, normalize


ROOT = Path(__file__).resolve().parent
REQUIRED_COLUMNS = {"anime_id", "name", "genre", "type", "episodes", "rating", "members"}


def build_artifacts(input_path: Path, output_dir: Path) -> None:
    """Train the notebook's content model and save its aligned data artifacts."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Anime data file not found: {input_path}. Place anime.csv beside this script."
        )

    anime_df = pd.read_csv(input_path)
    missing_columns = REQUIRED_COLUMNS.difference(anime_df.columns)
    if missing_columns:
        raise ValueError(f"anime.csv is missing required columns: {sorted(missing_columns)}")

    anime_work = anime_df.reset_index(drop=True).copy()
    anime_work["_display_name"] = anime_work["name"].fillna("Unknown").map(
        lambda value: html.unescape(str(value))
    )

    genre_lists = (
        anime_work["genre"]
        .fillna("")
        .apply(lambda value: [item.strip() for item in value.split(",") if item.strip()])
    )
    genre_encoder = MultiLabelBinarizer()
    genre_matrix = csr_matrix(genre_encoder.fit_transform(genre_lists))

    type_matrix = csr_matrix(
        pd.get_dummies(anime_work["type"].fillna("Unknown"), dtype=float).to_numpy()
    )

    numeric_features = pd.DataFrame(
        {
            "rating": pd.to_numeric(anime_work["rating"], errors="coerce"),
            "log_episodes": np.log1p(
                pd.to_numeric(anime_work["episodes"], errors="coerce").clip(lower=0)
            ),
            "log_members": np.log1p(
                pd.to_numeric(anime_work["members"], errors="coerce").clip(lower=0)
            ),
        }
    )
    numeric_features = numeric_features.fillna(numeric_features.median()).fillna(0)
    numeric_matrix = csr_matrix(StandardScaler().fit_transform(numeric_features))

    feature_matrix = hstack(
        [
            normalize(genre_matrix) * 0.75,
            normalize(type_matrix) * 0.15,
            normalize(numeric_matrix) * 0.10,
        ],
        format="csr",
    )

    anime_model = NearestNeighbors(metric="cosine", algorithm="brute")
    anime_model.fit(feature_matrix)

    catalog = anime_work[
        ["anime_id", "_display_name", "genre", "type", "rating", "episodes", "members"]
    ].copy()
    for numeric_column in ("rating", "episodes", "members"):
        catalog[numeric_column] = pd.to_numeric(catalog[numeric_column], errors="coerce")

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_paths = {
        "model": output_dir / "anime_model.joblib",
        "features": output_dir / "anime_features.joblib",
        "catalog": output_dir / "anime_catalog.joblib",
    }
    joblib.dump(anime_model, artifact_paths["model"], compress=3)
    joblib.dump(feature_matrix, artifact_paths["features"], compress=3)
    joblib.dump(catalog, artifact_paths["catalog"], compress=3)

    print(f"Built content-based model for {len(catalog):,} anime.")
    print(f"Feature matrix shape: {feature_matrix.shape}")
    for artifact_name, artifact_path in artifact_paths.items():
        print(f"{artifact_name}: {artifact_path} ({artifact_path.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "anime.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    build_artifacts(args.input, args.output_dir)


if __name__ == "__main__":
    main()
