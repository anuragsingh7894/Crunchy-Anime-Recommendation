"""Anime discovery app backed by the content model from anime.ipynb."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any

import joblib
import pandas as pd
import requests
import streamlit as st


ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
HERO_IMAGE_PATH = ROOT / "static" / "anime-hero.png"
ANILIST_GRAPHQL_URL = "https://graphql.anilist.co"

st.set_page_config(
    page_title="Sakura anime finder",
    page_icon=":material/auto_awesome:",
    layout="wide",
)


@st.cache_resource(show_spinner="Preparing anime recommendations…")
def load_recommender() -> tuple[Any, Any, pd.DataFrame]:
    """Load model artifacts once per Streamlit server process."""
    def artifact_paths(directory: Path) -> dict[str, Path]:
        return {
            "model": directory / "anime_model.joblib",
            "features": directory / "anime_features.joblib",
            "catalog": directory / "anime_catalog.joblib",
        }

    paths = artifact_paths(ARTIFACTS_DIR)
    if not all(path.is_file() for path in paths.values()):
        data_path = ROOT / "anime.csv"
        if not data_path.is_file():
            raise FileNotFoundError(
                "The model files are missing and anime.csv is not in the GitHub app folder. "
                "Commit anime.csv beside app.py, or commit all three files from artifacts/."
            )

        data_stat = data_path.stat()
        runtime_dir = (
            Path(tempfile.gettempdir())
            / f"anime-recommendation-artifacts-{data_stat.st_size}-{data_stat.st_mtime_ns}"
        )
        paths = artifact_paths(runtime_dir)
        if not all(path.is_file() for path in paths.values()):
            try:
                from build_artifacts import build_artifacts

                build_artifacts(data_path, runtime_dir)
            except Exception as error:
                raise RuntimeError(
                    "The recommender files are missing, and the model could not be built "
                    "from anime.csv. Check that build_artifacts.py and the packages in "
                    "requirements.txt are included in the GitHub repository."
                ) from error

    model = joblib.load(paths["model"])
    features = joblib.load(paths["features"])
    catalog = joblib.load(paths["catalog"])
    if features.shape[0] != len(catalog) or model.n_samples_fit_ != len(catalog):
        raise ValueError(
            "The model, feature matrix, and catalog do not align. "
            "Regenerate them together with `python build_artifacts.py`."
        )
    return model, features, catalog


@st.cache_data(ttl="12h", max_entries=128, show_spinner=False)
def get_cover_urls(mal_ids: tuple[int, ...]) -> dict[int, str]:
    """Fetch poster URLs in one optional AniList GraphQL request."""
    if not mal_ids:
        return {}

    query = """
    query ($ids: [Int], $perPage: Int) {
      Page(page: 1, perPage: $perPage) {
        media(idMal_in: $ids, type: ANIME) {
          idMal
          coverImage { large }
        }
      }
    }
    """
    response = requests.post(
        ANILIST_GRAPHQL_URL,
        json={"query": query, "variables": {"ids": list(mal_ids), "perPage": len(mal_ids)}},
        timeout=(3, 8),
        headers={"User-Agent": "SakuraAnimeFinder/1.0"},
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("errors"):
        raise ValueError("AniList could not return cover art for this set of titles.")

    media = payload.get("data", {}).get("Page", {}).get("media", [])
    return {
        int(item["idMal"]): item["coverImage"]["large"]
        for item in media
        if item.get("idMal") and item.get("coverImage", {}).get("large")
    }


def recommend(
    title: str,
    model: Any,
    features: Any,
    catalog: pd.DataFrame,
    recommendation_count: int,
    anime_type: str,
    selected_genres: list[str],
    minimum_rating: float,
) -> tuple[pd.DataFrame, str | None]:
    """Return nearest model neighbors after applying optional metadata filters."""
    matches = catalog["_display_name"].str.strip().str.casefold().eq(title.strip().casefold())
    seed_indices = matches[matches].index
    if len(seed_indices) == 0:
        return pd.DataFrame(), "The selected title is no longer in the loaded catalog."

    seed_index = int(seed_indices[0])
    distances, indices = model.kneighbors(
        features.getrow(seed_index), n_neighbors=len(catalog)
    )

    results: list[dict[str, Any]] = []
    seed_id = catalog.iloc[seed_index]["anime_id"]
    for distance, index in zip(distances[0], indices[0]):
        candidate = catalog.iloc[int(index)]
        if int(index) == seed_index or candidate["anime_id"] == seed_id:
            continue

        candidate_type = candidate["type"]
        if anime_type != "Any format" and candidate_type != anime_type:
            continue

        candidate_genres = {
            genre.strip()
            for genre in str(candidate["genre"] if pd.notna(candidate["genre"]) else "").split(",")
            if genre.strip()
        }
        if selected_genres and not set(selected_genres).issubset(candidate_genres):
            continue

        rating = pd.to_numeric(candidate["rating"], errors="coerce")
        if pd.notna(rating) and float(rating) < minimum_rating:
            continue
        if pd.isna(rating) and minimum_rating > 0:
            continue

        results.append(
            {
                "anime_id": int(candidate["anime_id"]),
                "name": candidate["_display_name"],
                "genre": candidate["genre"],
                "type": candidate["type"],
                "rating": candidate["rating"],
                "episodes": candidate["episodes"],
                "members": candidate["members"],
                "similarity": max(0.0, float(1 - distance)),
            }
        )
        if len(results) >= recommendation_count:
            break

    return pd.DataFrame(results), None


def format_number(value: Any) -> str:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return "Unknown"
    return f"{int(number):,}"


def render_anime_cards(
    anime_rows: pd.DataFrame,
    *,
    key_prefix: str,
    show_similarity: bool = False,
) -> None:
    """Render a responsive gallery of catalog or recommendation cards."""
    if anime_rows.empty:
        st.info("There are no titles to show for this selection.")
        return

    cover_urls: dict[int, str] = {}
    mal_ids = tuple(int(value) for value in anime_rows["anime_id"].tolist())
    try:
        cover_urls = get_cover_urls(mal_ids)
    except (requests.RequestException, ValueError, KeyError, TypeError):
        st.caption("Cover art is temporarily unavailable; anime details are still shown.")

    with st.grid("auto", min_column_width=220, gap="medium"):
        for row in anime_rows.to_dict(orient="records"):
            title_value = row.get("name", row.get("_display_name", "Unknown anime"))
            title = (
                str(title_value)
                if pd.notna(title_value) and str(title_value).strip()
                else "Unknown anime"
            )
            with st.container(
                border=True,
                height="stretch",
                key=f"{key_prefix}_{int(row['anime_id'])}",
            ):
                cover_url = cover_urls.get(int(row["anime_id"]))
                if cover_url:
                    st.image(
                        cover_url,
                        alt=f"Cover art for {title}",
                        width="stretch",
                    )
                else:
                    st.caption(":material/auto_awesome: Cover art unavailable")

                st.markdown(f"**{title}**")
                genre_text = row.get("genre")
                st.caption(
                    str(genre_text) if pd.notna(genre_text) else "Genre not listed"
                )

                rating_value = pd.to_numeric(row.get("rating"), errors="coerce")
                rating_text = (
                    "Not rated"
                    if pd.isna(rating_value)
                    else f"★ {float(rating_value):.1f}"
                )
                member_text = format_number(row.get("members"))
                st.caption(f"{rating_text}  ·  {member_text} members")

                if show_similarity:
                    similarity = float(row.get("similarity", 0.0))
                    st.badge(f"{similarity:.0%} similar", color="orange")


try:
    recommender, feature_matrix, anime_catalog = load_recommender()
except (FileNotFoundError, ValueError, OSError) as error:
    st.error(str(error), icon=":material/error:")
    st.stop()

if "active_section" not in st.session_state:
    st.session_state["active_section"] = "Discover"

st.html(
    """
    <style>
      .st-key-top_nav {
        border-bottom: 1px solid #e7ded5;
        padding-bottom: 0.45rem;
        margin-bottom: 1.25rem;
      }
      .st-key-hero {
        padding: 14px;
        border: 1px solid #e8ded4;
        border-radius: 16px;
        background-color: #fffdfb;
      }
      .st-key-hero h1 {
        max-width: 470px;
        color: #282522;
        font-size: clamp(2.1rem, 4vw, 3.1rem);
        line-height: 1.08;
        margin-bottom: 0.4rem;
      }
      .st-key-hero p {
        max-width: 480px;
        color: #615c56;
        font-size: 1.05rem;
      }
      .st-key-hero button {
        border-radius: 9px;
      }
      .st-key-hero img {
        border-radius: 12px;
      }
      .st-key-hero-art-fallback {
        min-height: 220px;
        border: 1px solid #eadfd5;
        border-radius: 12px;
        background: linear-gradient(135deg, #f9e5d6 0%, #e2edf5 55%, #f7e2ec 100%);
        display: flex;
        flex-direction: column;
        justify-content: center;
        text-align: center;
      }
    </style>
    """
)


def open_recommendations() -> None:
    st.session_state["active_section"] = "Recommendations"


with st.container(key="top_nav"):
    brand_col, nav_col = st.columns([2.2, 3.8], vertical_alignment="center")
    with brand_col:
        st.subheader("Crunchy Anime Recommendation", anchor=False)
    with nav_col:
        active_section = st.segmented_control(
            "Site sections",
            options=["Discover", "Recommendations", "Genres"],
            default="Discover",
            key="active_section",
            label_visibility="collapsed",
            width="stretch",
        )


available_types = sorted(anime_catalog["type"].dropna().astype(str).unique().tolist())
all_genres = sorted(
    {
        genre.strip()
        for value in anime_catalog["genre"].dropna().astype(str)
        for genre in value.split(",")
        if genre.strip()
    }
)
popular_genres = (
    anime_catalog["genre"]
    .dropna()
    .astype(str)
    .str.split(",")
    .explode()
    .str.strip()
    .value_counts()
    .head(5)
    .index.tolist()
)
title_options = (
    anime_catalog.sort_values("members", ascending=False)["_display_name"]
    .drop_duplicates()
    .tolist()
)


def render_recommendation_section() -> None:
    st.header("Because you watched", icon=":material/movie:")
    st.caption("Choose a title and find its closest matches in the catalog.")

    with st.container(border=True):
        with st.form("recommendation_form", border=False):
            selected_title = st.selectbox(
                "Search and select an anime title",
                options=title_options,
                index=None,
                placeholder="Type a title to see matching anime",
                help="Start typing in this list to filter titles by name.",
            )
            type_col, rating_col = st.columns(2, vertical_alignment="bottom")
            with type_col:
                anime_type = st.selectbox(
                    "Anime format", ["Any format", *available_types]
                )
            with rating_col:
                minimum_rating = st.slider(
                    "Minimum catalog rating",
                    min_value=0.0,
                    max_value=9.0,
                    value=0.0,
                    step=0.5,
                )
            selected_genres = st.multiselect(
                "Require all of these genres",
                options=all_genres,
                help="A recommendation must contain every genre you select.",
            )
            recommendation_count = st.slider(
                "Number of recommendations", min_value=4, max_value=12, value=8
            )
            submitted = st.form_submit_button(
                "Get recommendations",
                type="primary",
                icon=":material/auto_awesome:",
                width="content",
            )

    if submitted:
        if selected_title is None:
            st.warning("Choose an anime title first.", icon=":material/info:")
        else:
            recommendations, error_message = recommend(
                selected_title,
                recommender,
                feature_matrix,
                anime_catalog,
                recommendation_count,
                anime_type,
                selected_genres,
                minimum_rating,
            )
            st.session_state["anime_seed_title"] = selected_title
            st.session_state["anime_recommendations"] = recommendations
            st.session_state["anime_recommendation_error"] = error_message

    if "anime_recommendations" not in st.session_state:
        return

    seed_title = st.session_state.get("anime_seed_title", "your selected anime")
    result_df = st.session_state["anime_recommendations"]
    error_message = st.session_state.get("anime_recommendation_error")
    st.subheader(f"Similar to {seed_title}", anchor=False)

    if error_message:
        st.error(error_message, icon=":material/error:")
    elif result_df.empty:
        st.warning(
            "No similar titles matched those filters. Try removing a genre, lowering the "
            "minimum rating, or choosing any format.",
            icon=":material/filter_alt:",
        )
    else:
        render_anime_cards(
            result_df,
            key_prefix="recommendation",
            show_similarity=True,
        )
        st.caption(
            "Similarity scores compare catalog metadata; they are not personalized ratings "
            "or probabilities."
        )


if active_section == "Discover":
    with st.container(key="hero"):
        hero_text_col, hero_art_col = st.columns(
            [1.0, 1.25], vertical_alignment="center"
        )
        with hero_text_col:
            st.markdown("# Find your next favorite")
            st.write("Discover anime similar to the stories you already love.")
            st.button(
                "Get recommendations",
                type="primary",
                icon=":material/arrow_forward:",
                on_click=open_recommendations,
            )
        with hero_art_col:
            if HERO_IMAGE_PATH.is_file():
                st.image(
                    HERO_IMAGE_PATH,
                    alt="Anime traveler looking over a bright lakeside town and mountains",
                    width="stretch",
                )
            else:
                with st.container(key="hero-art-fallback"):
                    st.markdown(":material/auto_awesome:", text_alignment="center")
                    st.markdown("### A new favorite awaits", text_alignment="center")
                    st.caption(
                        "Discover your next story, adventure, or favorite character.",
                        text_alignment="center",
                    )

    st.space("medium")
    picks_heading, genre_filter_col = st.columns([1.2, 3.8], vertical_alignment="center")
    with picks_heading:
        st.header("Fan favorites", icon=":material/local_fire_department:")
    with genre_filter_col:
        selected_popular_genre = st.pills(
            "Filter popular anime by genre",
            options=["All genres", *popular_genres],
            selection_mode="single",
            default="All genres",
            key="popular_genre_filter",
            label_visibility="collapsed",
            wrap=True,
        )

    popular_rows = anime_catalog.sort_values("members", ascending=False)
    if selected_popular_genre and selected_popular_genre != "All genres":
        popular_rows = popular_rows[
            popular_rows["genre"].fillna("").str.contains(
                selected_popular_genre, case=False, regex=False
            )
        ]
    popular_rows = popular_rows.drop_duplicates("anime_id").head(4)
    render_anime_cards(popular_rows, key_prefix="popular")

    st.space("large")
    render_recommendation_section()

elif active_section == "Recommendations":
    st.title("Recommendations", icon=":material/auto_awesome:")
    st.caption("The notebook model compares genre, format, rating, episode count, and popularity.")
    render_recommendation_section()

else:
    st.title("Explore by genre", icon=":material/category:")
    st.caption("Browse popular titles from the genres available in the catalog.")
    selected_browse_genre = st.selectbox("Choose a genre", options=all_genres)
    genre_rows = anime_catalog[
        anime_catalog["genre"].fillna("").str.contains(
            selected_browse_genre, case=False, regex=False
        )
    ].sort_values("members", ascending=False)
    render_anime_cards(genre_rows.drop_duplicates("anime_id").head(8), key_prefix="genre")

st.caption("Crunchy Anime Recommendation · Built from the anime.ipynb content model")
