"""
Spotify-inspired Music Recommendation System
---------------------------------------------
Content-based recommendations using song genres, numerical audio features,
feature scaling, t-SNE visualization, and cosine similarity.

Expected CSV columns:
  Required: track_name
  Optional: track_genre
  Optional numeric audio features, e.g. danceability, energy, loudness,
            speechiness, acousticness, instrumentalness, liveness,
            valence, tempo, duration_ms, popularity

This is an educational implementation based on the supplied project report.
It does not connect to Spotify or use Spotify's private recommendation system.
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_DATA = Path("dataset/sample_spotify_tracks.csv")
OUTPUT_DIR = Path("outputs")

PREFERRED_NUMERIC_FEATURES = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_ms",
    "popularity"
]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load a CSV file and perform basic column validation."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            "Place your music CSV in the dataset folder or pass --data PATH."
        )

    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    if "track_name" not in df.columns:
        possible = [c for c in df.columns if c in ("song", "song_name", "name", "track")]
        if possible:
            df = df.rename(columns={possible[0]: "track_name"})
        else:
            raise ValueError(
                "The CSV must contain a track_name column (or song/name column)."
            )

    if "track_genre" not in df.columns:
        df["track_genre"] = "unknown"

    df["track_name"] = df["track_name"].astype(str).str.strip()
    df["track_genre"] = df["track_genre"].fillna("unknown").astype(str).str.strip()
    df = df[df["track_name"].ne("")].copy()
    df = df.drop_duplicates(subset=["track_name", "track_genre"]).reset_index(drop=True)

    numeric = [c for c in PREFERRED_NUMERIC_FEATURES if c in df.columns]
    # Also allow other numeric audio columns supplied in a user's dataset.
    numeric += [
        c for c in df.select_dtypes(include=np.number).columns
        if c not in numeric and c not in ("track_id",)
    ]
    if not numeric:
        raise ValueError(
            "No numeric audio features were found. Include features such as "
            "danceability, energy, valence, tempo, or popularity."
        )

    return df


def prepare_features(df: pd.DataFrame):
    """Impute missing values, scale numeric features, and encode genres."""
    numeric_cols = [c for c in PREFERRED_NUMERIC_FEATURES if c in df.columns]
    numeric_cols += [
        c for c in df.select_dtypes(include=np.number).columns
        if c not in numeric_cols and c not in ("track_id",)
    ]
    numeric_cols = list(dict.fromkeys(numeric_cols))

    transformers = [
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_cols)
    ]

    if "track_genre" in df.columns:
        transformers.append((
            "genre",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]),
            ["track_genre"]
        ))

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    matrix = preprocessor.fit_transform(df)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return matrix, numeric_cols, preprocessor


def create_eda_outputs(df: pd.DataFrame, numeric_cols: list):
    """Save basic exploratory data analysis charts."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    plt.figure(figsize=(10, 5))
    df["track_genre"].value_counts().head(15).sort_values().plot(kind="barh")
    plt.title("Top 15 Genres in the Dataset")
    plt.xlabel("Number of tracks")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "genre_distribution.png", dpi=160)
    plt.close()

    corr_cols = numeric_cols[:12]
    if len(corr_cols) >= 2:
        plt.figure(figsize=(10, 8))
        sns.heatmap(df[corr_cols].corr(), cmap="coolwarm", center=0)
        plt.title("Audio Feature Correlation")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "feature_correlation.png", dpi=160)
        plt.close()


def create_tsne_plot(feature_matrix: np.ndarray):
    """Create a 2D t-SNE visualization when there are enough tracks."""
    n_samples = feature_matrix.shape[0]
    if n_samples < 4:
        print("Skipping t-SNE: at least 4 tracks are needed.")
        return

    perplexity = min(30, max(2, (n_samples - 1) // 3))
    reducer = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=42
    )
    points = reducer.fit_transform(feature_matrix)
    plt.figure(figsize=(9, 6))
    plt.scatter(points[:, 0], points[:, 1], s=24, alpha=0.75)
    plt.title("t-SNE Visualization of Music Features")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "tsne_visualization.png", dpi=160)
    plt.close()


class MusicRecommender:
    """Content-based song recommender using cosine similarity."""

    def __init__(self, dataframe: pd.DataFrame, feature_matrix: np.ndarray):
        self.df = dataframe.reset_index(drop=True)
        self.similarity = cosine_similarity(feature_matrix)

    def recommend(self, song_name: str, top_n: int = 5) -> pd.DataFrame:
        matches = self.df[
            self.df["track_name"].str.casefold() == song_name.strip().casefold()
        ]
        if matches.empty:
            close = self.df[
                self.df["track_name"].str.contains(song_name, case=False, na=False)
            ]
            if close.empty:
                raise ValueError(f"Song '{song_name}' was not found in the dataset.")
            song_index = int(close.index[0])
            print(f"Exact match not found. Using: {self.df.loc[song_index, 'track_name']}")
        else:
            song_index = int(matches.index[0])

        scores = list(enumerate(self.similarity[song_index]))
        scores = sorted(scores, key=lambda item: item[1], reverse=True)
        scores = [(i, score) for i, score in scores if i != song_index][:top_n]

        result = self.df.iloc[[i for i, _ in scores]].copy()
        result["similarity_score"] = [round(float(score), 4) for _, score in scores]
        display_cols = ["track_name", "track_genre"]
        if "artists" in result.columns:
            display_cols.insert(1, "artists")
        display_cols.append("similarity_score")
        return result[display_cols]


def main():
    parser = argparse.ArgumentParser(
        description="Recommend similar songs using content-based filtering."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="Path to a Spotify-style CSV dataset.")
    parser.add_argument("--song", type=str,
                        help="Song title to use as the recommendation input.")
    parser.add_argument("--top", type=int, default=5,
                        help="Number of recommendations (default: 5).")
    parser.add_argument("--skip-plots", action="store_true",
                        help="Skip EDA and t-SNE chart generation.")
    args = parser.parse_args()

    try:
        df = load_dataset(args.data)
        print(f"\nLoaded {len(df)} tracks.")
        print("Dataset preview:")
        print(df.head())

        feature_matrix, numeric_cols, _ = prepare_features(df)
        print(f"\nPreprocessing complete. Numeric features: {', '.join(numeric_cols)}")

        if not args.skip_plots:
            create_eda_outputs(df, numeric_cols)
            create_tsne_plot(feature_matrix)
            print(f"Charts saved in: {OUTPUT_DIR.resolve()}")

        recommender = MusicRecommender(df, feature_matrix)
        song = args.song
        if not song:
            song = input("\nEnter a song name: ").strip()
        if not song:
            print("No song entered. Exiting.")
            return

        recommendations = recommender.recommend(song, max(1, args.top))
        print("\nRecommended songs:")
        print(recommendations.to_string(index=False))

        OUTPUT_DIR.mkdir(exist_ok=True)
        output_file = OUTPUT_DIR / "recommendations.csv"
        recommendations.to_csv(output_file, index=False)
        print(f"\nRecommendations saved to: {output_file.resolve()}")

    except (FileNotFoundError, ValueError) as error:
        print(f"\nError: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
