# Spotify Music Recommendation System Using Machine Learning

An educational, content-based music recommendation project inspired by the methodology in the supplied academic report.

## Project overview

The program recommends songs similar to a song entered by the user. It uses the song's genre and available numerical audio features, prepares the data, and compares tracks using cosine similarity.

**Important:** This is an independent educational implementation. It is not an official Spotify product, does not access Spotify accounts, and does not reproduce Spotify's proprietary recommendation algorithm.

## Techniques used

- Data cleaning and preprocessing
- Missing-value imputation
- Exploratory Data Analysis (EDA)
- Numerical feature scaling with `StandardScaler`
- Genre encoding with `OneHotEncoder`
- t-SNE visualization
- Content-based filtering
- Cosine similarity

## Technology stack

- Python 3.9+
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Repository structure

```text
spotify-music-recommendation-ml/
├── dataset/
│   └── sample_spotify_tracks.csv
├── outputs/
├── music_recommendation.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup

1. Clone or download this repository.
2. Open a terminal in the project folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the project

Run with the included sample dataset:

```bash
python music_recommendation.py
```

Enter a song title when prompted.

You can also provide a song directly:

```bash
python music_recommendation.py --song "Shape of You" --top 5
```

To use your own dataset:

```bash
python music_recommendation.py --data dataset/your_music_dataset.csv --song "Your Song"
```

To skip chart generation:

```bash
python music_recommendation.py --song "Shape of You" --skip-plots
```

## Dataset format

The CSV must contain a song-title column named `track_name` (or `song`, `song_name`, `name`, or `track`). A `track_genre` column is recommended. Numerical audio features are used when available.

Common feature columns include:

- `danceability`
- `energy`
- `loudness`
- `speechiness`
- `acousticness`
- `instrumentalness`
- `liveness`
- `valence`
- `tempo`
- `duration_ms`
- `popularity`

The included CSV is a small illustrative sample so the program can be tested immediately. Replace it with a suitable, properly licensed dataset for meaningful recommendations. Do not upload private or restricted datasets.

## Outputs

The program creates charts and a recommendation file in `outputs/`:

- `genre_distribution.png`
- `feature_correlation.png` (when enough numeric features exist)
- `tsne_visualization.png`
- `recommendations.csv`

## How recommendation works

1. Clean track names and genre values, remove duplicate track/genre rows.
2. Fill missing numeric values with the median.
3. Standardize numerical features.
4. One-hot encode genres.
5. Combine the processed features into a feature matrix.
6. Calculate pairwise cosine similarity.
7. Return the most similar tracks, excluding the input track.

## Academic project context

This implementation follows the methods described in the project report:

**Implementation of Music Recommendation System in Spotify Using Machine Learning**

Interdisciplinary Project — Department of Computer Science and Engineering, Sathyabama Institute of Science and Technology.

## Author

Surya D
