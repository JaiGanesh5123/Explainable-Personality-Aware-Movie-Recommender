import os
import pickle
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# A4.1 — PROPER CANDIDATE GENERATION
# ============================================================

print("=" * 80)
print("A4.1 — PROPER CANDIDATE GENERATION")
print("=" * 80)


# ============================================================
# 1. PATHS
# ============================================================

MOVIES_PATH = "dataset/clean_movies.csv"
RATINGS_PATH = "dataset/clean_ratings.csv"
PERSONALITY_PATH = (
    "dataset/personality/personality-isf2018/personality-data.csv"
)

PERSONALITY_MODEL_PATH = (
    "models/final_personality_genome_model.pkl"
)

PCA_FEATURES_PATH = (
    "models/movie_genome_pca_features.csv"
)

OUTPUT_PATH = (
    "models/a4_candidate_generation_demo.csv"
)


# ============================================================
# 2. SETTINGS
# ============================================================

DEMO_MOVIELENS_USER = 1

# Separate Personality-2018 profile.
# This is NOT the same identity as MovieLens User 1.
DEMO_PERSONALITY_USER = None

CONTENT_CANDIDATES = 100
CF_CANDIDATES = 100
FINAL_CANDIDATES = 150


# ============================================================
# 3. LOAD DATA
# ============================================================

print("\n[1] Loading datasets...")
print("-" * 80)

movies = pd.read_csv(
    MOVIES_PATH
)

ratings = pd.read_csv(
    RATINGS_PATH
)

personality = pd.read_csv(
    PERSONALITY_PATH
)

movies.columns = movies.columns.str.strip()
ratings.columns = ratings.columns.str.strip()
personality.columns = personality.columns.str.strip()

print(f"Movies                    : {len(movies):,}")
print(f"Ratings                   : {len(ratings):,}")
print(f"Personality profiles      : {len(personality):,}")


# ============================================================
# 4. LOAD PERSONALITY MODEL
# ============================================================

print("\n[2] Loading final personality model...")
print("-" * 80)

with open(
    PERSONALITY_MODEL_PATH,
    "rb"
) as f:

    personality_package = pickle.load(f)

personality_model = (
    personality_package["model"]
)

personality_feature_columns = (
    personality_package["feature_columns"]
)

trait_columns = (
    personality_package["trait_columns"]
)

pca_columns = (
    personality_package["pca_columns"]
)

print("Personality model loaded.")
print(f"Big Five features          : {len(trait_columns)}")
print(f"Genome PCA features        : {len(pca_columns)}")


# ============================================================
# 5. LOAD PCA FEATURES
# ============================================================

print("\n[3] Loading movie Genome-PCA features...")
print("-" * 80)

movie_pca = pd.read_csv(
    PCA_FEATURES_PATH
)

movie_pca.columns = (
    movie_pca.columns.str.strip()
)

movie_pca["movie_id"] = pd.to_numeric(
    movie_pca["movie_id"],
    errors="coerce"
)

movie_pca = movie_pca.dropna(
    subset=["movie_id"]
).copy()

movie_pca["movie_id"] = (
    movie_pca["movie_id"].astype(int)
)

pca_lookup = movie_pca.set_index(
    "movie_id"
)

print(
    f"PCA movie features        : "
    f"{len(movie_pca):,}"
)


# ============================================================
# 6. PREPARE MOVIES
# ============================================================

print("\n[4] Preparing movie representation...")
print("-" * 80)

movies["movieId"] = pd.to_numeric(
    movies["movieId"],
    errors="coerce"
)

movies = movies.dropna(
    subset=["movieId"]
).copy()

movies["movieId"] = (
    movies["movieId"].astype(int)
)

movies["genres"] = (
    movies["genres"]
    .fillna("")
    .replace("(no genres listed)", "")
)

movies["genre_text"] = (
    movies["genres"]
    .str.replace("|", " ", regex=False)
)


# ============================================================
# 7. CONTENT REPRESENTATION
# ============================================================

vectorizer = TfidfVectorizer(
    lowercase=True,
    token_pattern=r"(?u)\b[\w-]+\b"
)

tfidf_matrix = vectorizer.fit_transform(
    movies["genre_text"]
)

movie_id_to_index = {
    int(movie_id): index
    for index, movie_id in enumerate(
        movies["movieId"]
    )
}

index_to_movie_id = {
    index: int(movie_id)
    for index, movie_id in enumerate(
        movies["movieId"]
    )
}

print(
    f"TF-IDF matrix             : "
    f"{tfidf_matrix.shape[0]:,} × "
    f"{tfidf_matrix.shape[1]:,}"
)


# ============================================================
# 8. LOAD SVD MODEL
# ============================================================

print("\n[5] Loading collaborative filtering model...")
print("-" * 80)

cf_model_path = "models/collaborative_svd.pkl"

if not os.path.exists(cf_model_path):
    raise FileNotFoundError(
        f"Missing: {cf_model_path}"
    )

with open(
    cf_model_path,
    "rb"
) as f:

    cf_model = pickle.load(f)

print("SVD model loaded.")


# ============================================================
# 9. USER HISTORY
# ============================================================

user_ratings = ratings[
    ratings["userId"] == DEMO_MOVIELENS_USER
].copy()

rated_movies = set(
    user_ratings["movieId"]
)

print("\n[6] User history")
print("-" * 80)

print(
    f"MovieLens User            : "
    f"{DEMO_MOVIELENS_USER}"
)

print(
    f"Rated movies              : "
    f"{len(rated_movies):,}"
)


# ============================================================
# 10. ELIGIBLE MOVIES
# ============================================================

eligible_movies = [
    int(movie_id)
    for movie_id in movies["movieId"]
    if int(movie_id) not in rated_movies
]

print(
    f"Eligible unseen movies    : "
    f"{len(eligible_movies):,}"
)


# ============================================================
# 11. CONTENT CANDIDATES
# ============================================================

print("\n[7] Generating content candidates...")
print("-" * 80)

liked_movies = user_ratings[
    user_ratings["rating"] >= 4.0
]["movieId"].tolist()

liked_indices = [
    movie_id_to_index[movie_id]
    for movie_id in liked_movies
    if movie_id in movie_id_to_index
]

eligible_indices = [
    movie_id_to_index[movie_id]
    for movie_id in eligible_movies
    if movie_id in movie_id_to_index
]

if liked_indices:

    # Convert np.matrix to ndarray.
    user_profile = np.asarray(
        tfidf_matrix[
            liked_indices
        ].mean(axis=0)
    )

    content_similarities = (
        cosine_similarity(
            user_profile,
            tfidf_matrix[
                eligible_indices
            ]
        ).flatten()
    )

    content_result = pd.DataFrame({
        "movieId": [
            index_to_movie_id[index]
            for index in eligible_indices
        ],
        "content_raw": content_similarities
    })

    content_result = (
        content_result
        .sort_values(
            "content_raw",
            ascending=False
        )
        .head(CONTENT_CANDIDATES)
        .reset_index(drop=True)
    )

else:

    content_result = pd.DataFrame(
        columns=[
            "movieId",
            "content_raw"
        ]
    )

print(
    f"Content candidates        : "
    f"{len(content_result):,}"
)


# ============================================================
# 12. COLLABORATIVE CANDIDATES
# ============================================================

print("\n[8] Generating collaborative candidates...")
print("-" * 80)

cf_predictions = []

for movie_id in eligible_movies:

    try:

        prediction = cf_model.predict(
            DEMO_MOVIELENS_USER,
            movie_id
        )

        estimated_rating = float(
            prediction.est
        )

        cf_predictions.append(
            [
                movie_id,
                estimated_rating
            ]
        )

    except Exception:
        continue


cf_result = pd.DataFrame(
    cf_predictions,
    columns=[
        "movieId",
        "cf_raw"
    ]
)

cf_result = (
    cf_result
    .sort_values(
        "cf_raw",
        ascending=False
    )
    .head(CF_CANDIDATES)
    .reset_index(drop=True)
)

print(
    f"CF candidates             : "
    f"{len(cf_result):,}"
)


# ============================================================
# 13. UNION OF CANDIDATES
# ============================================================

print("\n[9] Creating candidate union...")
print("-" * 80)

content_ids = set(
    content_result["movieId"]
)

cf_ids = set(
    cf_result["movieId"]
)

candidate_ids = list(
    content_ids.union(cf_ids)
)

print(
    f"Unique candidate movies   : "
    f"{len(candidate_ids):,}"
)


# ============================================================
# 14. MERGE BEHAVIORAL SCORES
# ============================================================

candidate_df = pd.DataFrame({
    "movieId": candidate_ids
})

candidate_df = candidate_df.merge(
    content_result,
    on="movieId",
    how="left"
)

candidate_df = candidate_df.merge(
    cf_result,
    on="movieId",
    how="left"
)

candidate_df["content_raw"] = (
    candidate_df["content_raw"]
    .fillna(0.0)
)

candidate_df["cf_raw"] = (
    candidate_df["cf_raw"]
    .fillna(0.0)
)


# ============================================================
# 15. NORMALIZE BEHAVIORAL SCORES
# ============================================================

def minmax(series):

    minimum = series.min()
    maximum = series.max()

    if maximum > minimum:

        return (
            series - minimum
        ) / (
            maximum - minimum
        )

    return pd.Series(
        0.5,
        index=series.index
    )


candidate_df["content_score"] = minmax(
    candidate_df["content_raw"]
)

candidate_df["cf_score"] = minmax(
    candidate_df["cf_raw"]
)

candidate_df["hybrid_score"] = (
    0.50 * candidate_df["content_score"]
    +
    0.50 * candidate_df["cf_score"]
)


# ============================================================
# 16. PERSONALITY SCORE
# ============================================================

print("\n[10] Calculating personality scores...")
print("-" * 80)

if DEMO_PERSONALITY_USER is None:

    DEMO_PERSONALITY_USER = str(
        personality["userid"].iloc[0]
    )

profile = personality[
    personality["userid"].astype(str)
    == str(DEMO_PERSONALITY_USER)
]

if len(profile) == 0:

    raise ValueError(
        "Selected Personality-2018 profile was not found."
    )

profile = profile.iloc[0]

profile_values = [
    float(profile[trait])
    for trait in trait_columns
]

personality_rows = []
valid_personality_movies = []

for movie_id in candidate_ids:

    if movie_id not in pca_lookup.index:
        continue

    row = profile_values.copy()

    row.extend(
        pca_lookup.loc[
            movie_id,
            pca_columns
        ]
        .astype(float)
        .tolist()
    )

    personality_rows.append(row)
    valid_personality_movies.append(movie_id)


personality_X = pd.DataFrame(
    personality_rows,
    columns=personality_feature_columns
)

personality_predictions = (
    personality_model.predict(
        personality_X
    )
)

personality_result = pd.DataFrame({
    "movieId": valid_personality_movies,
    "personality_raw": personality_predictions
})

personality_result["personality_score"] = (
    minmax(
        personality_result["personality_raw"]
    )
)

candidate_df = candidate_df.merge(
    personality_result[
        [
            "movieId",
            "personality_raw",
            "personality_score"
        ]
    ],
    on="movieId",
    how="left"
)

candidate_df["personality_score"] = (
    candidate_df["personality_score"]
    .fillna(0.5)
)

print(
    f"Personality-scored movies : "
    f"{candidate_df['personality_score'].notna().sum():,}"
)


# ============================================================
# 17. INITIAL FINAL SCORE
# ============================================================

candidate_df["final_score"] = (
    0.70 * candidate_df["hybrid_score"]
    +
    0.30 * candidate_df["personality_score"]
)


# ============================================================
# 18. ADD MOVIE INFORMATION
# ============================================================

candidate_df = candidate_df.merge(
    movies[
        [
            "movieId",
            "title",
            "genres"
        ]
    ],
    on="movieId",
    how="left"
)

candidate_df = (
    candidate_df
    .sort_values(
        "final_score",
        ascending=False
    )
    .head(FINAL_CANDIDATES)
    .reset_index(drop=True)
)


# ============================================================
# 19. DISPLAY CANDIDATES
# ============================================================

print("\n[11] Final candidate pool")
print("-" * 80)

display_columns = [
    "movieId",
    "title",
    "genres",
    "content_score",
    "cf_score",
    "hybrid_score",
    "personality_score",
    "final_score"
]

print(
    candidate_df[
        display_columns
    ].head(20).to_string(
        index=False
    )
)


# ============================================================
# 20. SAVE CANDIDATE POOL
# ============================================================

candidate_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n[12] Candidate pool saved")
print("-" * 80)

print(
    f"Saved                    : "
    f"{OUTPUT_PATH}"
)

print(
    f"Final candidate count    : "
    f"{len(candidate_df):,}"
)


# ============================================================
# 21. FINAL STATUS
# ============================================================

print("\n" + "=" * 80)
print("A4.1 COMPLETED")
print("=" * 80)

print("""
Candidate generation is now based on:

    MovieLens User History
            |
            +--> Content-Based Top Candidates
            |
            +--> Collaborative Filtering Top Candidates
            |
            +-----------+
                        |
                        v
                 Candidate Union
                        |
                        v
              Personality Scoring
                        |
                        v
                 Final Ranking

The previous arbitrary "first 500 movies" approach
is no longer used.

The current 70/30 Hybrid/Personality weighting is
still provisional and will be tested in A4.2.
""")