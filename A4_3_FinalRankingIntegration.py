# ============================================================
# A4_3_FinalRankingIntegration.py
# Final Personality-Aware Hybrid Ranking Engine
#
# Validated weights from A4.2:
#     Hybrid       = 0.4
#     Personality  = 0.6
#
# Architecture:
#     User History
#          ↓
#     Content Retrieval ───┐
#                           ├── Candidate Union
#     CF Retrieval ────────┘
#              ↓
#     Recalculate Content + CF
#              ↓
#         Hybrid Score
#              ↓
#       Personality Model
#              ↓
#       Personality Score
#              ↓
#     Final Ranking Score
#              ↓
#        Recommendations
#
# NOTE:
# This script is an integration/demo engine. A4.2 is the
# quantitative weight-validation experiment.
# ============================================================

import os
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATASET_DIR = os.path.join(
    BASE_DIR,
    "dataset"
)

MODELS_DIR = os.path.join(
    BASE_DIR,
    "models"
)

MOVIES_PATH = os.path.join(
    DATASET_DIR,
    "clean_movies.csv"
)

RATINGS_PATH = os.path.join(
    DATASET_DIR,
    "clean_ratings.csv"
)

PERSONALITY_DATA_PATH = os.path.join(
    DATASET_DIR,
    "personality",
    "personality-isf2018",
    "personality-data.csv"
)

PERSONALITY_MODEL_PATH = os.path.join(
    MODELS_DIR,
    "final_personality_genome_model.pkl"
)

PCA_FEATURES_PATH = os.path.join(
    MODELS_DIR,
    "movie_genome_pca_features.csv"
)

SVD_MODEL_PATH = os.path.join(
    MODELS_DIR,
    "collaborative_svd.pkl"
)

OUTPUT_PATH = os.path.join(
    MODELS_DIR,
    "a4_3_final_ranking_demo.csv"
)


# ============================================================
# VALIDATED WEIGHTS
# ============================================================

HYBRID_WEIGHT = 0.4
PERSONALITY_WEIGHT = 0.6

TOP_K = 10

CONTENT_CANDIDATES = 100
CF_CANDIDATES = 100

DEMO_USER_ID = 1

RANDOM_STATE = 42


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalize_scores(values):
    """
    Normalize scores to [0, 1].
    """

    values = np.asarray(
        values,
        dtype=float
    )

    if len(values) == 0:
        return values

    minimum = np.min(values)
    maximum = np.max(values)

    if maximum - minimum < 1e-12:
        return np.ones_like(values) * 0.5

    return (
        values - minimum
    ) / (
        maximum - minimum
    )


# ============================================================
# 3. START
# ============================================================

print()
print("=" * 70)
print("A4.3 FINAL RANKING INTEGRATION")
print("=" * 70)

print()
print(
    f"Validated weights:"
)

print(
    f"Hybrid       = {HYBRID_WEIGHT}"
)

print(
    f"Personality  = {PERSONALITY_WEIGHT}"
)


# ============================================================
# 4. LOAD MOVIES
# ============================================================

print()
print("[1/8] Loading movies...")

movies = pd.read_csv(
    MOVIES_PATH
)

movies["movieId"] = pd.to_numeric(
    movies["movieId"],
    errors="coerce"
)

movies = movies.dropna(
    subset=["movieId"]
).copy()

movies["movieId"] = (
    movies["movieId"]
    .astype(int)
)

movies["genres"] = (
    movies["genres"]
    .fillna("")
    .str.replace(
        "|",
        " ",
        regex=False
    )
)

print(
    "Movies:",
    movies.shape
)


# ============================================================
# 5. LOAD RATINGS
# ============================================================

print()
print("[2/8] Loading MovieLens ratings...")

ratings = pd.read_csv(
    RATINGS_PATH
)

ratings.columns = (
    ratings.columns
    .str.strip()
)

ratings = ratings[
    ["userId", "movieId", "rating"]
].copy()

ratings["userId"] = pd.to_numeric(
    ratings["userId"],
    errors="coerce"
)

ratings["movieId"] = pd.to_numeric(
    ratings["movieId"],
    errors="coerce"
)

ratings["rating"] = pd.to_numeric(
    ratings["rating"],
    errors="coerce"
)

ratings = ratings.dropna(
    subset=[
        "userId",
        "movieId",
        "rating"
    ]
)

ratings["userId"] = (
    ratings["userId"]
    .astype(int)
)

ratings["movieId"] = (
    ratings["movieId"]
    .astype(int)
)

print(
    "Ratings:",
    ratings.shape
)


# ============================================================
# 6. LOAD PERSONALITY MODEL BUNDLE
# ============================================================

print()
print("[3/8] Loading personality model...")

personality_bundle = joblib.load(
    PERSONALITY_MODEL_PATH
)

if not isinstance(
    personality_bundle,
    dict
):

    raise TypeError(
        "Expected personality model "
        "to be a dictionary bundle."
    )

personality_model = (
    personality_bundle["model"]
)

model_feature_columns = (
    personality_bundle[
        "feature_columns"
    ]
)

trait_columns = (
    personality_bundle[
        "trait_columns"
    ]
)

pca_columns = (
    personality_bundle[
        "pca_columns"
    ]
)

print(
    "Personality model:",
    type(
        personality_model
    ).__name__
)

print(
    "Personality features:",
    len(model_feature_columns)
)


# ============================================================
# 7. LOAD MOVIE PCA FEATURES
# ============================================================

print()
print("[4/8] Loading movie genome PCA features...")

movie_pca = pd.read_csv(
    PCA_FEATURES_PATH
)

if "movie_id" not in movie_pca.columns:

    raise KeyError(
        "Expected 'movie_id' column in "
        "movie_genome_pca_features.csv"
    )

movie_pca["movie_id"] = pd.to_numeric(
    movie_pca["movie_id"],
    errors="coerce"
)

movie_pca = movie_pca.dropna(
    subset=["movie_id"]
).copy()

movie_pca["movie_id"] = (
    movie_pca["movie_id"]
    .astype(int)
)

movie_pca = movie_pca.rename(
    columns={
        "movie_id": "movieId"
    }
)

missing_pca = [
    column
    for column in pca_columns
    if column not in movie_pca.columns
]

if missing_pca:

    raise KeyError(
        "Missing PCA columns: "
        + str(missing_pca)
    )

movie_pca_lookup = (
    movie_pca
    .set_index("movieId")[
        pca_columns
    ]
)

print(
    "Movie PCA matrix:",
    movie_pca_lookup.shape
)


# ============================================================
# 8. LOAD PERSONALITY PROFILES
# ============================================================

print()
print("[5/8] Loading personality profiles...")

profiles = pd.read_csv(
    PERSONALITY_DATA_PATH
)

profiles.columns = (
    profiles.columns
    .str.strip()
)

profile_columns = [
    "userid"
] + trait_columns

profiles = profiles[
    profile_columns
].copy()

for column in trait_columns:

    profiles[column] = pd.to_numeric(
        profiles[column],
        errors="coerce"
    )

profiles = profiles.dropna(
    subset=trait_columns
)

profiles = profiles.drop_duplicates(
    subset=["userid"]
)

print(
    "Personality profiles:",
    len(profiles)
)


# ============================================================
# 9. BUILD TF-IDF CONTENT MODEL
# ============================================================

print()
print("[6/8] Building content model...")

tfidf = TfidfVectorizer(
    token_pattern=r"(?u)\b\w+\b"
)

tfidf_matrix = tfidf.fit_transform(
    movies["genres"]
)

movie_index = pd.Series(
    movies.index,
    index=movies["movieId"]
)

tfidf_lookup = {
    movie_id: index
    for movie_id, index
    in movie_index.items()
}

print(
    "TF-IDF matrix:",
    tfidf_matrix.shape
)


# ============================================================
# 10. LOAD COLLABORATIVE FILTERING MODEL
# ============================================================

print()
print("[7/8] Loading collaborative filtering model...")

if not os.path.exists(
    SVD_MODEL_PATH
):

    raise FileNotFoundError(
        "SVD model not found:\n"
        + SVD_MODEL_PATH
    )

svd_bundle = joblib.load(
    SVD_MODEL_PATH
)

print(
    "SVD object type:",
    type(svd_bundle).__name__
)


# ============================================================
# 11. DETECT SVD MODEL FORMAT
# ============================================================

# Your existing model may be:
#   - a raw Surprise SVD object
#   - a dictionary containing the SVD object
#
# Handle both formats.

if isinstance(
    svd_bundle,
    dict
):

    possible_keys = [
        "model",
        "svd",
        "algorithm",
        "algo"
    ]

    svd_model = None

    for key in possible_keys:

        if key in svd_bundle:

            candidate = svd_bundle[key]

            if hasattr(
                candidate,
                "predict"
            ):

                svd_model = candidate

                break

    if svd_model is None:

        raise TypeError(
            "Could not find a usable SVD "
            "prediction model inside the saved bundle."
        )

else:

    svd_model = svd_bundle


if not hasattr(
    svd_model,
    "predict"
):

    raise TypeError(
        "Loaded collaborative model does not "
        "have a predict() method."
    )

print(
    "Collaborative model loaded successfully."
)


# ============================================================
# 12. DEMO USER
# ============================================================

print()
print("[8/8] Preparing recommendation...")

user_id = DEMO_USER_ID

user_ratings = ratings[
    ratings["userId"] == user_id
].copy()

if user_ratings.empty:

    raise ValueError(
        f"No ratings found for user {user_id}."
    )

rated_movies = set(
    user_ratings["movieId"]
)

liked_movies = user_ratings[
    user_ratings["rating"] >= 4.0
]["movieId"].tolist()

print(
    "Demo MovieLens user:",
    user_id
)

print(
    "Rated movies:",
    len(rated_movies)
)

print(
    "Liked movies:",
    len(liked_movies)
)


# ============================================================
# 13. PERSONALITY PROFILE
# ============================================================

# IMPORTANT:
# The MovieLens user ID and Personality-2018 hashed ID
# are different identity systems.
#
# Therefore this is a prototype integration demonstration.
# We use the first available personality profile unless a
# matching application-level profile is supplied later.

personality_profile = (
    profiles.iloc[0]
)

personality_user_id = (
    personality_profile["userid"]
)

print()
print(
    "Personality profile:",
    personality_user_id
)


# ============================================================
# 14. CONTENT USER PROFILE
# ============================================================

liked_indices = [
    tfidf_lookup[movie_id]
    for movie_id in liked_movies
    if movie_id in tfidf_lookup
]

if liked_indices:

    user_content_vector = np.asarray(
        tfidf_matrix[
            liked_indices
        ].mean(axis=0)
    )

    content_scores_all = (
        cosine_similarity(
            user_content_vector,
            tfidf_matrix
        ).ravel()
    )

else:

    content_scores_all = np.zeros(
        len(movies)
    )


# ============================================================
# 15. CANDIDATE MOVIES
# ============================================================

eligible_movies = [
    movie_id
    for movie_id in movies["movieId"]
    if movie_id not in rated_movies
]

print(
    "Eligible unseen movies:",
    len(eligible_movies)
)


# ============================================================
# 16. CONTENT CANDIDATES
# ============================================================

content_candidate_scores = [
    (
        movie_id,
        content_scores_all[
            tfidf_lookup[movie_id]
        ]
    )
    for movie_id in eligible_movies
    if movie_id in tfidf_lookup
]

content_candidate_scores.sort(
    key=lambda x: x[1],
    reverse=True
)

content_candidates = [
    movie_id
    for movie_id, score
    in content_candidate_scores[
        :CONTENT_CANDIDATES
    ]
]


# ============================================================
# 17. COLLABORATIVE CANDIDATES
# ============================================================

print(
    "Generating collaborative candidates..."
)

cf_candidate_scores = []

for movie_id in eligible_movies:

    try:

        prediction = svd_model.predict(
            user_id,
            movie_id
        )

        estimated_rating = (
            prediction.est
        )

        cf_candidate_scores.append(
            (
                movie_id,
                estimated_rating
            )
        )

    except Exception:

        continue

cf_candidate_scores.sort(
    key=lambda x: x[1],
    reverse=True
)

cf_candidates = [
    movie_id
    for movie_id, score
    in cf_candidate_scores[
        :CF_CANDIDATES
    ]
]


# ============================================================
# 18. CANDIDATE UNION
# ============================================================

candidate_ids = list(
    dict.fromkeys(
        content_candidates
        +
        cf_candidates
    )
)

print(
    "Content candidates:",
    len(content_candidates)
)

print(
    "CF candidates:",
    len(cf_candidates)
)

print(
    "Union candidates:",
    len(candidate_ids)
)


# ============================================================
# 19. RE-CALCULATE BOTH BEHAVIORAL SCORES
#
# IMPORTANT:
# A movie gets its actual content and CF scores even if it
# appeared in only one of the first-stage candidate lists.
# ============================================================

content_values = []
cf_values = []

for movie_id in candidate_ids:

    # Content score
    if movie_id in tfidf_lookup:

        content_score = (
            content_scores_all[
                tfidf_lookup[movie_id]
            ]
        )

    else:

        content_score = 0.0

    # CF score
    try:

        prediction = svd_model.predict(
            user_id,
            movie_id
        )

        cf_score = (
            prediction.est
        )

    except Exception:

        cf_score = 0.0

    content_values.append(
        content_score
    )

    cf_values.append(
        cf_score
    )


# Normalize independently.
content_values = normalize_scores(
    content_values
)

cf_values = normalize_scores(
    cf_values
)


# ============================================================
# 20. HYBRID SCORE
# ============================================================

hybrid_values = (
    0.5 * content_values
    +
    0.5 * cf_values
)


# ============================================================
# 21. PERSONALITY SCORE
# ============================================================

personality_rows = []
personality_valid_ids = []

for movie_id in candidate_ids:

    if movie_id not in movie_pca_lookup.index:
        continue

    pca_row = (
        movie_pca_lookup
        .loc[movie_id]
    )

    feature_values = {}

    # Big Five
    for trait in trait_columns:

        feature_values[trait] = (
            personality_profile[
                trait
            ]
        )

    # Genome PCA
    for pca_column in pca_columns:

        feature_values[pca_column] = (
            pca_row[
                pca_column
            ]
        )

    # Exact training order
    row = [
        feature_values[column]
        for column in model_feature_columns
    ]

    personality_rows.append(
        row
    )

    personality_valid_ids.append(
        movie_id
    )


if personality_rows:

    X_personality = np.asarray(
        personality_rows,
        dtype=np.float32
    )

    personality_predictions = (
        personality_model.predict(
            X_personality
        )
    )

else:

    personality_predictions = np.array([])


personality_lookup = {
    movie_id: score
    for movie_id, score
    in zip(
        personality_valid_ids,
        personality_predictions
    )
}

personality_values = np.array([
    personality_lookup.get(
        movie_id,
        0.0
    )
    for movie_id in candidate_ids
])

personality_values = normalize_scores(
    personality_values
)


# ============================================================
# 22. FINAL SCORE
# ============================================================

final_scores = (
    HYBRID_WEIGHT * hybrid_values
    +
    PERSONALITY_WEIGHT * personality_values
)


# ============================================================
# 23. CREATE RESULT TABLE
# ============================================================

result = pd.DataFrame({

    "movieId": candidate_ids,

    "content_score": content_values,

    "cf_score": cf_values,

    "hybrid_score": hybrid_values,

    "personality_score": personality_values,

    "final_score": final_scores
})


# ============================================================
# 24. ADD MOVIE INFORMATION
# ============================================================

result = result.merge(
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


# ============================================================
# 25. FINAL RANKING
# ============================================================

result = result.sort_values(
    "final_score",
    ascending=False
).reset_index(
    drop=True
)

result["rank"] = (
    result.index + 1
)

result = result[
    [
        "rank",
        "movieId",
        "title",
        "genres",
        "content_score",
        "cf_score",
        "hybrid_score",
        "personality_score",
        "final_score"
    ]
]


# ============================================================
# 26. SAVE FULL CANDIDATE RANKING
# ============================================================

result.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# 27. DISPLAY TOP RECOMMENDATIONS
# ============================================================

print()
print("=" * 70)
print("FINAL PERSONALITY-AWARE RECOMMENDATIONS")
print("=" * 70)

top_results = result.head(
    TOP_K
)

for _, row in top_results.iterrows():

    print()

    print(
        f"#{int(row['rank'])} "
        f"{row['title']}"
    )

    print(
        f"Movie ID: "
        f"{int(row['movieId'])}"
    )

    print(
        f"Content: "
        f"{row['content_score']:.4f}"
    )

    print(
        f"CF: "
        f"{row['cf_score']:.4f}"
    )

    print(
        f"Hybrid: "
        f"{row['hybrid_score']:.4f}"
    )

    print(
        f"Personality: "
        f"{row['personality_score']:.4f}"
    )

    print(
        f"Final: "
        f"{row['final_score']:.4f}"
    )


# ============================================================
# 28. FINAL INFORMATION
# ============================================================

print()
print("=" * 70)

print(
    "Saved final ranking:"
)

print(
    OUTPUT_PATH
)

print()
print(
    "Final ranking weights:"
)

print(
    f"Hybrid = {HYBRID_WEIGHT}"
)

print(
    f"Personality = {PERSONALITY_WEIGHT}"
)

print()
print(
    "A4.3 completed successfully."
)

print("=" * 70)