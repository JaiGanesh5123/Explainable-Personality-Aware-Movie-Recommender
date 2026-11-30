# ============================================================
# A4_2_WeightValidation.py
# Weight Validation for Personality-Aware Hybrid Ranking
#
# Purpose:
#   Validate the contribution of:
#       1. Behavioral Hybrid Score
#       2. Personality-Aware Score
#
# Evaluation:
#   Personality-2018 users with held-out movie ratings
#
# Metrics:
#   Precision@10
#   Recall@10
#   NDCG@10
#
# Important:
#   Personality-2018 user IDs are NOT assumed to be the same
#   users as MovieLens user IDs.
# ============================================================

import os
import warnings

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATASET_DIR = os.path.join(
    BASE_DIR,
    "dataset"
)

PERSONALITY_DIR = os.path.join(
    DATASET_DIR,
    "personality",
    "personality-isf2018"
)

MODELS_DIR = os.path.join(
    BASE_DIR,
    "models"
)

MOVIES_PATH = os.path.join(
    DATASET_DIR,
    "clean_movies.csv"
)

PERSONALITY_DATA_PATH = os.path.join(
    PERSONALITY_DIR,
    "personality-data.csv"
)

PERSONALITY_RATINGS_PATH = os.path.join(
    PERSONALITY_DIR,
    "ratings.csv"
)

PERSONALITY_MODEL_PATH = os.path.join(
    MODELS_DIR,
    "final_personality_genome_model.pkl"
)

PCA_FEATURES_PATH = os.path.join(
    MODELS_DIR,
    "movie_genome_pca_features.csv"
)

OUTPUT_RESULTS = os.path.join(
    MODELS_DIR,
    "a4_weight_validation_results.csv"
)

OUTPUT_SUMMARY = os.path.join(
    MODELS_DIR,
    "a4_weight_validation_summary.txt"
)


# ============================================================
# 2. EXPERIMENT SETTINGS
# ============================================================

RANDOM_STATE = 42

# Evaluate up to 300 users.
MAX_USERS = 300

# Minimum ratings required per user.
MIN_USER_RATINGS = 30

# Rating >= 4 is considered relevant.
RELEVANCE_THRESHOLD = 4.0

# Evaluate top 10 recommendations.
TOP_K = 10

# Lightweight collaborative filtering dimensions.
SVD_COMPONENTS = 50

# Candidate generation limits.
CONTENT_CANDIDATES = 150
CF_CANDIDATES = 150
POPULAR_CANDIDATES = 150

# Hybrid / personality weight combinations.
WEIGHT_CONFIGS = [
    (0.9, 0.1),
    (0.8, 0.2),
    (0.7, 0.3),
    (0.6, 0.4),
    (0.5, 0.5),
    (0.4, 0.6),
    (0.3, 0.7),
    (0.2, 0.8),
    (0.1, 0.9),
]


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def normalize_series(values):
    """
    Min-max normalization to [0, 1].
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
        (values - minimum)
        / (maximum - minimum)
    )


def precision_at_k(
    recommended,
    relevant,
    k
):
    """
    Precision@K.
    """

    recommended = recommended[:k]

    if len(recommended) == 0:
        return 0.0

    relevant_set = set(relevant)

    hits = sum(
        1
        for movie_id in recommended
        if movie_id in relevant_set
    )

    return hits / len(recommended)


def recall_at_k(
    recommended,
    relevant,
    k
):
    """
    Recall@K.
    """

    recommended = recommended[:k]

    if len(relevant) == 0:
        return 0.0

    relevant_set = set(relevant)

    hits = sum(
        1
        for movie_id in recommended
        if movie_id in relevant_set
    )

    return hits / len(relevant_set)


def dcg_at_k(
    recommended,
    relevant,
    k
):
    """
    Discounted Cumulative Gain@K.
    """

    recommended = recommended[:k]

    relevant_set = set(relevant)

    score = 0.0

    for rank, movie_id in enumerate(
        recommended,
        start=1
    ):

        if movie_id in relevant_set:

            score += (
                1.0
                / np.log2(rank + 1)
            )

    return score


def ndcg_at_k(
    recommended,
    relevant,
    k
):
    """
    NDCG@K.
    """

    if len(relevant) == 0:
        return 0.0

    actual_dcg = dcg_at_k(
        recommended,
        relevant,
        k
    )

    ideal_hits = min(
        len(relevant),
        k
    )

    ideal_dcg = sum(
        1.0 / np.log2(rank + 1)
        for rank in range(
            1,
            ideal_hits + 1
        )
    )

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


# ============================================================
# 4. START
# ============================================================

print()
print("=" * 70)
print("A4.2 WEIGHT VALIDATION")
print("=" * 70)


# ============================================================
# 5. LOAD MOVIES
# ============================================================

print()
print("[1/8] Loading movie data...")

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

movies["movieId"] = movies[
    "movieId"
].astype(int)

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
    "Movies loaded:",
    movies.shape
)


# ============================================================
# 6. LOAD PERSONALITY RATINGS
# ============================================================

print()
print("[2/8] Loading Personality-2018 ratings...")

ratings = pd.read_csv(
    PERSONALITY_RATINGS_PATH
)

ratings.columns = (
    ratings.columns
    .str.strip()
)

ratings = ratings.rename(
    columns={
        "useri": "userId",
        "movie_id": "movieId",
        "rating": "rating"
    }
)

required_columns = [
    "userId",
    "movieId",
    "rating"
]

missing_columns = [
    column
    for column in required_columns
    if column not in ratings.columns
]

if missing_columns:

    raise ValueError(
        "Missing required rating columns: "
        + str(missing_columns)
    )

ratings = ratings[
    required_columns
].copy()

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

ratings["movieId"] = ratings[
    "movieId"
].astype(int)

# Keep only movies existing in clean_movies.csv.
valid_movie_ids = set(
    movies["movieId"]
)

ratings = ratings[
    ratings["movieId"].isin(
        valid_movie_ids
    )
].copy()

print(
    "Personality ratings after movie matching:",
    ratings.shape
)


# ============================================================
# 7. LOAD FINAL PERSONALITY MODEL BUNDLE
# ============================================================

print()
print("[3/8] Loading final personality model...")

if not os.path.exists(
    PERSONALITY_MODEL_PATH
):

    raise FileNotFoundError(
        "Final personality model not found:\n"
        + PERSONALITY_MODEL_PATH
    )

if not os.path.exists(
    PCA_FEATURES_PATH
):

    raise FileNotFoundError(
        "Movie PCA feature file not found:\n"
        + PCA_FEATURES_PATH
    )


# ------------------------------------------------------------
# The saved .pkl is a dictionary, not the raw model.
# ------------------------------------------------------------

personality_bundle = joblib.load(
    PERSONALITY_MODEL_PATH
)

if not isinstance(
    personality_bundle,
    dict
):

    raise TypeError(
        "Expected the personality model file "
        "to contain a dictionary bundle."
    )

required_bundle_keys = [
    "model",
    "pca",
    "feature_columns",
    "trait_columns",
    "pca_columns",
    "n_components"
]

missing_bundle_keys = [
    key
    for key in required_bundle_keys
    if key not in personality_bundle
]

if missing_bundle_keys:

    raise KeyError(
        "Missing keys in personality model bundle: "
        + str(missing_bundle_keys)
    )


# Actual trained RandomForest model.
personality_model = (
    personality_bundle["model"]
)

# Saved PCA object.
personality_pca = (
    personality_bundle["pca"]
)

# Exact feature ordering used during training.
model_feature_columns = (
    personality_bundle[
        "feature_columns"
    ]
)

# Exact trait columns.
trait_columns = (
    personality_bundle[
        "trait_columns"
    ]
)

# Exact PCA columns.
pca_columns = (
    personality_bundle[
        "pca_columns"
    ]
)

print(
    "Personality model type:",
    type(
        personality_model
    ).__name__
)

print(
    "PCA components:",
    personality_bundle[
        "n_components"
    ]
)

if "genome_explained_variance" in personality_bundle:

    print(
        "Genome PCA explained variance:",
        round(
            personality_bundle[
                "genome_explained_variance"
            ],
            4
        )
    )

print(
    "Personality model bundle loaded successfully."
)


# ============================================================
# 8. LOAD MOVIE PCA FEATURES
# ============================================================

movie_pca = pd.read_csv(
    PCA_FEATURES_PATH
)

# Actual file contains "movie_id".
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

movie_pca["movie_id"] = movie_pca[
    "movie_id"
].astype(int)

# Internally use movieId.
movie_pca = movie_pca.rename(
    columns={
        "movie_id": "movieId"
    }
)

# Make sure all required PCA columns exist.
missing_pca_columns = [
    column
    for column in pca_columns
    if column not in movie_pca.columns
]

if missing_pca_columns:

    raise KeyError(
        "Missing PCA columns: "
        + str(missing_pca_columns)
    )

print(
    "Genome PCA features:",
    len(pca_columns)
)


# ============================================================
# 9. LOAD PERSONALITY PROFILES
# ============================================================

print()
print("[4/8] Loading personality profiles...")

personality_profiles = pd.read_csv(
    PERSONALITY_DATA_PATH
)

personality_profiles.columns = (
    personality_profiles.columns
    .str.strip()
)

profile_required = [
    "userid"
] + trait_columns

missing_profile_columns = [
    column
    for column in profile_required
    if column not in personality_profiles.columns
]

if missing_profile_columns:

    raise ValueError(
        "Missing personality columns: "
        + str(
            missing_profile_columns
        )
    )

personality_profiles = (
    personality_profiles[
        profile_required
    ]
    .copy()
)

for column in trait_columns:

    personality_profiles[column] = (
        pd.to_numeric(
            personality_profiles[column],
            errors="coerce"
        )
    )

personality_profiles = (
    personality_profiles
    .dropna(
        subset=trait_columns
    )
)

personality_profiles = (
    personality_profiles
    .drop_duplicates(
        subset=["userid"]
    )
)

print(
    "Usable personality profiles:",
    len(personality_profiles)
)


# ============================================================
# 10. BUILD TF-IDF FEATURES
# ============================================================

print()
print("[5/8] Building TF-IDF movie features...")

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
# 11. SELECT EVALUATION USERS
# ============================================================

print()
print("[6/8] Selecting evaluation users...")

user_counts = (
    ratings
    .groupby("userId")
    .size()
)

eligible_users = user_counts[
    user_counts >= MIN_USER_RATINGS
].index.tolist()

profile_user_set = set(
    personality_profiles["userid"]
)

eligible_users = [
    user_id
    for user_id in eligible_users
    if user_id in profile_user_set
]

rng = np.random.RandomState(
    RANDOM_STATE
)

rng.shuffle(
    eligible_users
)

eligible_users = eligible_users[
    :MAX_USERS
]

print(
    "Eligible users:",
    len(eligible_users)
)


# ============================================================
# 12. TRAIN / TEST SPLIT
# ============================================================

print()
print("[7/8] Creating train/test split...")

evaluation_ratings = ratings[
    ratings["userId"].isin(
        eligible_users
    )
].copy()

train_parts = []
test_parts = []

for user_id, group in (
    evaluation_ratings
    .groupby("userId")
):

    group = group.sample(
        frac=1.0,
        random_state=RANDOM_STATE
    )

    split_index = max(
        1,
        int(len(group) * 0.8)
    )

    train_group = group.iloc[
        :split_index
    ]

    test_group = group.iloc[
        split_index:
    ]

    if len(test_group) == 0:
        continue

    train_parts.append(
        train_group
    )

    test_parts.append(
        test_group
    )

if not train_parts:

    raise RuntimeError(
        "No training data was created."
    )

train_ratings = pd.concat(
    train_parts,
    ignore_index=True
)

test_ratings = pd.concat(
    test_parts,
    ignore_index=True
)

# Only users with at least one relevant
# held-out rating are evaluated.
relevant_test = (
    test_ratings[
        test_ratings["rating"]
        >= RELEVANCE_THRESHOLD
    ]
    .groupby("userId")
    .size()
)

valid_eval_users = (
    relevant_test
    .index
    .tolist()
)

train_ratings = train_ratings[
    train_ratings["userId"].isin(
        valid_eval_users
    )
].copy()

test_ratings = test_ratings[
    test_ratings["userId"].isin(
        valid_eval_users
    )
].copy()

print(
    "Training ratings:",
    len(train_ratings)
)

print(
    "Testing ratings:",
    len(test_ratings)
)

print(
    "Evaluation users:",
    len(valid_eval_users)
)


# ============================================================
# 13. LIGHTWEIGHT COLLABORATIVE MODEL
# ============================================================

print()
print(
    "Training lightweight collaborative model..."
)

train_users = (
    train_ratings["userId"]
    .unique()
)

train_movies = (
    train_ratings["movieId"]
    .unique()
)

user_to_index = {
    user_id: index
    for index, user_id
    in enumerate(train_users)
}

movie_to_index = {
    movie_id: index
    for index, movie_id
    in enumerate(train_movies)
}

rows = (
    train_ratings["userId"]
    .map(user_to_index)
    .values
)

cols = (
    train_ratings["movieId"]
    .map(movie_to_index)
    .values
)

values = (
    train_ratings["rating"]
    .values
    .astype(float)
)

rating_matrix = csr_matrix(
    (
        values,
        (rows, cols)
    ),
    shape=(
        len(train_users),
        len(train_movies)
    )
)

print(
    "Rating matrix:",
    rating_matrix.shape
)

print(
    "Non-zero ratings:",
    rating_matrix.nnz
)

n_components = min(
    SVD_COMPONENTS,
    min(
        rating_matrix.shape
    ) - 1
)

svd = TruncatedSVD(
    n_components=n_components,
    random_state=RANDOM_STATE
)

user_factors = svd.fit_transform(
    rating_matrix
)

movie_factors = (
    svd.components_.T
)

print(
    "SVD components:",
    n_components
)

print(
    "Explained variance:",
    round(
        svd.explained_variance_ratio_.sum(),
        4
    )
)


# ============================================================
# 14. MOVIE LOOKUPS
# ============================================================

movie_info = movies.set_index(
    "movieId"
)

pca_movie_set = set(
    movie_pca["movieId"]
)


# ============================================================
# 15. CREATE FAST PCA LOOKUP
# ============================================================

movie_pca_lookup = (
    movie_pca
    .set_index("movieId")
)

# Keep only the exact PCA columns required
# by the trained model.
movie_pca_lookup = (
    movie_pca_lookup[
        pca_columns
    ]
)


# ============================================================
# 16. PERSONALITY SCORE FUNCTION
# ============================================================

def calculate_personality_scores(
    user_id,
    candidate_movie_ids
):
    """
    Generate personality-aware predictions.

    Uses the exact feature ordering stored in
    final_personality_genome_model.pkl.
    """

    profile = personality_profiles[
        personality_profiles["userid"]
        == user_id
    ]

    if profile.empty:

        return (
            np.array([]),
            []
        )

    profile = profile.iloc[0]

    feature_rows = []
    valid_movie_ids = []

    for movie_id in candidate_movie_ids:

        if movie_id not in pca_movie_set:
            continue

        if movie_id not in movie_pca_lookup.index:
            continue

        pca_row = (
            movie_pca_lookup
            .loc[movie_id]
        )

        # Build features according to the
        # exact feature order used during training.
        feature_values = {}

        for trait in trait_columns:

            feature_values[trait] = (
                profile[trait]
            )

        for pca_column in pca_columns:

            feature_values[pca_column] = (
                pca_row[pca_column]
            )

        row = [
            feature_values[column]
            for column in model_feature_columns
        ]

        feature_rows.append(
            row
        )

        valid_movie_ids.append(
            movie_id
        )

    if not feature_rows:

        return (
            np.array([]),
            []
        )

    X = np.asarray(
        feature_rows,
        dtype=np.float32
    )

    predictions = (
        personality_model.predict(X)
    )

    return (
        predictions,
        valid_movie_ids
    )


# ============================================================
# 17. WEIGHT VALIDATION
# ============================================================

print()
print("=" * 70)
print("RUNNING WEIGHT VALIDATION")
print("=" * 70)

all_results = []

# Calculate global popularity once.
movie_popularity = (
    train_ratings
    .groupby("movieId")
    .size()
    .sort_values(
        ascending=False
    )
)


for user_number, user_id in enumerate(
    valid_eval_users,
    start=1
):

    if user_number % 25 == 0:

        print(
            f"Processing user "
            f"{user_number}/"
            f"{len(valid_eval_users)}..."
        )

    train_user = train_ratings[
        train_ratings["userId"]
        == user_id
    ]

    test_user = test_ratings[
        test_ratings["userId"]
        == user_id
    ]

    rated_movies = set(
        train_user["movieId"]
    )

    relevant_movies = set(
        test_user[
            test_user["rating"]
            >= RELEVANCE_THRESHOLD
        ]["movieId"]
    )

    if not relevant_movies:
        continue

    # --------------------------------------------------------
    # CONTENT PROFILE
    # --------------------------------------------------------

    liked_movies = train_user[
        train_user["rating"] >= 4.0
    ]["movieId"].tolist()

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

    # --------------------------------------------------------
    # COLLABORATIVE FILTERING
    # --------------------------------------------------------

    if user_id in user_to_index:

        user_idx = user_to_index[
            user_id
        ]

        cf_scores = (
            movie_factors
            @ user_factors[user_idx]
        )

        cf_movie_scores = {
            movie_id: score
            for movie_id, score
            in zip(
                train_movies,
                cf_scores
            )
        }

    else:

        cf_movie_scores = {}

    # --------------------------------------------------------
    # ELIGIBLE UNSEEN MOVIES
    # --------------------------------------------------------

    eligible_movies = [
        movie_id
        for movie_id in movie_info.index
        if movie_id not in rated_movies
    ]

    if not eligible_movies:
        continue

    # --------------------------------------------------------
    # CONTENT CANDIDATES
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # CF CANDIDATES
    # --------------------------------------------------------

    cf_candidate_scores = [
        (
            movie_id,
            cf_movie_scores.get(
                movie_id,
                0.0
            )
        )
        for movie_id in eligible_movies
    ]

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

    # --------------------------------------------------------
    # POPULARITY CANDIDATES
    # --------------------------------------------------------

    popularity_candidates = [
        movie_id
        for movie_id in movie_popularity.index
        if movie_id not in rated_movies
    ][
        :POPULAR_CANDIDATES
    ]

    # --------------------------------------------------------
    # CANDIDATE UNION
    # --------------------------------------------------------

    candidate_ids = list(
        dict.fromkeys(
            content_candidates
            + cf_candidates
            + popularity_candidates
        )
    )

    if not candidate_ids:
        continue

    # --------------------------------------------------------
    # SCORE EVERY UNION CANDIDATE
    # --------------------------------------------------------

    content_values = []
    cf_values = []

    for movie_id in candidate_ids:

        if movie_id in tfidf_lookup:

            content_value = (
                content_scores_all[
                    tfidf_lookup[movie_id]
                ]
            )

        else:

            content_value = 0.0

        cf_value = cf_movie_scores.get(
            movie_id,
            0.0
        )

        content_values.append(
            content_value
        )

        cf_values.append(
            cf_value
        )

    content_values = normalize_series(
        content_values
    )

    cf_values = normalize_series(
        cf_values
    )

    # Behavioral hybrid score.
    hybrid_values = (
        0.5 * content_values
        +
        0.5 * cf_values
    )

    # --------------------------------------------------------
    # PERSONALITY SCORE
    # --------------------------------------------------------

    (
        personality_predictions,
        valid_personality_movies
    ) = calculate_personality_scores(
        user_id,
        candidate_ids
    )

    personality_lookup = {
        movie_id: score
        for movie_id, score
        in zip(
            valid_personality_movies,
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

    personality_values = normalize_series(
        personality_values
    )

    # --------------------------------------------------------
    # TEST ALL 9 WEIGHT CONFIGURATIONS
    # --------------------------------------------------------

    for alpha, beta in WEIGHT_CONFIGS:

        final_scores = (
            alpha * hybrid_values
            +
            beta * personality_values
        )

        ranking_indices = np.argsort(
            -final_scores
        )

        ranked_movies = [
            candidate_ids[index]
            for index in ranking_indices
        ]

        recommended = ranked_movies[
            :TOP_K
        ]

        precision = precision_at_k(
            recommended,
            relevant_movies,
            TOP_K
        )

        recall = recall_at_k(
            recommended,
            relevant_movies,
            TOP_K
        )

        ndcg = ndcg_at_k(
            recommended,
            relevant_movies,
            TOP_K
        )

        all_results.append({

            "user_id": user_id,

            "alpha_hybrid": alpha,

            "beta_personality": beta,

            "precision_at_10": precision,

            "recall_at_10": recall,

            "ndcg_at_10": ndcg,

            "num_relevant_test_movies": (
                len(relevant_movies)
            ),

            "num_candidates": (
                len(candidate_ids)
            )
        })


# ============================================================
# 18. CHECK RESULTS
# ============================================================

print()
print("=" * 70)
print("WEIGHT VALIDATION COMPLETE")
print("=" * 70)

if not all_results:

    raise RuntimeError(
        "No evaluation results were generated."
    )

results_df = pd.DataFrame(
    all_results
)


# ============================================================
# 19. SAVE PER-USER RESULTS
# ============================================================

results_df.to_csv(
    OUTPUT_RESULTS,
    index=False
)


# ============================================================
# 20. AGGREGATE RESULTS
# ============================================================

summary = (
    results_df
    .groupby(
        [
            "alpha_hybrid",
            "beta_personality"
        ]
    )
    .agg(
        mean_precision_at_10=(
            "precision_at_10",
            "mean"
        ),
        mean_recall_at_10=(
            "recall_at_10",
            "mean"
        ),
        mean_ndcg_at_10=(
            "ndcg_at_10",
            "mean"
        ),
        evaluated_users=(
            "user_id",
            "nunique"
        )
    )
    .reset_index()
)

# Sort by NDCG@10.
summary = summary.sort_values(
    "mean_ndcg_at_10",
    ascending=False
)

print()
print("Weight validation results:")
print(
    summary.to_string(
        index=False
    )
)


# ============================================================
# 21. SELECT CONFIGURATION
# ============================================================

best_row = summary.iloc[0]

best_alpha = (
    best_row["alpha_hybrid"]
)

best_beta = (
    best_row["beta_personality"]
)

best_ndcg = (
    best_row["mean_ndcg_at_10"]
)

best_precision = (
    best_row["mean_precision_at_10"]
)

best_recall = (
    best_row["mean_recall_at_10"]
)


# ============================================================
# 22. SAVE SUMMARY
# ============================================================

with open(
    OUTPUT_SUMMARY,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "A4.2 WEIGHT VALIDATION SUMMARY\n"
    )

    file.write(
        "=" * 60 + "\n\n"
    )

    file.write(
        "Purpose:\n"
    )

    file.write(
        "Validate the relative contribution of the "
        "behavioral hybrid signal and personality-aware "
        "signal in the final ranking stage.\n\n"
    )

    file.write(
        "Dataset:\n"
    )

    file.write(
        "Personality-2018 dataset with actual held-out "
        "movie ratings.\n\n"
    )

    file.write(
        "Methodology note:\n"
    )

    file.write(
        "Personality-2018 user IDs are not assumed to be "
        "the same users as MovieLens user IDs. Therefore, "
        "this experiment is a separate personality-aware "
        "ranking validation track rather than a direct "
        "cross-dataset identity evaluation.\n\n"
    )

    file.write(
        f"Evaluation users: "
        f"{len(valid_eval_users)}\n"
    )

    file.write(
        f"Top-K: {TOP_K}\n"
    )

    file.write(
        f"Relevance threshold: "
        f"{RELEVANCE_THRESHOLD}\n\n"
    )

    file.write(
        "Tested configurations:\n"
    )

    for alpha, beta in WEIGHT_CONFIGS:

        file.write(
            f"Hybrid={alpha:.1f}, "
            f"Personality={beta:.1f}\n"
        )

    file.write("\n")

    file.write(
        "Aggregated Results:\n"
    )

    file.write(
        summary.to_string(
            index=False
        )
    )

    file.write("\n\n")

    file.write(
        "Configuration with highest NDCG@10:\n"
    )

    file.write(
        f"Hybrid weight = "
        f"{best_alpha:.1f}\n"
    )

    file.write(
        f"Personality weight = "
        f"{best_beta:.1f}\n"
    )

    file.write(
        f"NDCG@10 = "
        f"{best_ndcg:.4f}\n"
    )

    file.write(
        f"Precision@10 = "
        f"{best_precision:.4f}\n"
    )

    file.write(
        f"Recall@10 = "
        f"{best_recall:.4f}\n"
    )

    file.write("\n")

    file.write(
        "Interpretation:\n"
    )

    file.write(
        "The selected weight is a validation result for "
        "the personality-aware ranking experiment. It "
        "should not be described as a universal optimal "
        "weight or as evidence that the complete MovieLens "
        "and Personality-2018 datasets represent the same "
        "users.\n"
    )


# ============================================================
# 23. FINAL OUTPUT
# ============================================================

print()
print("Saved:")
print(
    "1.",
    OUTPUT_RESULTS
)

print(
    "2.",
    OUTPUT_SUMMARY
)

print()
print("Selected configuration:")

print(
    f"Hybrid = {best_alpha:.1f}"
)

print(
    f"Personality = {best_beta:.1f}"
)

print(
    f"NDCG@10 = {best_ndcg:.4f}"
)

print(
    f"Precision@10 = {best_precision:.4f}"
)

print(
    f"Recall@10 = {best_recall:.4f}"
)

print()
print(
    "A4.2 finished successfully."
)