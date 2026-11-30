import os
import pickle
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# A3.4 — FINAL PERSONALITY-AWARE RECOMMENDATION ENGINE
# ============================================================

print("=" * 80)
print("A3.4 — FINAL PERSONALITY-AWARE RECOMMENDATION ENGINE")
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
    "models/final_recommendation_engine.pkl"
)


# ============================================================
# 2. LOAD DATASETS
# ============================================================

print("\n[1] Loading datasets...")
print("-" * 80)

movies = pd.read_csv(MOVIES_PATH)
ratings = pd.read_csv(RATINGS_PATH)
personality = pd.read_csv(PERSONALITY_PATH)

movies.columns = movies.columns.str.strip()
ratings.columns = ratings.columns.str.strip()
personality.columns = personality.columns.str.strip()

print(f"Movies                    : {len(movies):,}")
print(f"Ratings                   : {len(ratings):,}")
print(f"Personality profiles      : {len(personality):,}")


# ============================================================
# 3. LOAD FINAL PERSONALITY MODEL
# ============================================================

print("\n[2] Loading final personality model...")
print("-" * 80)

if not os.path.exists(PERSONALITY_MODEL_PATH):
    raise FileNotFoundError(
        f"Missing file: {PERSONALITY_MODEL_PATH}"
    )

with open(PERSONALITY_MODEL_PATH, "rb") as f:
    personality_package = pickle.load(f)

personality_model = personality_package["model"]

personality_feature_columns = (
    personality_package["feature_columns"]
)

trait_columns = (
    personality_package["trait_columns"]
)

pca_columns = (
    personality_package["pca_columns"]
)

print("Final personality model loaded.")
print(f"Personality features      : {len(trait_columns)}")
print(f"Genome PCA features       : {len(pca_columns)}")


# ============================================================
# 4. LOAD MOVIE GENOME-PCA FEATURES
# ============================================================

print("\n[3] Loading movie Genome-PCA features...")
print("-" * 80)

if not os.path.exists(PCA_FEATURES_PATH):
    raise FileNotFoundError(
        f"Missing file: {PCA_FEATURES_PATH}"
    )

movie_pca = pd.read_csv(
    PCA_FEATURES_PATH
)

movie_pca.columns = movie_pca.columns.str.strip()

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

print(
    f"Movie PCA matrix           : "
    f"{len(movie_pca):,} movies × "
    f"{len(pca_columns)} components"
)


# ============================================================
# 5. PREPARE MOVIE DATA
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
    movies["movieId"]
    .astype(int)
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
# 6. TF-IDF CONTENT REPRESENTATION
# ============================================================

vectorizer = TfidfVectorizer(
    lowercase=True,
    token_pattern=r"(?u)\b[\w-]+\b"
)

tfidf_matrix = vectorizer.fit_transform(
    movies["genre_text"]
)

print(
    f"TF-IDF matrix             : "
    f"{tfidf_matrix.shape[0]:,} × "
    f"{tfidf_matrix.shape[1]:,}"
)


# ============================================================
# 7. MOVIE INDEX
# ============================================================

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


# ============================================================
# 8. PERSONALITY PROFILE
# ============================================================

def get_personality_profile(personality_user_id):
    """
    Retrieve one Personality-2018 Big Five profile.

    NOTE:
    This is a Personality-2018 hashed ID.
    It is NOT a MovieLens user ID.
    """

    profile = personality[
        personality["userid"].astype(str)
        == str(personality_user_id)
    ]

    if len(profile) == 0:
        raise ValueError(
            f"Personality profile not found: "
            f"{personality_user_id}"
        )

    profile = profile.iloc[0]

    values = {}

    for trait in trait_columns:
        values[trait] = float(
            profile[trait]
        )

    return values


# ============================================================
# 9. PERSONALITY SCORE
# ============================================================

def calculate_personality_scores(
    personality_user_id,
    candidate_movie_ids
):
    """
    Predict personality-based preference
    for candidate movies.
    """

    profile = get_personality_profile(
        personality_user_id
    )

    profile_values = [
        profile[trait]
        for trait in trait_columns
    ]

    pca_lookup = movie_pca.set_index(
        "movie_id"
    )

    rows = []
    valid_movie_ids = []

    for movie_id in candidate_movie_ids:

        if movie_id not in pca_lookup.index:
            continue

        if movie_id not in movie_id_to_index:
            continue

        row = profile_values.copy()

        genome_values = (
            pca_lookup.loc[
                movie_id,
                pca_columns
            ]
            .astype(float)
            .tolist()
        )

        row.extend(genome_values)

        rows.append(row)
        valid_movie_ids.append(movie_id)

    if not rows:
        return pd.DataFrame(
            columns=[
                "movieId",
                "personality_score",
                "personality_raw"
            ]
        )

    X = pd.DataFrame(
        rows,
        columns=personality_feature_columns
    )

    predictions = personality_model.predict(X)

    result = pd.DataFrame({
        "movieId": valid_movie_ids,
        "personality_raw": predictions
    })

    # Normalize predicted preference ratings
    # to a 0–1 ranking score.
    min_score = result["personality_raw"].min()
    max_score = result["personality_raw"].max()

    if max_score > min_score:

        result["personality_score"] = (
            result["personality_raw"] - min_score
        ) / (
            max_score - min_score
        )

    else:

        result["personality_score"] = 0.5

    return result[
        [
            "movieId",
            "personality_score",
            "personality_raw"
        ]
    ]


# ============================================================
# 10. CONTENT SCORE
# ============================================================

def calculate_content_scores(
    movie_lens_user_id,
    candidate_movie_ids
):
    """
    Generate content-based scores from movies
    positively rated by the MovieLens user.
    """

    user_ratings = ratings[
        ratings["userId"] == movie_lens_user_id
    ]

    if len(user_ratings) == 0:

        return pd.DataFrame(
            columns=[
                "movieId",
                "content_score"
            ]
        )

    # Movies rated 4.0 or higher are treated
    # as positive preference signals.
    liked_movies = user_ratings[
        user_ratings["rating"] >= 4.0
    ]["movieId"].tolist()

    liked_indices = [
        movie_id_to_index[movie_id]
        for movie_id in liked_movies
        if movie_id in movie_id_to_index
    ]

    candidate_indices = [
        movie_id_to_index[movie_id]
        for movie_id in candidate_movie_ids
        if movie_id in movie_id_to_index
    ]

    if not liked_indices or not candidate_indices:

        return pd.DataFrame(
            columns=[
                "movieId",
                "content_score"
            ]
        )

    # --------------------------------------------------------
    # FIX:
    # Convert np.matrix returned by mean(axis=0)
    # into a normal NumPy array.
    # --------------------------------------------------------

    user_profile = np.asarray(
        tfidf_matrix[
            liked_indices
        ].mean(axis=0)
    )

    similarities = cosine_similarity(
        user_profile,
        tfidf_matrix[
            candidate_indices
        ]
    ).flatten()

    result = pd.DataFrame({
        "movieId": [
            index_to_movie_id[index]
            for index in candidate_indices
        ],
        "content_raw": similarities
    })

    min_score = result["content_raw"].min()
    max_score = result["content_raw"].max()

    if max_score > min_score:

        result["content_score"] = (
            result["content_raw"] - min_score
        ) / (
            max_score - min_score
        )

    else:

        result["content_score"] = 0.5

    return result[
        [
            "movieId",
            "content_score"
        ]
    ]


# ============================================================
# 11. COLLABORATIVE FILTERING SCORE
# ============================================================

def calculate_cf_scores(
    movie_lens_user_id,
    candidate_movie_ids
):
    """
    Generate collaborative filtering scores
    using the existing SVD model.
    """

    possible_paths = [
        "models/collaborative_svd.pkl",
        "models/collaborative_model.pkl",
        "models/svd_model.pkl"
    ]

    model_path = None

    for path in possible_paths:

        if os.path.exists(path):
            model_path = path
            break

    if model_path is None:

        raise FileNotFoundError(
            "Collaborative filtering model was not found.\n"
            "Expected: models/collaborative_svd.pkl"
        )

    with open(
        model_path,
        "rb"
    ) as f:

        cf_model = pickle.load(f)

    predictions = []

    for movie_id in candidate_movie_ids:

        try:

            prediction = cf_model.predict(
                movie_lens_user_id,
                movie_id
            )

            # Surprise Prediction object
            estimated_rating = float(
                prediction.est
            )

        except AttributeError:

            # Support models returning
            # a numeric prediction directly.
            estimated_rating = float(
                prediction
            )

        except Exception:

            estimated_rating = np.nan

        predictions.append(
            [
                movie_id,
                estimated_rating
            ]
        )

    result = pd.DataFrame(
        predictions,
        columns=[
            "movieId",
            "cf_raw"
        ]
    )

    result = result.dropna(
        subset=["cf_raw"]
    )

    if len(result) == 0:

        result["cf_score"] = []

        return result

    min_score = result["cf_raw"].min()
    max_score = result["cf_raw"].max()

    if max_score > min_score:

        result["cf_score"] = (
            result["cf_raw"] - min_score
        ) / (
            max_score - min_score
        )

    else:

        result["cf_score"] = 0.5

    return result[
        [
            "movieId",
            "cf_score"
        ]
    ]


# ============================================================
# 12. FINAL RECOMMENDATION FUNCTION
# ============================================================

def recommend(
    movie_lens_user_id,
    personality_user_id,
    top_k=10,
    candidate_limit=500
):
    """
    Generate final personality-aware recommendations.

    MovieLens user:
        Behavioral identity.

    Personality user:
        Personality context.

    These identities are intentionally separate.
    """

    print("\n" + "=" * 80)
    print("GENERATING PERSONALITY-AWARE RECOMMENDATIONS")
    print("=" * 80)

    print(
        f"\nMovieLens User             : "
        f"{movie_lens_user_id}"
    )

    print(
        f"Personality Profile       : "
        f"{personality_user_id}"
    )

    # --------------------------------------------------------
    # A. Previously rated movies
    # --------------------------------------------------------

    user_ratings = ratings[
        ratings["userId"] == movie_lens_user_id
    ]

    rated_movies = set(
        user_ratings["movieId"]
    )

    print(
        f"Previously rated movies   : "
        f"{len(rated_movies):,}"
    )

    # --------------------------------------------------------
    # B. Candidate generation
    # --------------------------------------------------------

    candidate_movies = [
        movie_id
        for movie_id in movies["movieId"].tolist()
        if movie_id not in rated_movies
    ]

    candidate_movies = candidate_movies[
        :candidate_limit
    ]

    print(
        f"Candidate movies          : "
        f"{len(candidate_movies):,}"
    )

    # --------------------------------------------------------
    # C. Content scores
    # --------------------------------------------------------

    print("\nCalculating content scores...")

    content = calculate_content_scores(
        movie_lens_user_id,
        candidate_movies
    )

    # --------------------------------------------------------
    # D. Collaborative scores
    # --------------------------------------------------------

    print("Calculating collaborative scores...")

    cf = calculate_cf_scores(
        movie_lens_user_id,
        candidate_movies
    )

    # --------------------------------------------------------
    # E. Personality scores
    # --------------------------------------------------------

    print("Calculating personality scores...")

    personality_scores = (
        calculate_personality_scores(
            personality_user_id,
            candidate_movies
        )
    )

    # --------------------------------------------------------
    # F. Merge all scores
    # --------------------------------------------------------

    result = pd.DataFrame({
        "movieId": candidate_movies
    })

    result = result.merge(
        content,
        on="movieId",
        how="left"
    )

    result = result.merge(
        cf,
        on="movieId",
        how="left"
    )

    result = result.merge(
        personality_scores,
        on="movieId",
        how="left"
    )

    # Missing scores receive neutral value.
    score_columns = [
        "content_score",
        "cf_score",
        "personality_score"
    ]

    for column in score_columns:

        result[column] = (
            result[column]
            .fillna(0.5)
        )

    # --------------------------------------------------------
    # G. Hybrid behavioral score
    # --------------------------------------------------------

    result["hybrid_score"] = (
        0.50 * result["content_score"]
        +
        0.50 * result["cf_score"]
    )

    # --------------------------------------------------------
    # H. Initial final ranking score
    #
    # A4 will experimentally determine these weights.
    # --------------------------------------------------------

    HYBRID_WEIGHT = 0.70
    PERSONALITY_WEIGHT = 0.30

    result["final_score"] = (
        HYBRID_WEIGHT
        * result["hybrid_score"]
        +
        PERSONALITY_WEIGHT
        * result["personality_score"]
    )

    # --------------------------------------------------------
    # I. Add movie metadata
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # J. Final ranking
    # --------------------------------------------------------

    result = result.sort_values(
        "final_score",
        ascending=False
    )

    result = result.head(
        top_k
    ).reset_index(drop=True)

    result["rank"] = (
        result.index + 1
    )

    # --------------------------------------------------------
    # K. Explanation
    # --------------------------------------------------------

    result["explanation"] = result.apply(
        lambda row: (
            "Hybrid recommendation with "
            f"{row['content_score']:.2f} content alignment, "
            f"{row['cf_score']:.2f} collaborative score, and "
            f"{row['personality_score']:.2f} personality alignment."
        ),
        axis=1
    )

    # --------------------------------------------------------
    # L. Display
    # --------------------------------------------------------

    print("\n" + "-" * 80)
    print("FINAL RECOMMENDATIONS")
    print("-" * 80)

    display_columns = [
        "rank",
        "title",
        "genres",
        "content_score",
        "cf_score",
        "personality_score",
        "hybrid_score",
        "final_score"
    ]

    print(
        result[
            display_columns
        ].to_string(
            index=False
        )
    )

    return result


# ============================================================
# 13. SAVE ENGINE CONFIGURATION
# ============================================================

print("\n[5] Saving recommendation engine...")
print("-" * 80)

engine_package = {
    "personality_model_path":
        PERSONALITY_MODEL_PATH,

    "movie_pca_path":
        PCA_FEATURES_PATH,

    "trait_columns":
        trait_columns,

    "pca_columns":
        pca_columns,

    "personality_feature_columns":
        personality_feature_columns,

    "hybrid_weight":
        0.70,

    "personality_weight":
        0.30,

    "top_k_default":
        10
}

with open(
    OUTPUT_PATH,
    "wb"
) as f:

    pickle.dump(
        engine_package,
        f
    )

print(
    f"Engine configuration saved: "
    f"{OUTPUT_PATH}"
)


# ============================================================
# 14. INTEGRATION TEST
# ============================================================

print("\n[6] Running integration test...")
print("-" * 80)

# IMPORTANT:
#
# MovieLens User 1 is the behavioral demo user.
#
# The Personality-2018 profile below is a separate
# personality context. It is NOT claimed to be the
# same real person.

demo_movielens_user = 1

demo_personality_user = (
    str(
        personality[
            "userid"
        ].iloc[0]
    )
)

demo_result = recommend(
    movie_lens_user_id=
        demo_movielens_user,

    personality_user_id=
        demo_personality_user,

    top_k=10,

    candidate_limit=500
)


# ============================================================
# 15. FINAL STATUS
# ============================================================

print("\n" + "=" * 80)
print("A3.4 COMPLETED")
print("=" * 80)

print("""
The integrated recommendation pipeline now contains:

1. Content-Based Recommendation
2. Collaborative Filtering
3. Hybrid Behavioral Ranking
4. Big Five Personality Context
5. Genome-PCA Personality Prediction
6. Personality-Aware Re-ranking
7. Recommendation Explanation

IMPORTANT:
MovieLens and Personality-2018 user identities remain separate.

The current 70/30 weighting is an INITIAL integration
setting. A4 will experimentally validate the final
Hybrid/Personality weighting.
""")