import pandas as pd
import numpy as np
import pickle
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


# ============================================================
# 1. PATHS
# ============================================================

MOVIES_PATH = "dataset/clean_movies.csv"
RATINGS_PATH = "dataset/clean_ratings.csv"
PERSONALITY_PATH = (
    "dataset/personality/personality-isf2018/personality-data.csv"
)

PERSONALITY_MODEL_PATH = "models/personality_movie_model.pkl"
SVD_MODEL_PATH = "models/collaborative_svd.pkl"

OUTPUT_PATH = "models/final_personality_hybrid_results.csv"


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLoading datasets...")

movies = pd.read_csv(MOVIES_PATH)
ratings = pd.read_csv(RATINGS_PATH)
personality = pd.read_csv(PERSONALITY_PATH)

movies.columns = movies.columns.str.strip()
ratings.columns = ratings.columns.str.strip()
personality.columns = personality.columns.str.strip()

print("Movies:", movies.shape)
print("Ratings:", ratings.shape)
print("Personality profiles:", personality.shape)


# ============================================================
# 3. LOAD PERSONALITY-MOVIE MODEL
# ============================================================

print("\nLoading Personality-Movie model...")

with open(PERSONALITY_MODEL_PATH, "rb") as f:
    personality_model_data = pickle.load(f)

personality_model = personality_model_data["model"]
model_features = personality_model_data["features"]
trait_columns = personality_model_data["trait_columns"]
genre_columns = personality_model_data["genre_columns"]

print("Personality-Movie model loaded successfully!")


# ============================================================
# 4. LOAD SVD MODEL
# ============================================================

print("\nLoading Collaborative Filtering model...")

with open(SVD_MODEL_PATH, "rb") as f:
    svd_model = pickle.load(f)

print("SVD model loaded successfully!")


# ============================================================
# 5. CONTENT-BASED MODEL
# ============================================================

print("\nBuilding Content-Based model...")

movies["genres"] = movies["genres"].fillna("")

genre_text = movies["genres"].str.replace(
    "|",
    " ",
    regex=False
)

tfidf = TfidfVectorizer()

tfidf_matrix = tfidf.fit_transform(
    genre_text
)

print(
    "TF-IDF matrix:",
    tfidf_matrix.shape
)


# ============================================================
# 6. NORMALIZATION
# ============================================================

def normalize_series(series):

    scaler = MinMaxScaler()

    values = series.values.reshape(-1, 1)

    normalized = scaler.fit_transform(
        values
    ).flatten()

    return pd.Series(
        normalized,
        index=series.index
    )


# ============================================================
# 7. CONTENT SCORES
# ============================================================

def get_content_scores(user_id):

    user_ratings = ratings[
        ratings["userId"] == user_id
    ]

    if user_ratings.empty:

        print(
            f"No MovieLens rating history found "
            f"for user {user_id}."
        )

        return pd.Series(
            0.0,
            index=movies["movieId"]
        )

    rating_lookup = dict(
        zip(
            user_ratings["movieId"],
            user_ratings["rating"]
        )
    )

    rated_indices = movies[
        movies["movieId"].isin(
            rating_lookup.keys()
        )
    ].index

    if len(rated_indices) == 0:

        return pd.Series(
            0.0,
            index=movies["movieId"]
        )

    user_profile = np.zeros(
        tfidf_matrix.shape[1]
    )

    for idx in rated_indices:

        movie_id = movies.loc[
            idx,
            "movieId"
        ]

        rating_value = rating_lookup[
            movie_id
        ]

        user_profile += (
            tfidf_matrix[idx].toarray()[0]
            * rating_value
        )

    similarity_scores = cosine_similarity(
        tfidf_matrix,
        user_profile.reshape(1, -1)
    ).flatten()

    return pd.Series(
        similarity_scores,
        index=movies["movieId"]
    )


# ============================================================
# 8. COLLABORATIVE FILTERING SCORES
# ============================================================

def get_cf_scores(user_id):

    scores = {}

    for movie_id in movies["movieId"]:

        prediction = svd_model.predict(
            user_id,
            movie_id
        )

        scores[movie_id] = prediction.est

    return pd.Series(scores)


# ============================================================
# 9. PERSONALITY PROFILE
# ============================================================

def get_personality_profile_from_dataset(
    personality_user_id
):

    profile = personality[
        personality["userid"].astype(str)
        ==
        str(personality_user_id)
    ]

    if profile.empty:

        raise ValueError(
            "Personality user ID not found."
        )

    return profile.iloc[0][
        trait_columns
    ]


# ============================================================
# 10. PERSONALITY SCORE
# ============================================================

def get_personality_scores(
    personality_profile
):

    rows = []

    for _, movie in movies.iterrows():

        row = {}

        # ----------------------------
        # Personality traits
        # ----------------------------

        for trait in trait_columns:

            row[trait] = float(
                personality_profile[trait]
            )

        # ----------------------------
        # Movie genres
        # ----------------------------

        movie_genres = movie[
            "genres"
        ].split("|")

        for genre in genre_columns:

            row[genre] = (
                1
                if genre in movie_genres
                else 0
            )

        rows.append(row)

    feature_data = pd.DataFrame(
        rows
    )

    feature_data = feature_data[
        model_features
    ]

    predictions = personality_model.predict(
        feature_data
    )

    return pd.Series(
        predictions,
        index=movies["movieId"]
    )


# ============================================================
# 11. FINAL RECOMMENDER
# ============================================================

def generate_recommendations(
    movielens_user_id,
    personality_user_id,
    top_n=10,
    content_weight=0.35,
    cf_weight=0.35,
    personality_weight=0.30
):

    print("\n============================================")
    print("FINAL PERSONALITY-AWARE HYBRID SYSTEM")
    print("============================================")

    print(
        f"MovieLens User : {movielens_user_id}"
    )

    print(
        f"Personality Profile : {personality_user_id}"
    )

    # ========================================================
    # A. CONTENT
    # ========================================================

    print("\nCalculating content scores...")

    content_scores = get_content_scores(
        movielens_user_id
    )

    # ========================================================
    # B. COLLABORATIVE FILTERING
    # ========================================================

    print(
        "Calculating collaborative scores..."
    )

    cf_scores = get_cf_scores(
        movielens_user_id
    )

    # ========================================================
    # C. PERSONALITY
    # ========================================================

    print(
        "Calculating personality scores..."
    )

    personality_profile = (
        get_personality_profile_from_dataset(
            personality_user_id
        )
    )

    personality_scores = (
        get_personality_scores(
            personality_profile
        )
    )

    # ========================================================
    # D. NORMALIZATION
    # ========================================================

    content_norm = normalize_series(
        content_scores
    )

    cf_norm = normalize_series(
        cf_scores
    )

    personality_norm = normalize_series(
        personality_scores
    )

    # ========================================================
    # E. FINAL SCORE
    # ========================================================

    final_score = (
        content_weight * content_norm
        +
        cf_weight * cf_norm
        +
        personality_weight * personality_norm
    )

    # ========================================================
    # F. RESULT TABLE
    # ========================================================

    result = movies[
        [
            "movieId",
            "title",
            "genres"
        ]
    ].copy()

    result["content_score"] = (
        content_norm.values
    )

    result["cf_score"] = (
        cf_norm.values
    )

    result["personality_score"] = (
        personality_norm.values
    )

    result["final_score"] = (
        final_score.values
    )

    # ========================================================
    # G. REMOVE ALREADY-RATED MOVIES
    # ========================================================

    watched_movies = set(
        ratings[
            ratings["userId"]
            ==
            movielens_user_id
        ]["movieId"]
    )

    result = result[
        ~result["movieId"].isin(
            watched_movies
        )
    ]

    # ========================================================
    # H. SORT
    # ========================================================

    result = result.sort_values(
        "final_score",
        ascending=False
    )

    return result.head(top_n)


# ============================================================
# 12. TEST CONFIGURATION
# ============================================================

# IMPORTANT:
#
# These are two DIFFERENT dataset identities.
#
# MovieLens user:
#     numeric user ID
#
# Personality user:
#     hashed Personality-2018 ID
#
# We are using the personality user only as a
# personality-profile test case.
#
# We are NOT claiming they are the same person.

MOVIELENS_USER_ID = 1

PERSONALITY_USER_ID = (
    "8e7cebf9a234c064b75016249f2ac65e"
)


# ============================================================
# 13. GENERATE RESULTS
# ============================================================

recommendations = generate_recommendations(
    movielens_user_id=MOVIELENS_USER_ID,
    personality_user_id=PERSONALITY_USER_ID,
    top_n=10,

    # Explicit experimental weights
    content_weight=0.35,
    cf_weight=0.35,
    personality_weight=0.30
)


# ============================================================
# 14. DISPLAY RESULTS
# ============================================================

print("\n============================================")
print("TOP PERSONALITY-AWARE RECOMMENDATIONS")
print("============================================")

print(
    recommendations.to_string(
        index=False
    )
)


# ============================================================
# 15. SAVE RESULTS
# ============================================================

os.makedirs(
    "models",
    exist_ok=True
)

recommendations.to_csv(
    OUTPUT_PATH,
    index=False
)

print(
    f"\nResults saved to:"
)

print(
    OUTPUT_PATH
)


# ============================================================
# 16. DISPLAY WEIGHTS
# ============================================================

print("\nFinal Score Formula:")
print(
    "Final Score = "
    "(0.35 × Content) + "
    "(0.35 × Collaborative) + "
    "(0.30 × Personality)"
)

print(
    "\nFINAL PERSONALITY-AWARE "
    "HYBRID SYSTEM COMPLETED!"
)