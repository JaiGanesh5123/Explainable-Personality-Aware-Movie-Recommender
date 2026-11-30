import pandas as pd
import numpy as np
import pickle
import os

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

print("Personality model loaded successfully!")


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

print("\nBuilding content-based features...")

movies["genres"] = movies["genres"].fillna("")

genre_text = movies["genres"].str.replace("|", " ", regex=False)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

tfidf = TfidfVectorizer()

tfidf_matrix = tfidf.fit_transform(genre_text)

print("TF-IDF matrix:", tfidf_matrix.shape)


# ============================================================
# 6. FUNCTION: GET CONTENT SCORES
# ============================================================

def get_content_scores(user_id):

    user_ratings = ratings[
        ratings["userId"] == user_id
    ]

    if len(user_ratings) == 0:
        return pd.Series(
            0.0,
            index=movies["movieId"]
        )

    rated_movie_ids = set(
        user_ratings["movieId"]
    )

    rated_indices = movies[
        movies["movieId"].isin(rated_movie_ids)
    ].index

    if len(rated_indices) == 0:
        return pd.Series(
            0.0,
            index=movies["movieId"]
        )

    # Weight movie profiles according to ratings
    user_profile = np.zeros(
        tfidf_matrix.shape[1]
    )

    rating_lookup = dict(
        zip(
            user_ratings["movieId"],
            user_ratings["rating"]
        )
    )

    for idx in rated_indices:

        movie_id = movies.loc[idx, "movieId"]

        rating_value = rating_lookup.get(
            movie_id,
            0
        )

        user_profile += (
            tfidf_matrix[idx].toarray()[0]
            * rating_value
        )

    scores = cosine_similarity(
        tfidf_matrix,
        user_profile.reshape(1, -1)
    ).flatten()

    return pd.Series(
        scores,
        index=movies["movieId"]
    )


# ============================================================
# 7. FUNCTION: GET COLLABORATIVE SCORES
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
# 8. FUNCTION: GET PERSONALITY PROFILE
# ============================================================

def get_personality_profile(user_id):

    profile = personality[
        personality["userid"] == user_id
    ]

    if len(profile) == 0:

        print(
            f"\nPersonality profile not found for user {user_id}."
        )

        print(
            "Using average personality profile."
        )

        return personality[
            trait_columns
        ].mean()

    return profile.iloc[0][
        trait_columns
    ]


# ============================================================
# 9. FUNCTION: GET PERSONALITY MOVIE SCORES
# ============================================================

def get_personality_scores(user_id):

    profile = get_personality_profile(
        user_id
    )

    rows = []

    for _, movie in movies.iterrows():

        row = {}

        # Personality traits
        for trait in trait_columns:

            row[trait] = profile[trait]

        # Movie genres
        movie_genres = movie["genres"].split("|")

        for genre in genre_columns:

            row[genre] = (
                1
                if genre in movie_genres
                else 0
            )

        rows.append(row)

    personality_features = pd.DataFrame(
        rows
    )

    personality_features = (
        personality_features[model_features]
    )

    scores = personality_model.predict(
        personality_features
    )

    return pd.Series(
        scores,
        index=movies["movieId"]
    )


# ============================================================
# 10. NORMALIZATION FUNCTION
# ============================================================

def normalize_scores(scores):

    scaler = MinMaxScaler()

    values = scores.values.reshape(-1, 1)

    normalized = scaler.fit_transform(
        values
    ).flatten()

    return pd.Series(
        normalized,
        index=scores.index
    )


# ============================================================
# 11. FINAL PERSONALITY-AWARE HYBRID
# ============================================================

def personality_hybrid_recommend(
    user_id,
    top_n=10,
    hybrid_weight=0.70,
    personality_weight=0.30
):

    print(
        f"\nGenerating recommendations for User {user_id}..."
    )

    # --------------------------------------------------------
    # Content
    # --------------------------------------------------------

    content_scores = get_content_scores(
        user_id
    )

    # --------------------------------------------------------
    # Collaborative Filtering
    # --------------------------------------------------------

    cf_scores = get_cf_scores(
        user_id
    )

    # --------------------------------------------------------
    # Personality
    # --------------------------------------------------------

    personality_scores = get_personality_scores(
        user_id
    )

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    content_norm = normalize_scores(
        content_scores
    )

    cf_norm = normalize_scores(
        cf_scores
    )

    personality_norm = normalize_scores(
        personality_scores
    )

    # --------------------------------------------------------
    # Hybrid Score
    # --------------------------------------------------------

    hybrid_score = (
        0.50 * content_norm
        +
        0.50 * cf_norm
    )

    # --------------------------------------------------------
    # Final Score
    # --------------------------------------------------------

    final_score = (
        hybrid_weight * hybrid_score
        +
        personality_weight * personality_norm
    )

    # --------------------------------------------------------
    # Result DataFrame
    # --------------------------------------------------------

    result = movies[
        ["movieId", "title", "genres"]
    ].copy()

    result["content_score"] = (
        content_norm.values
    )

    result["cf_score"] = (
        cf_norm.values
    )

    result["hybrid_score"] = (
        hybrid_score.values
    )

    result["personality_score"] = (
        personality_norm.values
    )

    result["final_score"] = (
        final_score.values
    )

    # --------------------------------------------------------
    # Remove already watched movies
    # --------------------------------------------------------

    watched_movies = set(
        ratings[
            ratings["userId"] == user_id
        ]["movieId"]
    )

    result = result[
        ~result["movieId"].isin(
            watched_movies
        )
    ]

    # --------------------------------------------------------
    # Sort
    # --------------------------------------------------------

    result = result.sort_values(
        "final_score",
        ascending=False
    )

    return result.head(
        top_n
    )


# ============================================================
# 12. TEST
# ============================================================

print("\n============================================")
print("PERSONALITY-AWARE HYBRID RECOMMENDER")
print("============================================")

USER_ID = "8e7cebf9a234c064b75016249f2ac65e"

recommendations = personality_hybrid_recommend(
    user_id=USER_ID,
    top_n=10,
    hybrid_weight=0.70,
    personality_weight=0.30
)

print("\nTop Recommendations:")
print(
    recommendations.to_string(
        index=False
    )
)


# ============================================================
# 13. SAVE SAMPLE RESULTS
# ============================================================

os.makedirs(
    "models",
    exist_ok=True
)

recommendations.to_csv(
    "models/personality_hybrid_results.csv",
    index=False
)

print(
    "\nResults saved:"
)

print(
    "models/personality_hybrid_results.csv"
)

print(
    "\nPERSONALITY-AWARE HYBRID MODEL COMPLETED!"
)