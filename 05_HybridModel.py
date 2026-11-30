import pandas as pd
import numpy as np
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


# ============================================================
# 05 - HYBRID RECOMMENDATION MODEL
# Content-Based + Collaborative Filtering
# ============================================================

print("=" * 60)
print("HYBRID MOVIE RECOMMENDATION MODEL")
print("=" * 60)


# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

MOVIES_PATH = "dataset/clean_movies.csv"
RATINGS_PATH = "dataset/clean_ratings.csv"
SVD_MODEL_PATH = "models/collaborative_svd.pkl"


print("\n[1] Loading datasets...")

movies = pd.read_csv(MOVIES_PATH)
ratings = pd.read_csv(RATINGS_PATH)

print("Movies loaded :", movies.shape)
print("Ratings loaded:", ratings.shape)


# ------------------------------------------------------------
# 2. LOAD TRAINED SVD MODEL
# ------------------------------------------------------------

print("\n[2] Loading trained SVD model...")

with open(SVD_MODEL_PATH, "rb") as file:
    svd_model = pickle.load(file)

print("SVD model loaded successfully!")


# ------------------------------------------------------------
# 3. PREPARE CONTENT FEATURES
# ------------------------------------------------------------

print("\n[3] Building TF-IDF content features...")

movies["genres"] = movies["genres"].fillna("")

tfidf = TfidfVectorizer(
    tokenizer=lambda x: x.split("|"),
    token_pattern=None
)

tfidf_matrix = tfidf.fit_transform(movies["genres"])

print("TF-IDF Matrix Shape:", tfidf_matrix.shape)


# ------------------------------------------------------------
# 4. CREATE USER CONTENT PROFILE
# ------------------------------------------------------------

def create_user_profile(user_id):
    """
    Creates a content preference profile for a user
    using movies rated by that user.
    """

    user_ratings = ratings[ratings["userId"] == user_id]

    if user_ratings.empty:
        return None

    # Keep movies present in our cleaned movie dataset
    user_ratings = user_ratings[
        user_ratings["movieId"].isin(movies["movieId"])
    ]

    if user_ratings.empty:
        return None

    # Get movie indices
    movie_indices = movies[
        movies["movieId"].isin(user_ratings["movieId"])
    ].index

    # Corresponding ratings
    rating_map = user_ratings.set_index("movieId")["rating"]

    weights = []

    for idx in movie_indices:
        movie_id = movies.loc[idx, "movieId"]
        weights.append(rating_map[movie_id])

    weights = np.array(weights)

    # Convert ratings into positive preference weights
    weights = weights - weights.min() + 0.1

    # Weighted content profile
    profile = np.average(
        tfidf_matrix[movie_indices].toarray(),
        axis=0,
        weights=weights
    )

    return profile.reshape(1, -1)


# ------------------------------------------------------------
# 5. CONTENT-BASED SCORES
# ------------------------------------------------------------

def get_content_scores(user_id):

    profile = create_user_profile(user_id)

    if profile is None:
        return None

    scores = cosine_similarity(
        profile,
        tfidf_matrix
    ).flatten()

    return scores


# ------------------------------------------------------------
# 6. COLLABORATIVE FILTERING SCORES
# ------------------------------------------------------------

def get_cf_scores(user_id):

    scores = []

    for movie_id in movies["movieId"]:

        prediction = svd_model.predict(
            user_id,
            movie_id
        )

        scores.append(prediction.est)

    return np.array(scores)


# ------------------------------------------------------------
# 7. HYBRID RECOMMENDATION
# ------------------------------------------------------------

def hybrid_recommend(
    user_id,
    top_n=10,
    content_weight=0.5
):

    print("\nGenerating recommendations...")
    print("User ID:", user_id)

    content_scores = get_content_scores(user_id)

    if content_scores is None:
        print("User has no usable rating history.")
        return pd.DataFrame()

    cf_scores = get_cf_scores(user_id)

    # --------------------------------------------------------
    # Normalize scores
    # --------------------------------------------------------

    scaler = MinMaxScaler()

    content_normalized = scaler.fit_transform(
        content_scores.reshape(-1, 1)
    ).flatten()

    cf_normalized = scaler.fit_transform(
        cf_scores.reshape(-1, 1)
    ).flatten()

    # --------------------------------------------------------
    # Hybrid score
    # --------------------------------------------------------

    cf_weight = 1 - content_weight

    hybrid_scores = (
        content_weight * content_normalized
        +
        cf_weight * cf_normalized
    )

    # --------------------------------------------------------
    # Create result dataframe
    # --------------------------------------------------------

    recommendations = movies.copy()

    recommendations["content_score"] = content_scores
    recommendations["content_normalized"] = content_normalized

    recommendations["cf_score"] = cf_scores
    recommendations["cf_normalized"] = cf_normalized

    recommendations["hybrid_score"] = hybrid_scores

    # --------------------------------------------------------
    # Remove movies already rated by user
    # --------------------------------------------------------

    watched_movies = set(
        ratings.loc[
            ratings["userId"] == user_id,
            "movieId"
        ]
    )

    recommendations = recommendations[
        ~recommendations["movieId"].isin(watched_movies)
    ]

    # --------------------------------------------------------
    # Sort by hybrid score
    # --------------------------------------------------------

    recommendations = recommendations.sort_values(
        "hybrid_score",
        ascending=False
    )

    return recommendations.head(top_n)


# ------------------------------------------------------------
# 8. TEST THE HYBRID MODEL
# ------------------------------------------------------------

if __name__ == "__main__":

    # Change this to another user if needed
    TEST_USER_ID = 1

    results = hybrid_recommend(
        user_id=TEST_USER_ID,
        top_n=10,
        content_weight=0.5
    )

    print("\n" + "=" * 60)
    print("TOP HYBRID RECOMMENDATIONS")
    print("=" * 60)

    if results.empty:

        print("No recommendations generated.")

    else:

        display_columns = [
            "movieId",
            "title",
            "genres",
            "content_score",
            "cf_score",
            "hybrid_score"
        ]

        print(
            results[display_columns].to_string(
                index=False
            )
        )

    print("\n" + "=" * 60)
    print("HYBRID MODEL COMPLETED")
    print("=" * 60)