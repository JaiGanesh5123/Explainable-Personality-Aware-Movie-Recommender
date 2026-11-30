import pandas as pd
import numpy as np
import pickle

from sklearn.preprocessing import MinMaxScaler


# ============================================================
# 07 - PERSONALITY-AWARE RE-RANKING
# ============================================================

print("=" * 65)
print("PERSONALITY-AWARE HYBRID RECOMMENDATION")
print("=" * 65)


# ------------------------------------------------------------
# 1. PATHS
# ------------------------------------------------------------

PERSONALITY_PATH = (
    "dataset/personality/personality-isf2018/"
    "personality-data.csv"
)

PERSONALITY_RATINGS_PATH = (
    "dataset/personality/personality-isf2018/"
    "ratings.csv"
)

MOVIES_PATH = "dataset/clean_movies.csv"

PERSONALITY_MODEL_PATH = "models/personality_model.pkl"


# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

print("\n[1] Loading data...")

personality = pd.read_csv(PERSONALITY_PATH)
ratings = pd.read_csv(PERSONALITY_RATINGS_PATH)
movies = pd.read_csv(MOVIES_PATH)

personality.columns = personality.columns.str.strip()
ratings.columns = ratings.columns.str.strip()
movies.columns = movies.columns.str.strip()

print("Personality data:", personality.shape)
print("Ratings:", ratings.shape)
print("Movies:", movies.shape)


# ------------------------------------------------------------
# 3. LOAD PERSONALITY MODEL
# ------------------------------------------------------------

print("\n[2] Loading personality model...")

with open(PERSONALITY_MODEL_PATH, "rb") as file:
    personality_model_data = pickle.load(file)

personality_model = personality_model_data["model"]
traits = personality_model_data["traits"]

print("Personality model loaded successfully!")


# ------------------------------------------------------------
# 4. CLEAN DATA
# ------------------------------------------------------------

ratings["useri"] = ratings["useri"].astype(str)
personality["userid"] = personality["userid"].astype(str)

ratings["movie_id"] = pd.to_numeric(
    ratings["movie_id"],
    errors="coerce"
)

ratings["rating"] = pd.to_numeric(
    ratings["rating"],
    errors="coerce"
)

ratings = ratings.dropna(
    subset=["useri", "movie_id", "rating"]
)


# ------------------------------------------------------------
# 5. MERGE PERSONALITY + RATINGS
# ------------------------------------------------------------

print("\n[3] Preparing personality preference data...")

personality_ratings = ratings.merge(
    personality[["userid"] + traits],
    left_on="useri",
    right_on="userid",
    how="inner"
)

# Only movies available in our cleaned catalogue
personality_ratings = personality_ratings[
    personality_ratings["movie_id"].isin(
        movies["movieId"]
    )
]

print(
    "Usable personality ratings:",
    len(personality_ratings)
)


# ------------------------------------------------------------
# 6. CALCULATE PERSONALITY-GENRE PREFERENCES
# ------------------------------------------------------------

print("\n[4] Learning personality-genre preferences...")


# Create one row for every user-rating-genre combination
genre_rows = []

for _, row in personality_ratings.iterrows():

    movie = movies[
        movies["movieId"] == row["movie_id"]
    ]

    if movie.empty:
        continue

    genres = movie.iloc[0]["genres"]

    if pd.isna(genres):
        continue

    for genre in str(genres).split("|"):

        genre_rows.append({
            "useri": row["useri"],
            "rating": row["rating"],
            "genre": genre,
            "openness": row["openness"],
            "agreeableness": row["agreeableness"],
            "emotional_stability": row["emotional_stability"],
            "conscientiousness": row["conscientiousness"],
            "extraversion": row["extraversion"]
        })


genre_data = pd.DataFrame(genre_rows)

print(
    "Genre-rating records:",
    len(genre_data)
)


# ------------------------------------------------------------
# 7. CALCULATE PERSONALITY-GENRE ASSOCIATIONS
# ------------------------------------------------------------

print("\n[5] Calculating personality-genre associations...")

genre_profiles = {}

for genre, group in genre_data.groupby("genre"):

    # Average personality traits of users who rated
    # movies in this genre
    trait_means = group[traits].mean()

    # Average rating for this genre
    average_rating = group["rating"].mean()

    genre_profiles[genre] = {
        "traits": trait_means,
        "average_rating": average_rating
    }


print(
    "Genres learned:",
    len(genre_profiles)
)


# ------------------------------------------------------------
# 8. NORMALIZE PERSONALITY PROFILE
# ------------------------------------------------------------

def normalize_personality(profile):

    result = {}

    for trait in traits:

        value = profile[trait]

        # Personality scale is 1-7
        result[trait] = (value - 1) / 6

    return result


# ------------------------------------------------------------
# 9. CALCULATE PERSONALITY COMPATIBILITY
# ------------------------------------------------------------

def personality_movie_score(
    personality_profile,
    genres
):

    if not genres:
        return 0.0

    user_profile = normalize_personality(
        personality_profile
    )

    genre_scores = []

    for genre in genres:

        if genre not in genre_profiles:
            continue

        genre_traits = genre_profiles[genre]["traits"]

        # Convert genre personality profile to 0-1
        genre_profile = {
            trait: (genre_traits[trait] - 1) / 6
            for trait in traits
        }

        # Similarity between user personality
        # and personality profile associated
        # with the genre
        differences = []

        for trait in traits:

            differences.append(
                abs(
                    user_profile[trait]
                    -
                    genre_profile[trait]
                )
            )

        compatibility = 1 - np.mean(
            differences
        )

        genre_scores.append(
            compatibility
        )

    if not genre_scores:
        return 0.0

    return float(
        np.mean(genre_scores)
    )


# ------------------------------------------------------------
# 10. PERSONALITY-AWARE RE-RANKING
# ------------------------------------------------------------

def personality_rerank(
    recommendations,
    personality_profile,
    personality_weight=0.30
):

    results = recommendations.copy()

    personality_scores = []

    for _, movie in results.iterrows():

        genres = str(
            movie["genres"]
        ).split("|")

        score = personality_movie_score(
            personality_profile,
            genres
        )

        personality_scores.append(score)

    results["personality_score"] = (
        personality_scores
    )

    # Normalize existing hybrid score
    hybrid_scaler = MinMaxScaler()

    results["hybrid_normalized"] = (
        hybrid_scaler.fit_transform(
            results[["hybrid_score"]]
        ).flatten()
    )

    # Final score
    results["personality_aware_score"] = (
        (1 - personality_weight)
        *
        results["hybrid_normalized"]
        +
        personality_weight
        *
        results["personality_score"]
    )

    results = results.sort_values(
        "personality_aware_score",
        ascending=False
    )

    return results


# ------------------------------------------------------------
# 11. TEST PERSONALITY PROFILE
# ------------------------------------------------------------

print("\n[6] Testing personality-aware ranking...")


sample_personality = {
    "openness": 5.5,
    "agreeableness": 4.0,
    "emotional_stability": 4.5,
    "conscientiousness": 4.5,
    "extraversion": 3.5
}


# ------------------------------------------------------------
# 12. LOAD HYBRID MODEL FUNCTIONS
# ------------------------------------------------------------

print("\n[7] Generating hybrid recommendations...")

# Import functions from Module 05
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location(
    "hybrid_module",
    "05_HybridModel.py"
)

hybrid_module = module_from_spec(spec)

# Execute module
spec.loader.exec_module(hybrid_module)


hybrid_results = hybrid_module.hybrid_recommend(
    user_id=1,
    top_n=20,
    content_weight=0.5
)


if hybrid_results.empty:

    print("No hybrid recommendations available.")

else:

    final_results = personality_rerank(
        hybrid_results,
        sample_personality,
        personality_weight=0.30
    )

    print("\n" + "=" * 65)
    print("PERSONALITY-AWARE RECOMMENDATIONS")
    print("=" * 65)

    display_columns = [
        "movieId",
        "title",
        "genres",
        "hybrid_score",
        "personality_score",
        "personality_aware_score"
    ]

    print(
        final_results[
            display_columns
        ].head(10).to_string(index=False)
    )


print("\n" + "=" * 65)
print("PERSONALITY RE-RANKING COMPLETED")
print("=" * 65)