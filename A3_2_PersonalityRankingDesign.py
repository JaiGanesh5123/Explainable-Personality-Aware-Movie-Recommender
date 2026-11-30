import os
import pickle
import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler


# ============================================================
# A3.2 — FINAL PERSONALITY-AWARE RANKING ARCHITECTURE
# ============================================================

print("=" * 75)
print("A3.2 — PERSONALITY-AWARE RANKING ARCHITECTURE")
print("=" * 75)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n[1] Loading datasets...")

movies = pd.read_csv("dataset/clean_movies.csv")
ratings = pd.read_csv("dataset/clean_ratings.csv")

personality = pd.read_csv(
    "dataset/personality/personality-isf2018/personality-data.csv"
)

personality_ratings = pd.read_csv(
    "dataset/personality/personality-isf2018/ratings.csv"
)

movies.columns = movies.columns.str.strip()
ratings.columns = ratings.columns.str.strip()
personality.columns = personality.columns.str.strip()
personality_ratings.columns = personality_ratings.columns.str.strip()

print(f"Movies                    : {len(movies):,}")
print(f"MovieLens ratings         : {len(ratings):,}")
print(f"Personality profiles      : {len(personality):,}")
print(f"Personality ratings       : {len(personality_ratings):,}")


# ============================================================
# 2. PERSONALITY FEATURES
# ============================================================

trait_columns = [
    "openness",
    "agreeableness",
    "emotional_stability",
    "conscientiousness",
    "extraversion"
]

genre_columns = [
    "Action",
    "Adventure",
    "Animation",
    "Children",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "IMAX",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western"
]

print("\n[2] Personality architecture")
print("-" * 75)
print("Core personality representation:")
print("  • Openness")
print("  • Agreeableness")
print("  • Emotional Stability")
print("  • Conscientiousness")
print("  • Extraversion")

print("\nMovie representation:")
print("  • Genome-based semantic representation")
print("  • 50 PCA components")


# ============================================================
# 3. LOAD FINAL PERSONALITY MODEL
# ============================================================

model_path = "models/personality_movie_model.pkl"

if not os.path.exists(model_path):
    print("\nWARNING:")
    print(f"{model_path} was not found.")
    print(
        "This script defines the ranking architecture but cannot "
        "generate personality predictions until the final A2 model "
        "is saved."
    )
else:

    with open(model_path, "rb") as f:
        personality_model = pickle.load(f)

    print("\n[3] Personality model loaded successfully.")


# ============================================================
# 4. PERSONALITY PROFILE NORMALIZATION
# ============================================================

print("\n[4] Personality profile processing")
print("-" * 75)

trait_scaler = MinMaxScaler(feature_range=(0, 1))

trait_scaler.fit(
    personality[trait_columns]
)

print("Big Five traits normalized to [0, 1].")


# ============================================================
# 5. PERSONALITY COMPATIBILITY FUNCTION
# ============================================================

def personality_profile_vector(user_id):
    """
    Retrieve one Big Five personality profile.

    The user_id here refers ONLY to a Personality-2018 profile.
    It is not treated as a MovieLens user ID.
    """

    profile = personality[
        personality["userid"].astype(str) == str(user_id)
    ]

    if len(profile) == 0:
        raise ValueError(
            f"Personality profile '{user_id}' not found."
        )

    profile = profile.iloc[0]

    values = profile[trait_columns].astype(float).values.reshape(1, -1)

    normalized = trait_scaler.transform(values)[0]

    return normalized


# ============================================================
# 6. RANKING ARCHITECTURE
# ============================================================

print("\n[5] Final ranking architecture")
print("-" * 75)

architecture = """

                    USER CONTEXT
                         |
             +-----------+-----------+
             |                       |
      Behavioral Profile       Personality Profile
             |                       |
             v                       v
      Content Model          Personality Model
             |                       |
             +-----------+-----------+
                         |
                         v
                Candidate Generation
                         |
                         v
                  Hybrid Ranking
                         |
                         v
             Personality-Aware Reranking
                         |
                         v
                 Final Top-K List
                         |
                         v
                  Explainability
                         |
                         v
                  User Feedback
                         |
                         v
              Updated Behavioral State
"""

print(architecture)


# ============================================================
# 7. SCORE DEFINITION
# ============================================================

print("[6] Score formulation")
print("-" * 75)

print("""
Candidate Score:

HybridScore =
    ContentScore
    +
    CollaborativeFilteringScore

PersonalityScore =
    predicted preference of the user's
    Big Five profile for the movie

Final Ranking Score:

FinalScore =
    α × HybridScore
    +
    β × PersonalityScore

where:

    α + β = 1

The values of α and β will be selected through
offline validation rather than arbitrarily claiming
that one fixed weighting is optimal.
""")


# ============================================================
# 8. WEIGHT SEARCH DESIGN
# ============================================================

weights = [
    (0.90, 0.10),
    (0.80, 0.20),
    (0.70, 0.30),
    (0.60, 0.40),
    (0.50, 0.50),
    (0.40, 0.60),
    (0.30, 0.70),
    (0.20, 0.80),
    (0.10, 0.90)
]

print("[7] Candidate weighting configurations")
print("-" * 75)

for alpha, beta in weights:
    print(
        f"Hybrid = {alpha:.2f} | "
        f"Personality = {beta:.2f}"
    )


# ============================================================
# 9. EXPLAINABILITY ARCHITECTURE
# ============================================================

print("\n[8] Explainability design")
print("-" * 75)

explanation_rules = {
    "behavioral": (
        "Recommended based on your previous movie preferences "
        "and similar viewing behavior."
    ),

    "content": (
        "Recommended because its movie characteristics are "
        "similar to movies you have preferred."
    ),

    "personality": (
        "Recommended because its movie characteristics align "
        "with your personality preference profile."
    ),

    "hybrid": (
        "Recommended using a combination of behavioral and "
        "personality-based preferences."
    )
}

for key, value in explanation_rules.items():
    print(f"{key.upper():15s}: {value}")


# ============================================================
# 10. ARCHITECTURE DECISION
# ============================================================

decision = """
A3.2 FINAL PERSONALITY-AWARE RANKING DECISION

1. Candidate movies are generated from the behavioral
   recommendation layer.

2. The behavioral layer combines:
      - Content-Based Recommendation
      - Collaborative Filtering

3. Personality is treated as an additional contextual
   signal rather than replacing behavioral recommendation.

4. Personality preference is predicted using the Big Five
   personality representation and movie-level genome features.

5. Personality-2018 user IDs are never mapped to MovieLens
   user IDs.

6. The common movieId is used only as a movie-level bridge.

7. The final ranking combines:
      Hybrid Recommendation Score
      +
      Personality Preference Score

8. The relative weights of the two components should be
   selected experimentally using offline validation.

9. The final system produces explanations based on:
      - behavioral preference
      - movie/content characteristics
      - personality preference

10. User feedback represents delayed interaction feedback
    that can update the behavioral component in future
    recommendation cycles.
"""

os.makedirs("models", exist_ok=True)

with open(
    "models/A3_2_PersonalityRankingArchitecture.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(decision)


print("\n" + "=" * 75)
print("A3.2 ARCHITECTURE LOCKED")
print("=" * 75)

print("\nSaved:")
print("models/A3_2_PersonalityRankingArchitecture.txt")

print("\nNext:")
print("A3.3 — Implement the final Genome-PCA personality model")
print("and connect it to the ranking pipeline.")