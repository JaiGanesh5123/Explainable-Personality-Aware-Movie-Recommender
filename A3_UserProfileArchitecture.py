import pandas as pd
import os

print("=" * 70)
print("A3 — USER / PROFILE ARCHITECTURE VALIDATION")
print("=" * 70)

# ---------------------------------------------------------
# 1. Load datasets
# ---------------------------------------------------------

movies = pd.read_csv("dataset/clean_movies.csv")
ratings = pd.read_csv("dataset/clean_ratings.csv")

personality = pd.read_csv(
    "dataset/personality/personality-isf2018/personality-data.csv"
)

personality_ratings = pd.read_csv(
    "dataset/personality/personality-isf2018/ratings.csv"
)

# Remove accidental spaces from column names
personality.columns = personality.columns.str.strip()
personality_ratings.columns = personality_ratings.columns.str.strip()

# ---------------------------------------------------------
# 2. MovieLens behavioral profile
# ---------------------------------------------------------

movielens_users = ratings["userId"].nunique()
movielens_movies = ratings["movieId"].nunique()

print("\n[1] MOVIELENS BEHAVIORAL PROFILE")
print("-" * 70)
print(f"Unique MovieLens users       : {movielens_users:,}")
print(f"Unique rated movies          : {movielens_movies:,}")

# ---------------------------------------------------------
# 3. Personality profile
# ---------------------------------------------------------

personality_users = personality["userid"].nunique()
personality_movies = personality_ratings["movie_id"].nunique()

print("\n[2] PERSONALITY PROFILE")
print("-" * 70)
print(f"Personality profiles         : {personality_users:,}")
print(f"Personality-rated movies     : {personality_movies:,}")

# ---------------------------------------------------------
# 4. Common movie bridge
# ---------------------------------------------------------

movie_overlap = set(movies["movieId"]).intersection(
    set(personality_ratings["movie_id"])
)

print("\n[3] MOVIE-LEVEL BRIDGE")
print("-" * 70)
print(f"Common movie IDs             : {len(movie_overlap):,}")

# ---------------------------------------------------------
# 5. USER ID CHECK
# ---------------------------------------------------------

ml_user_sample = ratings["userId"].head(5).tolist()
personality_user_sample = personality["userid"].head(5).tolist()

print("\n[4] USER ID ARCHITECTURE CHECK")
print("-" * 70)

print("MovieLens user ID examples:")
print(ml_user_sample)

print("\nPersonality user ID examples:")
print(personality_user_sample)

print("\nIMPORTANT:")
print("MovieLens user IDs and Personality-2018 user IDs")
print("must NOT be treated as the same user identity.")

# ---------------------------------------------------------
# 6. Final architecture
# ---------------------------------------------------------

print("\n[5] LOCKED USER PROFILE ARCHITECTURE")
print("-" * 70)

print("""
LAYER 1 — BEHAVIORAL PROFILE
    MovieLens user history
            |
            +--> Content-Based Model
            |
            +--> Collaborative Filtering
            |
            +--> Hybrid Candidate Generation

LAYER 2 — PERSONALITY CONTEXT
    Big Five personality profile
            |
            +--> Personality-Movie Model
            |
            +--> Personality Preference Score

LAYER 3 — PERSONALIZED RANKING
    Hybrid recommendation score
                +
    Personality compatibility score
                |
                v
       Personality-Aware Ranking

LAYER 4 — EXPLAINABILITY
    Recommendation
         |
         +--> Behavioral reason
         +--> Personality reason
         +--> Movie/content reason

LAYER 5 — FEEDBACK
    User interaction / rating
         |
         v
    Updated behavioral context
""")

# ---------------------------------------------------------
# 7. Research evaluation architecture
# ---------------------------------------------------------

print("\n[6] RESEARCH EVALUATION RULE")
print("-" * 70)

print("""
MovieLens:
    Used for behavioral recommendation evaluation.

Personality-2018:
    Used for personality-aware preference modeling
    and personality component evaluation.

Integration:
    A prototype/app user may have BOTH:
        - behavioral history
        - personality profile

    However, this does NOT claim that a MovieLens user
    and a Personality-2018 user are the same real person.
""")

# ---------------------------------------------------------
# 8. Save architecture decision
# ---------------------------------------------------------

output = """
A3 USER / PROFILE ARCHITECTURE DECISION

1. MovieLens user history is treated as the behavioral profile.
2. Personality-2018 Big Five traits are treated as personality context.
3. MovieLens user IDs and Personality-2018 hashed user IDs are NOT mapped.
4. Movie IDs provide the common movie-level bridge between datasets.
5. MovieLens supports content-based, collaborative, and hybrid recommendation.
6. Personality-2018 supports personality-aware preference modeling.
7. The final prototype combines behavioral context and personality context
   at the ranking stage.
8. Offline evaluation keeps dataset-specific identities separate.
9. This avoids falsely claiming cross-dataset user identity.
10. The architecture supports the delayed-feedback recommendation context:
    recommendation -> interaction/feedback -> updated behavioral context.
"""

os.makedirs("models", exist_ok=True)

with open("models/A3_UserProfileArchitecture.txt", "w", encoding="utf-8") as f:
    f.write(output)

print("\nArchitecture decision saved:")
print("models/A3_UserProfileArchitecture.txt")

print("\n" + "=" * 70)
print("A3 COMPLETED")
print("=" * 70)