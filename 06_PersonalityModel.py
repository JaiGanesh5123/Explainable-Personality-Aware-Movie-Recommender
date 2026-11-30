import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ============================================================
# 06 - PERSONALITY-AWARE MOVIE PREFERENCE MODEL
# ============================================================

print("=" * 65)
print("PERSONALITY-AWARE MOVIE PREFERENCE MODEL")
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

MODEL_PATH = "models/personality_model.pkl"


# ------------------------------------------------------------
# 2. LOAD PERSONALITY DATA
# ------------------------------------------------------------

print("\n[1] Loading personality data...")

personality = pd.read_csv(PERSONALITY_PATH)
ratings = pd.read_csv(PERSONALITY_RATINGS_PATH)
movies = pd.read_csv(MOVIES_PATH)

# Remove accidental spaces from column names
personality.columns = personality.columns.str.strip()
ratings.columns = ratings.columns.str.strip()
movies.columns = movies.columns.str.strip()

print("Personality profiles:", personality.shape)
print("Personality ratings :", ratings.shape)
print("Movies              :", movies.shape)


# ------------------------------------------------------------
# 3. SELECT PERSONALITY TRAITS
# ------------------------------------------------------------

traits = [
    "openness",
    "agreeableness",
    "emotional_stability",
    "conscientiousness",
    "extraversion"
]

print("\n[2] Personality traits:")
for trait in traits:
    print("   -", trait)


# ------------------------------------------------------------
# 4. PREPARE RATINGS
# ------------------------------------------------------------

print("\n[3] Preparing personality-rating data...")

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
# 5. MERGE PERSONALITY WITH RATINGS
# ------------------------------------------------------------

print("\n[4] Merging personality profiles with ratings...")

personality_ratings = ratings.merge(
    personality[["userid"] + traits],
    left_on="useri",
    right_on="userid",
    how="inner"
)

print(
    "Merged personality-rating records:",
    personality_ratings.shape
)


# ------------------------------------------------------------
# 6. MERGE MOVIE INFORMATION
# ------------------------------------------------------------

print("\n[5] Connecting movie information...")

movies_small = movies[
    ["movieId", "title", "genres"]
].copy()

movies_small["movieId"] = pd.to_numeric(
    movies_small["movieId"],
    errors="coerce"
)

personality_ratings = personality_ratings.merge(
    movies_small,
    left_on="movie_id",
    right_on="movieId",
    how="inner"
)

print(
    "Records after movie matching:",
    personality_ratings.shape
)


# ------------------------------------------------------------
# 7. CHECK DATA
# ------------------------------------------------------------

print("\n[6] Dataset summary:")

print(
    "Unique personality users:",
    personality_ratings["useri"].nunique()
)

print(
    "Unique movies:",
    personality_ratings["movie_id"].nunique()
)

print(
    "Total usable ratings:",
    len(personality_ratings)
)


# ------------------------------------------------------------
# 8. CREATE FEATURES
# ------------------------------------------------------------

X = personality_ratings[traits]

y = personality_ratings["rating"]


# ------------------------------------------------------------
# 9. TRAIN / TEST SPLIT
# ------------------------------------------------------------

print("\n[7] Creating train/test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training records:", len(X_train))
print("Testing records :", len(X_test))


# ------------------------------------------------------------
# 10. TRAIN PERSONALITY MODEL
# ------------------------------------------------------------

print("\n[8] Training personality model...")

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

print("Personality model trained successfully!")


# ------------------------------------------------------------
# 11. EVALUATE
# ------------------------------------------------------------

print("\n[9] Evaluating personality model...")

predictions = model.predict(X_test)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

mae = mean_absolute_error(
    y_test,
    predictions
)

print("\nPersonality Model Results")
print("-" * 40)
print(f"RMSE: {rmse:.4f}")
print(f"MAE : {mae:.4f}")


# ------------------------------------------------------------
# 12. PERSONALITY FEATURE IMPORTANCE
# ------------------------------------------------------------

print("\n[10] Personality trait importance:")

importance = pd.DataFrame({
    "Trait": traits,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print(
    importance.to_string(index=False)
)


# ------------------------------------------------------------
# 13. SAVE MODEL
# ------------------------------------------------------------

print("\n[11] Saving personality model...")

with open(MODEL_PATH, "wb") as file:
    pickle.dump(
        {
            "model": model,
            "traits": traits
        },
        file
    )

print(
    f"Model saved successfully: {MODEL_PATH}"
)


# ------------------------------------------------------------
# 14. TEST PERSONALITY PROFILE
# ------------------------------------------------------------

print("\n[12] Testing sample personality profile...")

sample_profile = pd.DataFrame([
    {
        "openness": 5.5,
        "agreeableness": 4.0,
        "emotional_stability": 4.5,
        "conscientiousness": 4.5,
        "extraversion": 3.5
    }
])

sample_prediction = model.predict(
    sample_profile
)[0]

print(
    "Sample personality profile predicted rating:",
    round(sample_prediction, 3)
)


print("\n" + "=" * 65)
print("PERSONALITY MODEL COMPLETED")
print("=" * 65)