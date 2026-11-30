import pandas as pd
import numpy as np
import pickle
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ============================================================
# 1. PATHS
# ============================================================

PERSONALITY_PATH = "dataset/personality/personality-isf2018/personality-data.csv"
RATINGS_PATH = "dataset/personality/personality-isf2018/ratings.csv"
MOVIES_PATH = "dataset/clean_movies.csv"

MODEL_PATH = "models/personality_movie_model.pkl"


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLoading personality dataset...")

personality = pd.read_csv(PERSONALITY_PATH)
ratings = pd.read_csv(RATINGS_PATH)
movies = pd.read_csv(MOVIES_PATH)

personality.columns = personality.columns.str.strip()
ratings.columns = ratings.columns.str.strip()
movies.columns = movies.columns.str.strip()

print("Personality profiles:", personality.shape)
print("Personality ratings:", ratings.shape)
print("Movies:", movies.shape)


# ============================================================
# 3. SELECT PERSONALITY FEATURES
# ============================================================

trait_columns = [
    "openness",
    "agreeableness",
    "emotional_stability",
    "conscientiousness",
    "extraversion"
]

personality_features = personality[
    ["userid"] + trait_columns
].copy()

ratings = ratings[
    ["useri", "movie_id", "rating"]
].copy()

ratings = ratings.rename(
    columns={"useri": "userid"}
)


# ============================================================
# 4. MERGE PERSONALITY + RATINGS
# ============================================================

print("\nMerging personality profiles with ratings...")

data = ratings.merge(
    personality_features,
    on="userid",
    how="inner"
)

print("Merged records:", data.shape)


# ============================================================
# 5. MERGE MOVIE INFORMATION
# ============================================================

data = data.merge(
    movies[["movieId", "title", "genres"]],
    left_on="movie_id",
    right_on="movieId",
    how="inner"
)

print("Records after movie matching:", data.shape)


# ============================================================
# 6. REMOVE UNKNOWN GENRES
# ============================================================

data = data[
    data["genres"].notna() &
    (data["genres"] != "(no genres listed)")
].copy()

print("Usable records:", len(data))
print("Unique users:", data["userid"].nunique())
print("Unique movies:", data["movie_id"].nunique())


# ============================================================
# 7. CREATE GENRE FEATURES
# ============================================================

print("\nCreating movie genre features...")

# Split genres into individual genres
genre_matrix = data["genres"].str.get_dummies(sep="|")

print("Number of genre features:", genre_matrix.shape[1])
print("Genres:", list(genre_matrix.columns))


# ============================================================
# 8. CREATE MODEL DATA
# ============================================================

X_traits = data[trait_columns].reset_index(drop=True)

X_genres = genre_matrix.reset_index(drop=True)

X = pd.concat(
    [X_traits, X_genres],
    axis=1
)

y = data["rating"].reset_index(drop=True)

groups = data["userid"].reset_index(drop=True)


print("\nFeature matrix:", X.shape)
print("Target:", y.shape)


# ============================================================
# 9. USER-LEVEL TRAIN / TEST SPLIT
# ============================================================

print("\nCreating user-level train/test split...")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print(
    "Training users:",
    groups.iloc[train_idx].nunique()
)

print(
    "Testing users:",
    groups.iloc[test_idx].nunique()
)


# ============================================================
# 10. TRAIN PERSONALITY-MOVIE MODEL
# ============================================================

print("\nTraining Personality-Movie Preference Model...")

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=18,
    min_samples_leaf=8,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training completed!")


# ============================================================
# 11. EVALUATION
# ============================================================

print("\nEvaluating model...")

predictions = model.predict(X_test)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

mae = mean_absolute_error(
    y_test,
    predictions
)

print("\n========================================")
print("PERSONALITY-MOVIE MODEL RESULTS")
print("========================================")
print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")
print("========================================")


# ============================================================
# 12. FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print("\nTop Feature Importances:")

print(
    importance.head(15).to_string(index=False)
)


# ============================================================
# 13. SAVE MODEL
# ============================================================

model_data = {
    "model": model,
    "features": list(X.columns),
    "trait_columns": trait_columns,
    "genre_columns": list(X_genres.columns)
}

os.makedirs("models", exist_ok=True)

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model_data, f)

print("\nModel saved successfully:")
print(MODEL_PATH)


# ============================================================
# 14. TEST PERSONALITY PROFILES
# ============================================================

print("\nTesting different personality profiles...")

# Example profiles using the dataset's 1-7 scale

profiles = {
    "High Openness": {
        "openness": 7,
        "agreeableness": 4,
        "emotional_stability": 4,
        "conscientiousness": 4,
        "extraversion": 4
    },

    "High Extraversion": {
        "openness": 4,
        "agreeableness": 4,
        "emotional_stability": 4,
        "conscientiousness": 4,
        "extraversion": 7
    },

    "High Conscientiousness": {
        "openness": 4,
        "agreeableness": 4,
        "emotional_stability": 4,
        "conscientiousness": 7,
        "extraversion": 4
    }
}


# Pick a small set of movies for demonstration
demo_movies = movies[
    movies["genres"].notna() &
    (movies["genres"] != "(no genres listed)")
].head(10).copy()


for profile_name, profile in profiles.items():

    profile_rows = []

    for _, movie in demo_movies.iterrows():

        row = {}

        # Personality traits
        for trait in trait_columns:
            row[trait] = profile[trait]

        # Genre features
        movie_genres = movie["genres"].split("|")

        for genre in X_genres.columns:
            row[genre] = 1 if genre in movie_genres else 0

        profile_rows.append(row)

    profile_X = pd.DataFrame(profile_rows)

    profile_X = profile_X[X.columns]

    scores = model.predict(profile_X)

    result = demo_movies[
        ["movieId", "title", "genres"]
    ].copy()

    result["personality_rating"] = scores

    result = result.sort_values(
        "personality_rating",
        ascending=False
    )

    print("\n----------------------------------------")
    print(profile_name)
    print("----------------------------------------")

    print(
        result.head(5).to_string(index=False)
    )


print("\nPERSONALITY-MOVIE MODEL COMPLETED!")