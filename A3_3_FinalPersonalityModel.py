import os
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ============================================================
# A3.3 — FINAL GENOME-PCA PERSONALITY MODEL
# ============================================================

print("=" * 75)
print("A3.3 — FINAL GENOME-PCA PERSONALITY MODEL")
print("=" * 75)


# ============================================================
# 1. PATHS
# ============================================================

MOVIES_PATH = "dataset/clean_movies.csv"
PERSONALITY_PATH = (
    "dataset/personality/personality-isf2018/personality-data.csv"
)
PERSONALITY_RATINGS_PATH = (
    "dataset/personality/personality-isf2018/ratings.csv"
)
GENOME_SCORES_PATH = "dataset/genome-scores.csv"
GENOME_TAGS_PATH = "dataset/genome-tags.csv"

MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n[1] Loading datasets...")
print("-" * 75)

movies = pd.read_csv(MOVIES_PATH)

personality = pd.read_csv(PERSONALITY_PATH)
personality_ratings = pd.read_csv(PERSONALITY_RATINGS_PATH)

genome_scores = pd.read_csv(GENOME_SCORES_PATH)
genome_tags = pd.read_csv(GENOME_TAGS_PATH)

movies.columns = movies.columns.str.strip()
personality.columns = personality.columns.str.strip()
personality_ratings.columns = personality_ratings.columns.str.strip()
genome_scores.columns = genome_scores.columns.str.strip()
genome_tags.columns = genome_tags.columns.str.strip()

print(f"Clean movies              : {len(movies):,}")
print(f"Personality profiles      : {len(personality):,}")
print(f"Personality ratings       : {len(personality_ratings):,}")
print(f"Genome scores             : {len(genome_scores):,}")
print(f"Genome tags               : {len(genome_tags):,}")


# ============================================================
# 3. PERSONALITY FEATURES
# ============================================================

TRAITS = [
    "openness",
    "agreeableness",
    "emotional_stability",
    "conscientiousness",
    "extraversion"
]

print("\n[2] Personality representation")
print("-" * 75)

print("Big Five features:")
for trait in TRAITS:
    print(f"  • {trait}")


# ============================================================
# 4. PREPARE PERSONALITY RATINGS
# ============================================================

print("\n[3] Preparing personality ratings...")
print("-" * 75)

# Keep only required columns
personality_ratings = personality_ratings[
    ["useri", "movie_id", "rating"]
].copy()

personality = personality[
    ["userid"] + TRAITS
].copy()

# Make IDs strings so hashed IDs remain intact
personality["userid"] = personality["userid"].astype(str)
personality_ratings["useri"] = personality_ratings["useri"].astype(str)

# Numeric conversion
personality_ratings["movie_id"] = pd.to_numeric(
    personality_ratings["movie_id"],
    errors="coerce"
)

personality_ratings["rating"] = pd.to_numeric(
    personality_ratings["rating"],
    errors="coerce"
)

for trait in TRAITS:
    personality[trait] = pd.to_numeric(
        personality[trait],
        errors="coerce"
    )

personality_ratings = personality_ratings.dropna(
    subset=["useri", "movie_id", "rating"]
)

personality = personality.dropna(subset=TRAITS)


# ============================================================
# 5. MERGE PERSONALITY + RATINGS
# ============================================================

print("Merging personality profiles with ratings...")

data = personality_ratings.merge(
    personality,
    left_on="useri",
    right_on="userid",
    how="inner"
)

print(f"Merged records            : {len(data):,}")
print(f"Unique users              : {data['userid'].nunique():,}")
print(f"Unique movies             : {data['movie_id'].nunique():,}")


# ============================================================
# 6. RESTRICT TO CLEAN MOVIES
# ============================================================

clean_movie_ids = set(movies["movieId"])

data = data[
    data["movie_id"].isin(clean_movie_ids)
].copy()

print("\nAfter clean-movie matching:")
print(f"Records                   : {len(data):,}")
print(f"Users                     : {data['userid'].nunique():,}")
print(f"Movies                    : {data['movie_id'].nunique():,}")


# ============================================================
# 7. BUILD GENOME MATRIX
# ============================================================

print("\n[4] Building Genome representation...")
print("-" * 75)

# Only retain Genome data for movies that actually occur
# in the personality dataset.
personality_movie_ids = set(data["movie_id"].unique())

genome_scores = genome_scores[
    genome_scores["movieId"].isin(personality_movie_ids)
].copy()

print(f"Genome rows used          : {len(genome_scores):,}")
print(f"Movies with Genome data   : "
      f"{genome_scores['movieId'].nunique():,}")

# Pivot into movie x genome-tag matrix.
#
# This is approximately:
# 11,538 movies x 1,128 tags
#
# The resulting matrix is manageable and is the same
# representation investigated during A2.5/A2.6.

genome_matrix = genome_scores.pivot(
    index="movieId",
    columns="tagId",
    values="relevance"
)

genome_matrix = genome_matrix.fillna(0.0)

print(
    f"Genome matrix             : "
    f"{genome_matrix.shape[0]:,} movies × "
    f"{genome_matrix.shape[1]:,} tags"
)


# ============================================================
# 8. ALIGN GENOME MATRIX
# ============================================================

movie_ids = np.array(
    sorted(
        set(data["movie_id"].unique())
        .intersection(genome_matrix.index)
    )
)

genome_matrix = genome_matrix.loc[movie_ids]

print(f"Aligned movies            : {len(movie_ids):,}")


# ============================================================
# 9. PCA — LOCKED AT 50 COMPONENTS
# ============================================================

print("\n[5] Applying Genome PCA...")
print("-" * 75)

N_COMPONENTS = 50

pca = PCA(
    n_components=N_COMPONENTS,
    random_state=42
)

genome_pca = pca.fit_transform(
    genome_matrix.values
)

explained_variance = pca.explained_variance_ratio_.sum()

print(f"Original Genome features  : {genome_matrix.shape[1]:,}")
print(f"PCA components            : {N_COMPONENTS}")
print(
    f"Variance retained         : "
    f"{explained_variance:.4f} "
    f"({explained_variance * 100:.2f}%)"
)


# ============================================================
# 10. CREATE PCA FEATURE DATAFRAME
# ============================================================

pca_columns = [
    f"genome_pca_{i + 1}"
    for i in range(N_COMPONENTS)
]

genome_pca_df = pd.DataFrame(
    genome_pca,
    columns=pca_columns
)

genome_pca_df["movie_id"] = movie_ids


# ============================================================
# 11. MERGE GENOME FEATURES WITH PERSONALITY RATINGS
# ============================================================

print("\n[6] Creating final learning matrix...")
print("-" * 75)

data = data.merge(
    genome_pca_df,
    on="movie_id",
    how="inner"
)

feature_columns = TRAITS + pca_columns

data = data.dropna(
    subset=feature_columns + ["rating", "userid"]
).copy()

print(f"Final learning records    : {len(data):,}")
print(f"Users                     : {data['userid'].nunique():,}")
print(f"Movies                    : {data['movie_id'].nunique():,}")
print(f"Features                  : {len(feature_columns)}")

print("\nFeature structure:")
print(f"  Big Five traits         : {len(TRAITS)}")
print(f"  Genome PCA              : {N_COMPONENTS}")
print(f"  Total                   : {len(feature_columns)}")


# ============================================================
# 12. USER-LEVEL TRAIN / TEST SPLIT
# ============================================================

print("\n[7] Creating user-level train/test split...")
print("-" * 75)

X = data[feature_columns]
y = data["rating"]

groups = data["userid"]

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

train_users = data.iloc[train_idx]["userid"].nunique()
test_users = data.iloc[test_idx]["userid"].nunique()

print(f"Training records         : {len(X_train):,}")
print(f"Testing records          : {len(X_test):,}")
print(f"Training users           : {train_users:,}")
print(f"Testing users            : {test_users:,}")


# ============================================================
# 13. TRAIN FINAL RANDOM FOREST
# ============================================================

print("\n[8] Training final personality model...")
print("-" * 75)

print("Random Forest configuration:")
print("  n_estimators   = 100")
print("  max_depth      = 18")
print("  min_samples_leaf = 8")
print("  random_state   = 42")
print("  n_jobs         = -1")

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=18,
    min_samples_leaf=8,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

print("\nTraining completed.")


# ============================================================
# 14. EVALUATION
# ============================================================

print("\n[9] Evaluating final model...")
print("-" * 75)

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

print(f"RMSE                     : {rmse:.4f}")
print(f"MAE                      : {mae:.4f}")


# ============================================================
# 15. FEATURE IMPORTANCE
# ============================================================

print("\n[10] Feature importance")
print("-" * 75)

importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print(
    importance.head(20).to_string(
        index=False
    )
)


# ============================================================
# 16. SAVE MODEL
# ============================================================

print("\n[11] Saving final personality model...")
print("-" * 75)

model_package = {
    "model": model,
    "pca": pca,
    "feature_columns": feature_columns,
    "trait_columns": TRAITS,
    "pca_columns": pca_columns,
    "n_components": N_COMPONENTS,
    "genome_explained_variance": explained_variance,
    "movie_ids": movie_ids,
    "rmse": rmse,
    "mae": mae
}

model_path = os.path.join(
    MODEL_DIR,
    "final_personality_genome_model.pkl"
)

with open(model_path, "wb") as f:
    pickle.dump(
        model_package,
        f
    )

print(f"Saved                    : {model_path}")


# ============================================================
# 17. SAVE MOVIE PCA FEATURES
# ============================================================

pca_feature_path = os.path.join(
    MODEL_DIR,
    "movie_genome_pca_features.csv"
)

genome_pca_df.to_csv(
    pca_feature_path,
    index=False
)

print(
    f"Movie PCA features saved : "
    f"{pca_feature_path}"
)


# ============================================================
# 18. SAVE FEATURE IMPORTANCE
# ============================================================

importance_path = os.path.join(
    MODEL_DIR,
    "personality_feature_importance.csv"
)

importance.to_csv(
    importance_path,
    index=False
)

print(
    f"Feature importance saved : "
    f"{importance_path}"
)


# ============================================================
# 19. SAVE METRICS
# ============================================================

metrics_path = os.path.join(
    MODEL_DIR,
    "final_personality_metrics.txt"
)

with open(
    metrics_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "FINAL PERSONALITY + GENOME PCA MODEL\n"
    )

    f.write(
        "====================================\n\n"
    )

    f.write(
        f"Training records: {len(X_train):,}\n"
    )

    f.write(
        f"Testing records: {len(X_test):,}\n"
    )

    f.write(
        f"Training users: {train_users:,}\n"
    )

    f.write(
        f"Testing users: {test_users:,}\n"
    )

    f.write(
        f"Big Five features: {len(TRAITS)}\n"
    )

    f.write(
        f"Genome PCA components: {N_COMPONENTS}\n"
    )

    f.write(
        f"Genome variance retained: "
        f"{explained_variance:.6f}\n"
    )

    f.write(
        f"RMSE: {rmse:.6f}\n"
    )

    f.write(
        f"MAE: {mae:.6f}\n"
    )


print(
    f"Metrics saved            : "
    f"{metrics_path}"
)


# ============================================================
# 20. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("A3.3 COMPLETED")
print("=" * 75)

print("\nFINAL PERSONALITY MODEL")
print("-" * 75)
print("Input:")
print("  • 5 Big Five personality traits")
print("  • 50 Genome PCA components")

print("\nOutput:")
print("  • Predicted movie preference rating")

print("\nEvaluation:")
print(f"  • RMSE = {rmse:.4f}")
print(f"  • MAE  = {mae:.4f}")

print("\nSaved files:")
print("  • models/final_personality_genome_model.pkl")
print("  • models/movie_genome_pca_features.csv")
print("  • models/personality_feature_importance.csv")
print("  • models/final_personality_metrics.txt")

print("\nThis model is now the FINAL personality component")
print("for the integrated recommendation system.")