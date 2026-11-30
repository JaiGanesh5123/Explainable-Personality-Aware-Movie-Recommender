import pandas as pd
import numpy as np
import os
import warnings

warnings.filterwarnings("ignore")

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ============================================================
# A2.5 — FAST PERSONALITY FEATURE USEFULNESS TEST
# ============================================================

BASE = "dataset"
P_DIR = os.path.join(
    BASE,
    "personality",
    "personality-isf2018"
)

RANDOM_STATE = 42
SAMPLE_SIZE = 200_000


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n===== A2.5 FEATURE USEFULNESS TEST =====")

personality = pd.read_csv(
    os.path.join(P_DIR, "personality-data.csv")
)

ratings = pd.read_csv(
    os.path.join(P_DIR, "ratings.csv")
)

movies = pd.read_csv(
    os.path.join(BASE, "clean_movies.csv")
)

genome = pd.read_csv(
    os.path.join(BASE, "genome-scores.csv")
)


personality.columns = personality.columns.str.strip()
ratings.columns = ratings.columns.str.strip()
movies.columns = movies.columns.str.strip()
genome.columns = genome.columns.str.strip()


ratings = ratings.rename(
    columns={"useri": "userid"}
)


traits = [
    "openness",
    "agreeableness",
    "emotional_stability",
    "conscientiousness",
    "extraversion"
]


genres = [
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


# ============================================================
# 2. PERSONALITY DATA
# ============================================================

personality = personality[
    ["userid"] + traits
].dropna()


data = ratings.merge(
    personality,
    on="userid",
    how="inner"
)


data = data.merge(
    movies[["movieId", "genres"]],
    left_on="movie_id",
    right_on="movieId",
    how="inner"
)


data = data[
    data["genres"].notna()
    & (data["genres"] != "(no genres listed)")
].copy()


print("Full usable records:", len(data))
print("Users:", data["userid"].nunique())
print("Movies:", data["movie_id"].nunique())


# ============================================================
# 3. STRATIFIED-BY-USER SAMPLE
# ============================================================

# First select users so that the sample still represents
# many different personality profiles.

rng = np.random.RandomState(RANDOM_STATE)

users = data["userid"].drop_duplicates().values

sample_users = rng.choice(
    users,
    size=min(
        len(users),
        int(len(users) * 0.8)
    ),
    replace=False
)

sample = data[
    data["userid"].isin(sample_users)
].copy()


# Limit to target size if necessary
if len(sample) > SAMPLE_SIZE:

    sample = (
        sample
        .sample(
            n=SAMPLE_SIZE,
            random_state=RANDOM_STATE
        )
        .copy()
    )


sample.reset_index(
    drop=True,
    inplace=True
)


data = sample


print("\nExperiment sample:", len(data))
print("Sample users:", data["userid"].nunique())
print("Sample movies:", data["movie_id"].nunique())


# ============================================================
# 4. GENOME MATRIX
# ============================================================

valid_movies = set(
    movies["movieId"]
)

genome = genome[
    genome["movieId"].isin(valid_movies)
]


genome_matrix = genome.pivot(
    index="movieId",
    columns="tagId",
    values="relevance"
).fillna(0)


common_movies = sorted(
    set(data["movie_id"])
    & set(genome_matrix.index)
)


data = data[
    data["movie_id"].isin(common_movies)
].copy()


data.reset_index(
    drop=True,
    inplace=True
)


print("\nAfter genome matching:")
print("Records:", len(data))
print("Users:", data["userid"].nunique())
print("Movies:", data["movie_id"].nunique())


# ============================================================
# 5. GENOME PCA
# ============================================================

genome_common = genome_matrix.loc[
    common_movies
]


pca = PCA(
    n_components=50,
    random_state=RANDOM_STATE
)


genome_pca = pca.fit_transform(
    genome_common
)


genome_features = pd.DataFrame(
    genome_pca,
    index=common_movies,
    columns=[
        f"GenomePC_{i + 1}"
        for i in range(50)
    ]
)


variance_retained = (
    pca.explained_variance_ratio_.sum()
)


print(
    "Genome PCA variance retained:",
    round(variance_retained, 4)
)


# ============================================================
# 6. MOVIE-LEVEL GENRE FEATURES
# ============================================================

movie_genres = (
    data[
        ["movie_id", "genres"]
    ]
    .drop_duplicates("movie_id")
    .set_index("movie_id")
)


movie_genre_features = (
    movie_genres["genres"]
    .str.get_dummies(sep="|")
)


movie_genre_features = (
    movie_genre_features
    .reindex(
        columns=genres,
        fill_value=0
    )
)


# ============================================================
# 7. ALIGN FEATURES
# ============================================================

movie_ids = data["movie_id"].values


genre_features = (
    movie_genre_features
    .loc[movie_ids]
    .reset_index(drop=True)
)


genome_features = (
    genome_features
    .loc[movie_ids]
    .reset_index(drop=True)
)


X_personality = (
    data[traits]
    .reset_index(drop=True)
)


X_genre = pd.concat(
    [
        X_personality,
        genre_features
    ],
    axis=1
)


X_genome = pd.concat(
    [
        X_personality,
        genome_features
    ],
    axis=1
)


X_all = pd.concat(
    [
        X_personality,
        genre_features,
        genome_features
    ],
    axis=1
)


y = data["rating"].values

groups = data["userid"].values


# ============================================================
# 8. USER-LEVEL TRAIN / TEST SPLIT
# ============================================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)


train_idx, test_idx = next(
    splitter.split(
        X_personality,
        y,
        groups
    )
)


print("\nTrain users:",
      data.iloc[train_idx]["userid"].nunique())

print("Test users:",
      data.iloc[test_idx]["userid"].nunique())

print("Train records:", len(train_idx))
print("Test records:", len(test_idx))


# ============================================================
# 9. EXPERIMENTS
# ============================================================

configs = {
    "Personality Only": X_personality,
    "Personality + Genres": X_genre,
    "Personality + Genome PCA": X_genome,
    "Personality + Genres + Genome PCA": X_all
}


results = []


# ============================================================
# 10. TRAIN
# ============================================================

for name, X in configs.items():

    print(f"\nTraining: {name}")

    model = RandomForestRegressor(
        n_estimators=40,
        max_depth=14,
        min_samples_leaf=10,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(
        X.iloc[train_idx],
        y[train_idx]
    )

    predictions = model.predict(
        X.iloc[test_idx]
    )

    rmse = mean_squared_error(
        y[test_idx],
        predictions
    ) ** 0.5

    mae = mean_absolute_error(
        y[test_idx],
        predictions
    )

    results.append({
        "Model": name,
        "RMSE": rmse,
        "MAE": mae
    })


# ============================================================
# 11. RESULTS
# ============================================================

results_df = pd.DataFrame(results)


print("\n========================================")
print("A2.5 FINAL FEATURE USEFULNESS RESULTS")
print("========================================")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


print("\n===== A2.5 COMPLETE =====")