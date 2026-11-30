import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from joblib import load
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# A4.5 — FINAL RECOMMENDATION EVALUATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
PERSONALITY_DIR = DATASET_DIR / "personality" / "personality-isf2018"
MODELS_DIR = BASE_DIR / "models"

print("=" * 75)
print("A4.5 — FINAL RECOMMENDATION EVALUATION")
print("=" * 75)

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

RANDOM_STATE = 42
N_USERS = 300
TOP_K = 10

# Final validated weights from A4.2
FINAL_HYBRID_WEIGHT = 0.4
FINAL_PERSONALITY_WEIGHT = 0.6

# Baseline weights
BASELINE_CONFIGS = {
    "Hybrid_Only": (1.0, 0.0),
    "Personality_Only": (0.0, 1.0),
    "Hybrid_70_Personality_30": (0.7, 0.3),
    "Hybrid_50_Personality_50": (0.5, 0.5),
    "Hybrid_40_Personality_60": (0.4, 0.6),
}


# ------------------------------------------------------------
# 1. Load personality dataset
# ------------------------------------------------------------

print("\n[1/8] Loading Personality-2018 data...")

personality_file = PERSONALITY_DIR / "personality-data.csv"
ratings_file = PERSONALITY_DIR / "ratings.csv"

profiles = pd.read_csv(personality_file)
ratings = pd.read_csv(ratings_file)

profiles.columns = profiles.columns.str.strip()
ratings.columns = ratings.columns.str.strip()

print(f"Personality profiles: {profiles.shape}")
print(f"Personality ratings : {ratings.shape}")


# ------------------------------------------------------------
# 2. Load clean MovieLens movies
# ------------------------------------------------------------

print("\n[2/8] Loading MovieLens movies...")

movies_file = DATASET_DIR / "clean_movies.csv"

movies = pd.read_csv(movies_file)

movies["movieId"] = movies["movieId"].astype(int)

print(f"Clean movies: {movies.shape}")


# ------------------------------------------------------------
# 3. Prepare personality ratings
# ------------------------------------------------------------

print("\n[3/8] Preparing evaluation data...")

ratings["useri"] = ratings["useri"].astype(str)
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

ratings["movie_id"] = ratings["movie_id"].astype(int)

# Keep only movies available in clean MovieLens
ratings = ratings[
    ratings["movie_id"].isin(
        set(movies["movieId"])
    )
].copy()

# Keep only users with personality profiles
profiles["userid"] = profiles["userid"].astype(str)

trait_columns = [
    "openness",
    "agreeableness",
    "emotional_stability",
    "conscientiousness",
    "extraversion"
]

profiles = profiles.dropna(
    subset=trait_columns
)

valid_users = set(profiles["userid"])

ratings = ratings[
    ratings["useri"].isin(valid_users)
].copy()

print(f"Usable ratings: {len(ratings):,}")
print(f"Usable profiles: {len(profiles):,}")
print(f"Usable users: {ratings['useri'].nunique():,}")


# ------------------------------------------------------------
# 4. Select evaluation users
# ------------------------------------------------------------

print("\n[4/8] Selecting evaluation users...")

user_counts = ratings.groupby("useri").size()

eligible_users = user_counts[
    user_counts >= 20
].index.tolist()

rng = np.random.RandomState(RANDOM_STATE)

if len(eligible_users) > N_USERS:
    selected_users = rng.choice(
        eligible_users,
        size=N_USERS,
        replace=False
    )
else:
    selected_users = eligible_users

selected_users = list(selected_users)

ratings = ratings[
    ratings["useri"].isin(selected_users)
].copy()

print(f"Evaluation users: {len(selected_users)}")


# ------------------------------------------------------------
# 5. User-level train/test split
# ------------------------------------------------------------

print("\n[5/8] Creating user-level train/test split...")

train_parts = []
test_parts = []

for user_id, group in ratings.groupby("useri"):

    group = group.sample(
        frac=1,
        random_state=RANDOM_STATE
    )

    n_test = max(
        1,
        int(len(group) * 0.20)
    )

    test_parts.append(
        group.iloc[:n_test]
    )

    train_parts.append(
        group.iloc[n_test:]
    )

train = pd.concat(
    train_parts,
    ignore_index=True
)

test = pd.concat(
    test_parts,
    ignore_index=True
)

print(f"Training ratings: {len(train):,}")
print(f"Testing ratings : {len(test):,}")


# ------------------------------------------------------------
# 6. Build lightweight content + collaborative signals
# ------------------------------------------------------------

print("\n[6/8] Building evaluation signals...")

# ---------- Content model ----------

movies_eval = movies.copy()

movies_eval["genres"] = (
    movies_eval["genres"]
    .fillna("")
    .replace("(no genres listed)", "")
    .str.replace("|", " ", regex=False)
)

vectorizer = TfidfVectorizer(
    token_pattern=r"(?u)\b[\w-]+\b"
)

tfidf = vectorizer.fit_transform(
    movies_eval["genres"]
)

movie_ids = movies_eval["movieId"].values

movie_to_idx = {
    int(mid): idx
    for idx, mid in enumerate(movie_ids)
}


# ---------- Lightweight collaborative model ----------

print("Building lightweight collaborative representation...")

pivot = train.pivot_table(
    index="useri",
    columns="movie_id",
    values="rating",
    fill_value=0
)

# Keep matrix manageable
n_components = min(
    50,
    max(2, min(pivot.shape) - 1)
)

svd = TruncatedSVD(
    n_components=n_components,
    random_state=RANDOM_STATE
)

user_factors = svd.fit_transform(
    pivot.values
)

item_factors = svd.components_

pivot_users = list(pivot.index)
pivot_movies = list(pivot.columns)

user_to_idx = {
    user: idx
    for idx, user in enumerate(pivot_users)
}

movie_to_cf_idx = {
    int(movie): idx
    for idx, movie in enumerate(pivot_movies)
}

print(
    f"Collaborative components: {n_components}"
)

print(
    f"Explained variance: "
    f"{svd.explained_variance_ratio_.sum():.4f}"
)


# ------------------------------------------------------------
# Personality model
# ------------------------------------------------------------

personality_model_file = (
    MODELS_DIR /
    "final_personality_genome_model.pkl"
)

bundle = load(
    personality_model_file
)

personality_model = bundle["model"]
personality_pca = bundle["pca"]
pca_columns = bundle["pca_columns"]

genome_file = (
    MODELS_DIR /
    "movie_genome_pca_features.csv"
)

genome_features = pd.read_csv(
    genome_file
)

genome_features["movie_id"] = (
    genome_features["movie_id"]
    .astype(int)
)

genome_lookup = genome_features.set_index(
    "movie_id"
)


# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------

def minmax(values):

    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return values

    min_v = np.min(values)
    max_v = np.max(values)

    if max_v - min_v < 1e-12:
        return np.zeros_like(values)

    return (values - min_v) / (max_v - min_v)


def content_scores(user_train, candidate_ids):

    liked = user_train[
        user_train["rating"] >= 4.0
    ]["movie_id"].tolist()

    liked_indices = [
        movie_to_idx[m]
        for m in liked
        if m in movie_to_idx
    ]

    candidate_indices = [
        movie_to_idx[m]
        for m in candidate_ids
        if m in movie_to_idx
    ]

    scores = np.zeros(
        len(candidate_ids),
        dtype=float
    )

    if not liked_indices:
        return scores

    user_profile = np.asarray(
        tfidf[liked_indices].mean(axis=0)
    )

    similarities = cosine_similarity(
        user_profile,
        tfidf[candidate_indices]
    )[0]

    for i, movie_id in enumerate(candidate_ids):

        if movie_id in movie_to_idx:

            idx = candidate_indices.index(
                movie_to_idx[movie_id]
            )

            scores[i] = similarities[idx]

    return scores


def collaborative_scores(user_id, candidate_ids):

    scores = np.zeros(
        len(candidate_ids),
        dtype=float
    )

    if user_id not in user_to_idx:
        return scores

    user_index = user_to_idx[user_id]

    user_vector = user_factors[
        user_index
    ]

    for i, movie_id in enumerate(candidate_ids):

        if movie_id in movie_to_cf_idx:

            item_index = movie_to_cf_idx[
                movie_id
            ]

            item_vector = item_factors[
                :,
                item_index
            ]

            scores[i] = np.dot(
                user_vector,
                item_vector
            )

    return scores


def personality_scores(user_id, candidate_ids):

    profile = profiles[
        profiles["userid"] == user_id
    ]

    if len(profile) == 0:
        return np.zeros(
            len(candidate_ids)
        )

    profile = profile.iloc[0]

    trait_values = [
        float(profile[col])
        for col in trait_columns
    ]

    predictions = []

    usable_ids = []

    for movie_id in candidate_ids:

        if movie_id not in genome_lookup.index:
            continue

        genome = genome_lookup.loc[
            movie_id,
            pca_columns
        ].values.astype(float)

        features = (
            trait_values +
            genome.tolist()
        )

        predictions.append(features)
        usable_ids.append(movie_id)

    scores = np.zeros(
        len(candidate_ids),
        dtype=float
    )

    if not predictions:
        return scores

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    predicted_ratings = (
        personality_model.predict(
            predictions
        )
    )

    normalized = minmax(
        predicted_ratings
    )

    lookup = {
        movie_id: score
        for movie_id, score in zip(
            usable_ids,
            normalized
        )
    }

    for i, movie_id in enumerate(candidate_ids):

        scores[i] = lookup.get(
            movie_id,
            0.0
        )

    return scores


def precision_recall_ndcg(
    ranked_movies,
    relevant_movies,
    k
):

    ranked_movies = ranked_movies[:k]

    relevant_movies = set(
        relevant_movies
    )

    hits = [
        1 if movie in relevant_movies else 0
        for movie in ranked_movies
    ]

    precision = (
        sum(hits) / k
    )

    recall = (
        sum(hits) / len(relevant_movies)
        if relevant_movies
        else 0
    )

    dcg = 0.0

    for i, hit in enumerate(hits):

        if hit:
            dcg += 1 / np.log2(
                i + 2
            )

    ideal_hits = min(
        len(relevant_movies),
        k
    )

    idcg = sum(
        1 / np.log2(i + 2)
        for i in range(ideal_hits)
    )

    ndcg = (
        dcg / idcg
        if idcg > 0
        else 0
    )

    return precision, recall, ndcg


# ------------------------------------------------------------
# 7. Evaluate ranking configurations
# ------------------------------------------------------------

print("\n[7/8] Evaluating ranking configurations...")

results = []

for config_name, (
    hybrid_weight,
    personality_weight
) in BASELINE_CONFIGS.items():

    print(
        f"\nEvaluating: {config_name}"
    )

    precision_values = []
    recall_values = []
    ndcg_values = []

    evaluated_users = 0

    for user_id in selected_users:

        user_train = train[
            train["useri"] == user_id
        ]

        user_test = test[
            test["useri"] == user_id
        ]

        if len(user_train) == 0 or len(user_test) == 0:
            continue

        relevant_movies = user_test[
            user_test["rating"] >= 4.0
        ]["movie_id"].tolist()

        if len(relevant_movies) == 0:
            continue

        rated_movies = set(
            user_train["movie_id"]
        )

        # Candidate pool:
        # all movies rated by at least one
        # training user, excluding this user's
        # training history.
        candidate_movies = [
            int(movie)
            for movie in pivot_movies
            if int(movie) not in rated_movies
        ]

        if not candidate_movies:
            continue

        # Limit candidate pool for runtime.
        # Include all held-out relevant movies.
        relevant_set = set(
            relevant_movies
        )

        candidate_movies = [
            movie
            for movie in candidate_movies
            if movie in relevant_set
            or movie in movie_to_idx
        ]

        # Deterministic cap
        if len(candidate_movies) > 3000:

            relevant_part = [
                movie
                for movie in candidate_movies
                if movie in relevant_set
            ]

            remaining = [
                movie
                for movie in candidate_movies
                if movie not in relevant_set
            ]

            rng = np.random.RandomState(
                RANDOM_STATE + evaluated_users
            )

            remaining = rng.choice(
                remaining,
                size=max(
                    0,
                    3000 - len(relevant_part)
                ),
                replace=False
            ).tolist()

            candidate_movies = (
                relevant_part +
                remaining
            )

        content = content_scores(
            user_train,
            candidate_movies
        )

        cf = collaborative_scores(
            user_id,
            candidate_movies
        )

        personality = personality_scores(
            user_id,
            candidate_movies
        )

        # Hybrid baseline
        content_norm = minmax(content)
        cf_norm = minmax(cf)

        hybrid = (
            0.5 * content_norm +
            0.5 * cf_norm
        )

        final_scores = (
            hybrid_weight * hybrid +
            personality_weight * personality
        )

        order = np.argsort(
            final_scores
        )[::-1]

        ranked_movies = [
            candidate_movies[i]
            for i in order
        ]

        precision, recall, ndcg = (
            precision_recall_ndcg(
                ranked_movies,
                relevant_movies,
                TOP_K
            )
        )

        precision_values.append(
            precision
        )

        recall_values.append(
            recall
        )

        ndcg_values.append(
            ndcg
        )

        evaluated_users += 1

    results.append({
        "configuration": config_name,
        "hybrid_weight": hybrid_weight,
        "personality_weight": personality_weight,
        "Precision@10": np.mean(
            precision_values
        ) if precision_values else 0,
        "Recall@10": np.mean(
            recall_values
        ) if recall_values else 0,
        "NDCG@10": np.mean(
            ndcg_values
        ) if ndcg_values else 0,
        "users_evaluated": evaluated_users
    })

    print(
        f"Users evaluated: {evaluated_users}"
    )

    print(
        f"Precision@10: "
        f"{results[-1]['Precision@10']:.4f}"
    )

    print(
        f"Recall@10: "
        f"{results[-1]['Recall@10']:.4f}"
    )

    print(
        f"NDCG@10: "
        f"{results[-1]['NDCG@10']:.4f}"
    )


# ------------------------------------------------------------
# 8. Save results
# ------------------------------------------------------------

print("\n[8/8] Saving final evaluation...")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "NDCG@10",
    ascending=False
)

output_file = (
    MODELS_DIR /
    "a4_5_final_evaluation_results.csv"
)

summary_file = (
    MODELS_DIR /
    "a4_5_final_evaluation_summary.txt"
)

results_df.to_csv(
    output_file,
    index=False
)

best = results_df.iloc[0]

summary = f"""
A4.5 — FINAL RECOMMENDATION EVALUATION
======================================

Evaluation dataset
------------------
Personality-2018 ratings matched to clean MovieLens movies.

Evaluation users
----------------
{len(selected_users)}

Top-K
-----
{TOP_K}

Ranking configurations
----------------------
Hybrid Only:
1.0 Hybrid + 0.0 Personality

Personality Only:
0.0 Hybrid + 1.0 Personality

Hybrid 70 / Personality 30:
0.7 Hybrid + 0.3 Personality

Hybrid 50 / Personality 50:
0.5 Hybrid + 0.5 Personality

Validated Final Configuration:
0.4 Hybrid + 0.6 Personality

Metrics
-------
Precision@10
Recall@10
NDCG@10

Results
-------
{results_df.to_string(index=False)}

Highest observed NDCG@10 configuration
--------------------------------------
Configuration: {best["configuration"]}
NDCG@10: {best["NDCG@10"]:.4f}
Precision@10: {best["Precision@10"]:.4f}
Recall@10: {best["Recall@10"]:.4f}

Research limitation
-------------------
The Personality-2018 dataset uses hashed user identifiers that
cannot be directly mapped to MovieLens user identifiers.

Therefore, this evaluation measures the personality-aware
recommendation track using the Personality-2018 users and their
held-out ratings. It should not be interpreted as a direct
evaluation of personality-aware recommendations for the same
real individuals represented by MovieLens user IDs.

The evaluation also does not claim to implement a contextual-bandit
learning algorithm. It evaluates the personalized ranking component
within the selected delayed-feedback recommendation context.
"""

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as f:
    f.write(summary.strip())

print(
    f"\nResults saved to:\n{output_file}"
)

print(
    f"\nSummary saved to:\n{summary_file}"
)

print("\n" + "=" * 75)
print("A4.5 COMPLETED")
print("=" * 75)