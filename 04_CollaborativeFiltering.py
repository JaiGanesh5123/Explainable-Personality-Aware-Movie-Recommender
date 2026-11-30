import os
import pickle
import pandas as pd

from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy


# ============================================================
# COLLABORATIVE FILTERING - SVD
# ============================================================

print("=" * 60)
print("COLLABORATIVE FILTERING - SVD")
print("=" * 60)


# ============================================================
# 1. LOAD CLEAN RATINGS
# ============================================================

ratings_path = "dataset/clean_ratings.csv"

if not os.path.exists(ratings_path):
    raise FileNotFoundError(
        f"\nCould not find: {ratings_path}\n"
        "Please run 02_Preprocessing.py first."
    )

ratings = pd.read_csv(ratings_path)

print("\nFull Ratings Dataset:")
print(ratings.shape)


# ============================================================
# 2. KEEP REQUIRED COLUMNS
# ============================================================

ratings = ratings[["userId", "movieId", "rating"]]

print("\nColumns Used:")
print(ratings.columns.tolist())


# ============================================================
# 3. FILTER ACTIVE USERS
# ============================================================

print("\n" + "=" * 60)
print("FILTERING ACTIVE USERS")
print("=" * 60)

user_counts = ratings["userId"].value_counts()

active_users = user_counts[
    user_counts >= 20
].index

ratings = ratings[
    ratings["userId"].isin(active_users)
]

print("Ratings after user filtering:")
print(ratings.shape)


# ============================================================
# 4. FILTER POPULAR MOVIES
# ============================================================

print("\n" + "=" * 60)
print("FILTERING POPULAR MOVIES")
print("=" * 60)

movie_counts = ratings["movieId"].value_counts()

popular_movies = movie_counts[
    movie_counts >= 20
].index

ratings = ratings[
    ratings["movieId"].isin(popular_movies)
]

print("Ratings after movie filtering:")
print(ratings.shape)


# ============================================================
# 5. CREATE FAST TRAINING SUBSET
# ============================================================

MAX_RATINGS = 2_000_000

print("\n" + "=" * 60)
print("CREATING TRAINING SUBSET")
print("=" * 60)

if len(ratings) > MAX_RATINGS:

    ratings = ratings.sample(
        n=MAX_RATINGS,
        random_state=42
    )

print("Ratings used for SVD:")
print(ratings.shape)


# ============================================================
# 6. DEFINE RATING SCALE
# ============================================================

min_rating = ratings["rating"].min()
max_rating = ratings["rating"].max()

print("\nRating Scale:")
print(f"Minimum Rating: {min_rating}")
print(f"Maximum Rating: {max_rating}")

reader = Reader(
    rating_scale=(min_rating, max_rating)
)


# ============================================================
# 7. CONVERT TO SURPRISE DATASET
# ============================================================

print("\n" + "=" * 60)
print("CREATING SURPRISE DATASET")
print("=" * 60)

data = Dataset.load_from_df(
    ratings[
        ["userId", "movieId", "rating"]
    ],
    reader
)

print("Surprise dataset created successfully.")


# ============================================================
# 8. TRAIN / TEST SPLIT
# ============================================================

print("\n" + "=" * 60)
print("TRAIN / TEST SPLIT")
print("=" * 60)

trainset, testset = train_test_split(
    data,
    test_size=0.20,
    random_state=42
)

print("Training ratings:", trainset.n_ratings)
print("Testing ratings :", len(testset))


# ============================================================
# 9. CREATE SVD MODEL
# ============================================================

print("\n" + "=" * 60)
print("CREATING SVD MODEL")
print("=" * 60)

model = SVD(
    n_factors=50,
    n_epochs=10,
    lr_all=0.005,
    reg_all=0.02,
    random_state=42
)

print("SVD model created.")
print("Factors : 50")
print("Epochs  : 10")


# ============================================================
# 10. TRAIN MODEL
# ============================================================

print("\n" + "=" * 60)
print("TRAINING SVD MODEL")
print("=" * 60)

model.fit(trainset)

print("Training completed successfully!")


# ============================================================
# 11. TEST MODEL
# ============================================================

print("\n" + "=" * 60)
print("TESTING MODEL")
print("=" * 60)

predictions = model.test(testset)

print("Testing completed successfully!")


# ============================================================
# 12. CALCULATE RMSE
# ============================================================

print("\n" + "=" * 60)
print("CALCULATING RMSE")
print("=" * 60)

rmse = accuracy.rmse(
    predictions,
    verbose=True
)


# ============================================================
# 13. CALCULATE MAE
# ============================================================

print("\n" + "=" * 60)
print("CALCULATING MAE")
print("=" * 60)

mae = accuracy.mae(
    predictions,
    verbose=True
)


# ============================================================
# 14. DISPLAY MODEL PERFORMANCE
# ============================================================

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")


# ============================================================
# 15. EXAMPLE RATING PREDICTION
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE PREDICTION")
print("=" * 60)

example_user = 1
example_movie = 1

prediction = model.predict(
    example_user,
    example_movie
)

print("User ID :", example_user)
print("Movie ID:", example_movie)

print(
    "Predicted Rating:",
    round(prediction.est, 3)
)


# ============================================================
# 16. SAVE TRAINED MODEL
# ============================================================

print("\n" + "=" * 60)
print("SAVING MODEL")
print("=" * 60)

os.makedirs(
    "models",
    exist_ok=True
)

model_path = (
    "models/"
    "collaborative_svd.pkl"
)

with open(
    model_path,
    "wb"
) as file:

    pickle.dump(
        model,
        file
    )

print("Model saved successfully:")
print(model_path)


# ============================================================
# 17. COMPLETION MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("COLLABORATIVE FILTERING COMPLETED")
print("=" * 60)

print("\nNext step:")
print("Build the Hybrid Recommendation Model.")