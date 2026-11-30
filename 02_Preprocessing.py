import pandas as pd

print("="*60)
print("LOADING DATASET")
print("="*60)

movies = pd.read_csv("dataset/movies.csv")

ratings = pd.read_csv(
    "dataset/ratings.csv",
    usecols=["userId","movieId","rating"]
)

print("Movies :", movies.shape)
print("Ratings :", ratings.shape)

print("\n")

print("="*60)
print("FILTERING POPULAR MOVIES")
print("="*60)

rating_counts = ratings.groupby("movieId").size()

popular_movies = rating_counts[rating_counts >= 100]

ratings = ratings[
    ratings.movieId.isin(popular_movies.index)
]

movies = movies[
    movies.movieId.isin(popular_movies.index)
]

print("Movies after filtering :", movies.shape)
print("Ratings after filtering :", ratings.shape)

print("\n")

print("="*60)
print("SAVING CLEAN DATASET")
print("="*60)

movies.to_csv(
    "dataset/clean_movies.csv",
    index=False
)

ratings.to_csv(
    "dataset/clean_ratings.csv",
    index=False
)

print("Done!")