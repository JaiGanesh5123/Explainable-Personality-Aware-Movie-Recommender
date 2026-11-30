import pandas as pd

# Load datasets
movies = pd.read_csv("dataset/movies.csv")
ratings = pd.read_csv("dataset/ratings.csv")
tags = pd.read_csv("dataset/tags.csv")

print("=" * 60)
print("MOVIES DATASET")
print("=" * 60)
print(movies.head())

print("\n")

print("=" * 60)
print("RATINGS DATASET")
print("=" * 60)
print(ratings.head())

print("\n")

print("=" * 60)
print("TAGS DATASET")
print("=" * 60)
print(tags.head())

print("\n")

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print("Movies Shape :", movies.shape)
print("Ratings Shape :", ratings.shape)
print("Tags Shape :", tags.shape)

print("\n")

print("Number of Movies :", movies["movieId"].nunique())
print("Number of Users :", ratings["userId"].nunique())
print("Number of Ratings :", len(ratings))

print("\n")

print("Average Rating :", round(ratings["rating"].mean(),2))
print("Maximum Rating :", ratings["rating"].max())
print("Minimum Rating :", ratings["rating"].min())