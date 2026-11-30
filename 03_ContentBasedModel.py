import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics.pairwise import cosine_similarity

print("="*60)
print("CONTENT BASED RECOMMENDATION MODEL")
print("="*60)

movies = pd.read_csv("dataset/clean_movies.csv")

movies["genres"] = movies["genres"].fillna("")

# TF-IDF

tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(movies["genres"])

# Cosine Similarity

cosine_sim = cosine_similarity(tfidf_matrix)

# Mapping movie title -> index

indices = pd.Series(

    movies.index,

    index=movies["title"]

).drop_duplicates()

print("Model Built Successfully!")

print("Similarity Matrix Shape:")

print(cosine_sim.shape)


def recommend(movie_name, top_n=10):

    if movie_name not in indices:

        print("Movie not found.")

        return

    idx = indices[movie_name]

    similarity_scores = list(

        enumerate(cosine_sim[idx])

    )

    similarity_scores = sorted(

        similarity_scores,

        key=lambda x:x[1],

        reverse=True

    )

    similarity_scores = similarity_scores[1:top_n+1]

    movie_indices = [

        i[0]

        for i in similarity_scores

    ]

    print("\n")

    print("="*50)

    print("Recommended Movies")

    print("="*50)

    for i,row in enumerate(

        movies.iloc[movie_indices].itertuples(),

        start=1

    ):

        print(

            f"{i}. {row.title} ({row.genres})"

        )


recommend("Toy Story (1995)")