import pandas as pd
import numpy as np
import pickle

PROCESSED_DIR = "data/processed/"

imdb = pd.read_csv(f"{PROCESSED_DIR}imdb_clean.csv")
ratings = pd.read_csv(f"{PROCESSED_DIR}ratings_filtered.csv")
train = pd.read_csv(f"{PROCESSED_DIR}train_ratings.csv")
test = pd.read_csv(f"{PROCESSED_DIR}test_ratings.csv")

with open(f"{PROCESSED_DIR}lookups.pkl", "rb") as f:
    lookups = pickle.load(f)

# GENRE COUNTS IN MATCHED DATASET 
print("=== GENRE COUNTS IN MATCHED DATASET ===")
genre_cols = lookups["genre_cols"]
all_genres = lookups["all_genres"]
for genre, col in zip(all_genres, genre_cols):
    count = imdb[col].sum()
    print(f" {genre:<20} {count:>4} movies")

# RATING STATISTICS OVERVIEW 
print("\n=== RATING STATISTICS OVERVIEW ===")
print(f" Total ratings (filtered): {len(ratings):,}")
print(f" Train ratings: {len(train):,}")
print(f" Test ratings: {len(test):,}")
print(f" Avg ratings per user (train): {train.groupby('userId')['rating'].count().mean():.1f}")
print(f" Avg ratings per movie (train):{train.groupby('movieId')['rating'].count().mean():.1f}")
print(f" Rating mean: {train['rating'].mean():.2f}")
print(f" Rating std: {train['rating'].std():.2f}")
print(f" Rating distribution:")
print(train['rating'].value_counts().sort_index().to_string())

# TOP 5 MOST RATED MOVIES
print("\n=== TOP 5 MOST RATED MOVIES ===")
movie_id_to_title = lookups["movie_id_to_title"]
top_movies = (train.groupby("movieId")["rating"].count().sort_values(ascending=False).head(5))
for mid, count in top_movies.items():
    print(f" {movie_id_to_title.get(mid, str(mid)):<45} {count:,} ratings")

# MATCHED MOVIE YEAR RANGE
print("\n=== MATCHED MOVIE YEAR RANGE ===")
print(f" Earliest year: {int(imdb['Released_Year'].min())}")
print(f" Latest year: {int(imdb['Released_Year'].max())}")
print(f" Median year: {int(imdb['Released_Year'].median())}")