import os
import re
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from scipy.sparse import csr_matrix, save_npz

# Configureation
PROCESSED_DIR = "data/processed/"
os.makedirs(PROCESSED_DIR, exist_ok=True)

RANDOM_SEED = 42
TEST_SIZE = 0.20
MIN_RATING = 4.0  # threshold for "relevant" in evaluation

# Load processed files
# (output of merge_datasets.py)
print("=== Loading processed files ===")

imdb = pd.read_csv(os.path.join(PROCESSED_DIR, "imdb_matched.csv"))
ratings = pd.read_csv(os.path.join(PROCESSED_DIR, "ratings_filtered.csv"))

print(f" IMDb matched movies: {len(imdb)}")
print(f" Ratings: {len(ratings):,}")

# Cleaning IMDb features
print("\n === Cleaning IMDb features ===")

# Runtime: "142 min" -> 142 (integer)
imdb["Runtime_Minutes"] = (
    imdb["Runtime"]
    .str.replace(" min", "", regex=False)
    .str.strip()
    .pipe(pd.to_numeric, errors="coerce")
)
runtime_median = imdb["Runtime_Minutes"].median()
imdb["Runtime_Minutes"] = imdb["Runtime_Minutes"].fillna(runtime_median)
print(f" Runtime — missing filled with median: {runtime_median:.0f} min")

# Released_Year -> numeric
imdb["Released_Year"] = pd.to_numeric(imdb["Released_Year"], errors="coerce")
year_median = imdb["Released_Year"].median()
imdb["Released_Year"] = imdb["Released_Year"].fillna(year_median)
print(f" Released_Year - missing filled with median: {year_median:.0f}")

# IMDB_Rating numberical format confirmation
imdb["IMDB_Rating"] = pd.to_numeric(imdb["IMDB_Rating"], errors="coerce")
rating_median = imdb["IMDB_Rating"].median()
imdb["IMDB_Rating"] = imdb["IMDB_Rating"].fillna(rating_median)
print(f" IMDB_Rating — missing filled with median: {rating_median:.1f}")

# Overview + fill any missing with empty string
imdb["Overview"] = imdb["Overview"].fillna("").astype(str)
print(f" Overview — {imdb['Overview'].eq('').sum()} empty overviews filled")

# Genre, ex. parse "Crime, Drama" -> list, then one-hot encode
# Reminder for myself: Genre column format = "Action, Crime, Drama"
imdb["Genre_List"] = imdb["Genre"].str.split(", ")

# Get all unique genres across the dataset
all_genres = sorted(set(
    g.strip()
    for genres in imdb["Genre_List"].dropna()
    for g in genres
))
print(f" Genres — {len(all_genres)} unique genres found: {all_genres}")

# Build one-hot genre matrix (rows = movies, cols = genres)
for genre in all_genres:
    col_name = f"genre_{genre.replace(' ', '_').replace('-', '_')}"
    imdb[col_name] = imdb["Genre_List"].apply(
        lambda genres: 1 if isinstance(genres, list) and genre in genres else 0
    )

genre_cols = [
    f"genre_{g.replace(' ', '_').replace('-', '_')}"
    for g in all_genres
]
genre_matrix = imdb[genre_cols].values
print(f" Genre matrix shape: {genre_matrix.shape}")

# TF-IDF vectorization on movie overviews
print("\n === TF-IDF vectorization on movie overviews ===")

tfidf = TfidfVectorizer(
    max_features=500, # top 500 most informative words
    stop_words="english", # remove common words like "the", "a", "is"
    ngram_range=(1, 2), # use single words AND two-word phrases
    min_df=2, # ignore words appearing in fewer than 2 movies
)

tfidf_matrix = tfidf.fit_transform(imdb["Overview"])
print(f" TF-IDF matrix shape: {tfidf_matrix.shape}")
print(f" Vocabulary size: {len(tfidf.vocabulary_)}")
print(f" Sample top features: {list(tfidf.get_feature_names_out()[:20])}")

# Normalizing numerical features
print("\n Normalizing numerical features")

numerical_cols = ["IMDB_Rating", "Runtime_Minutes", "Released_Year"]
scaler = MinMaxScaler()
numerical_matrix = scaler.fit_transform(imdb[numerical_cols].values)
print(f" Numerical matrix shape: {numerical_matrix.shape}")
print(f" Features: {numerical_cols}")
print(f" Value range after scaling: [{numerical_matrix.min():.3f}, {numerical_matrix.max():.3f}]")

# Building unified content feature matrix
# Combines: TF-IDF (500) + Genre one-hot (N) + Numerical (3)
print("\n === Building unified content feature matrix ===")

# Convert sparse TF-IDF to dense -> concatenate
tfidf_dense = tfidf_matrix.toarray()

# Concatenate all feature blocks horizontally
content_matrix = np.hstack([
    tfidf_dense, # 500 TF-IDF features
    genre_matrix, # genre one-hot features
    numerical_matrix # 3 normalized numerical features
])

print(f" TF-IDF block: {tfidf_dense.shape}")
print(f" Genre block: {genre_matrix.shape}")
print(f" Numerical block: {numerical_matrix.shape}")
print(f" Combined shape: {content_matrix.shape}  <- rows=movies, cols=features")

# Build movie index mappings for lookups
movie_id_to_idx = {
    int(mid): idx
    for idx, mid in enumerate(imdb["movieId"])
}
idx_to_movie_id = {v: k for k, v in movie_id_to_idx.items()}

# Build title lookup
movie_id_to_title = dict(zip(
    imdb["movieId"].astype(int),
    imdb["Series_Title"]
))

print(f" Movie index built: {len(movie_id_to_idx)} movies")

# Train / test split on ratings
# Split per-user: 80% of each user's ratings -> train, 20% of each user's ratings -> test
# This ensures every user appears in both sets
print("\n === Train / test split on ratings ===")

# Keep only ratings for movies that exist in content matrix
valid_movie_ids = set(imdb["movieId"].astype(int).tolist())
ratings = ratings[ratings["movieId"].isin(valid_movie_ids)].copy()
print(f" Ratings after content-filter: {len(ratings):,}")

# Per-user stratified split
train_list = []
test_list = []

for user_id, user_ratings in ratings.groupby("userId"):
    if len(user_ratings) < 5:
        # Users with fewer than 5 ratings go entirely to train
        train_list.append(user_ratings)
        continue
    train_u, test_u = train_test_split(
        user_ratings,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED
    )
    train_list.append(train_u)
    test_list.append(test_u)

train_ratings = pd.concat(train_list).reset_index(drop=True)
test_ratings = pd.concat(test_list).reset_index(drop=True)

print(f" Total ratings: {len(ratings):,}")
print(f" Train ratings: {len(train_ratings):,} ({len(train_ratings)/len(ratings)*100:.1f}%)")
print(f" Test ratings: {len(test_ratings):,} ({len(test_ratings)/len(ratings)*100:.1f}%)")
print(f" Train users: {train_ratings['userId'].nunique():,}")
print(f" Test users: {test_ratings['userId'].nunique():,}")

# Build user-movie rating matrix
# (for collaborative filtering — uses train ratings only)
print("\n === Building user-movie rating matrix ===")

# Create compact integer indices for users and movies
all_user_ids = sorted(train_ratings["userId"].unique())
all_movie_ids = sorted(train_ratings["movieId"].unique())

user_id_to_idx = {uid: idx for idx, uid in enumerate(all_user_ids)}
movie_id_to_cf_idx = {mid: idx for idx, mid in enumerate(all_movie_ids)}

# Map to integer indices
row_indices = train_ratings["userId"].map(user_id_to_idx).values
col_indices = train_ratings["movieId"].map(movie_id_to_cf_idx).values
values = train_ratings["rating"].values.astype(np.float32)

# Build sparse matrix (users × movies)
rating_matrix = csr_matrix(
    (values, (row_indices, col_indices)),
    shape=(len(all_user_ids), len(all_movie_ids))
)

n_users, n_movies_cf = rating_matrix.shape
density = rating_matrix.nnz / (n_users * n_movies_cf)
print(f" Rating matrix shape: {rating_matrix.shape}")
print(f" Non-zero entries: {rating_matrix.nnz:,}")
print(f" Density: {density:.4%}")
print(f" Sparsity: {1 - density:.4%}")

# Build ground truth relevance sets for evaluation
# A rating >= MIN_RATING (4.0) counts as "relevant"
print("\n === Building ground truth relevance sets ===")

# For each test user: set of movieIds they rated >= 4.0
ground_truth = (
    test_ratings[test_ratings["rating"] >= MIN_RATING]
    .groupby("userId")["movieId"]
    .apply(set)
    .to_dict()
)

n_users_with_relevant = len(ground_truth)
avg_relevant = np.mean([len(v) for v in ground_truth.values()])
print(f" Relevance threshold: rating >= {MIN_RATING}")
print(f" Test users with relevant items: {n_users_with_relevant:,}")
print(f" Avg relevant items per user: {avg_relevant:.1f}")

# Save all processed artifacts
print("\n === Saving all processed artifacts ===")

# Content matrix (numpy)
np.save(
    os.path.join(PROCESSED_DIR, "content_matrix.npy"),
    content_matrix
)

# Rating matrix (sparse)
save_npz(
    os.path.join(PROCESSED_DIR, "rating_matrix.npz"),
    rating_matrix
)

# Train and test rating DataFrames
train_ratings.to_csv(os.path.join(PROCESSED_DIR, "train_ratings.csv"), index=False)
test_ratings.to_csv(os.path.join(PROCESSED_DIR, "test_ratings.csv"), index=False)

# TF-IDF vectorizer (needed to inspect feature names later)
with open(os.path.join(PROCESSED_DIR, "tfidf_vectorizer.pkl"), "wb") as f:
    pickle.dump(tfidf, f)

# Scaler (needed if you want to transform new data later)
with open(os.path.join(PROCESSED_DIR, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)

# All index/lookup dictionaries — saved together in one file
lookups = {
    "movie_id_to_idx": movie_id_to_idx,  # movieId -> content matrix row
    "idx_to_movie_id": idx_to_movie_id,  # content matrix row -> movieId
    "movie_id_to_title": movie_id_to_title,  # movieId -> title string
    "user_id_to_idx": user_id_to_idx,  # userId -> rating matrix row
    "movie_id_to_cf_idx": movie_id_to_cf_idx,  # movieId -> rating matrix col
    "all_user_ids": all_user_ids,  # ordered list of userIds
    "all_movie_ids": all_movie_ids,  # ordered list of movieIds
    "ground_truth": ground_truth,  # userId -> set of relevant movieIds
    "genre_cols": genre_cols,  # list of genre column names
    "all_genres": all_genres,  # list of genre strings
}

with open(os.path.join(PROCESSED_DIR, "lookups.pkl"), "wb") as f:
    pickle.dump(lookups, f)

# Cleaned IMDb dataframe (used for genre analysis in evaluation)
imdb.to_csv(os.path.join(PROCESSED_DIR, "imdb_clean.csv"), index=False)

print(" Saved: content_matrix.npy")
print(" Saved: rating_matrix.npz")
print(" Saved: train_ratings.csv")
print(" Saved: test_ratings.csv")
print(" Saved: tfidf_vectorizer.pkl")
print(" Saved: scaler.pkl")
print(" Saved: lookups.pkl")
print(" Saved: imdb_clean.csv")

# Final summary
print("\n === Preprocessing complete — summary ===")
print(f" Movies in content matrix: {content_matrix.shape[0]}")
print(f" Content features per movie: {content_matrix.shape[1]}")
print(f" └ TF-IDF features: {tfidf_dense.shape[1]}")
print(f" └ Genre features: {genre_matrix.shape[1]}")
print(f" └ Numerical features: {numerical_matrix.shape[1]}")
print(f" Users in rating matrix: {n_users:,}")
print(f" Movies in rating matrix: {n_movies_cf:,}")
print(f" Train ratings: {len(train_ratings):,}")
print(f" Test ratings: {len(test_ratings):,}")
print(f" Test users with ground truth: {n_users_with_relevant:,}")
print(f" Avg relevant items per test user: {avg_relevant:.1f}")