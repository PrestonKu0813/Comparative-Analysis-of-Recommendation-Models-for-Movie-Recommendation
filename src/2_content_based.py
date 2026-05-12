import os
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Configuration
PROCESSED_DIR = "data/processed/"
OUTPUT_DIR = "outputs/results/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

K_VALUES = [5, 10, 20]  # list sizes to generate

# Load artifacts from preprocessing
print("=== Loading preprocessed artifacts ===")

content_matrix = np.load(
    os.path.join(PROCESSED_DIR, "content_matrix.npy")
)

with open(os.path.join(PROCESSED_DIR, "lookups.pkl"), "rb") as f:
    lookups = pickle.load(f)

movie_id_to_idx = lookups["movie_id_to_idx"]
idx_to_movie_id = lookups["idx_to_movie_id"]
movie_id_to_title = lookups["movie_id_to_title"]
ground_truth = lookups["ground_truth"]  # userId -> set of relevant movieIds

test_ratings = pd.read_csv(os.path.join(PROCESSED_DIR, "test_ratings.csv"))
train_ratings = pd.read_csv(os.path.join(PROCESSED_DIR, "train_ratings.csv"))

print(f" Content matrix shape: {content_matrix.shape}")
print(f" Movies indexed: {len(movie_id_to_idx)}")
print(f" Test users: {test_ratings['userId'].nunique():,}")

# Compute cosine similarity matrix
# Entry [i, j] = cosine similarity between movie i and movie j
print("\n === Computing cosine similarity matrix ===")

similarity_matrix = cosine_similarity(content_matrix)

print(f" Similarity matrix shape: {similarity_matrix.shape}")
print(f" Value range: [{similarity_matrix.min():.4f}, {similarity_matrix.max():.4f}]")
print(f" Mean similarity (off-diagonal): "
      f"{similarity_matrix[~np.eye(similarity_matrix.shape[0], dtype=bool)].mean():.4f}")

# Save similarity matrix + reused by 4_hybrid.py
np.save(
    os.path.join(PROCESSED_DIR, "similarity_matrix.npy"),
    similarity_matrix
)
print(" Saved: similarity_matrix.npy")

# Define recommendation function
# For a given user, look at all movies they rated in the training set.
# For each seed movie, find the most similar movies (excluding already-rated ones).
# Aggregate similarity scores across all seed movies and return the top-k globally.

def get_content_recommendations(user_id, k, train_ratings_df):
    # Movies this user has already rated (train set)
    user_train = train_ratings_df[train_ratings_df["userId"] == user_id]
    rated_movie_ids = set(user_train["movieId"].tolist())

    # Keep only seed movies that exist in our content matrix
    seed_movie_ids = [
        mid for mid in rated_movie_ids
        if mid in movie_id_to_idx
    ]

    if not seed_movie_ids:
        return []

    # Aggregate similarity scores across all seed movies
    # score[j] = sum of similarity(seed_i, movie_j) for all seed_i,
    score_accumulator = np.zeros(similarity_matrix.shape[0])

    user_ratings_map = dict(
        zip(user_train["movieId"], user_train["rating"])
    )

    for seed_id in seed_movie_ids:
        seed_idx = movie_id_to_idx[seed_id]
        seed_rating = user_ratings_map.get(seed_id, 1.0)
        # Weight similarity vector by user's rating of this seed
        score_accumulator += similarity_matrix[seed_idx] * seed_rating

    # Zero out already-rated movies so they are never recommended
    for rated_id in rated_movie_ids:
        if rated_id in movie_id_to_idx:
            score_accumulator[movie_id_to_idx[rated_id]] = 0.0

    # Rank by aggregated score and return top-k movieIds
    top_indices = np.argsort(score_accumulator)[::-1]
    # Skip any indices missing from the lookup (caused by duplicate movieIds)
    # and take the first k valid ones
    valid_recs = [
        idx_to_movie_id[idx]
        for idx in top_indices
        if idx in idx_to_movie_id
    ]
    return valid_recs[:k]


# Check: item-to-item similarity
print("\n === Sanity check: item-to-item similarity ===")

def get_similar_movies(movie_title, k=10):
    # Find the movieId for this title
    title_to_id = {v.lower(): k for k, v in movie_id_to_title.items()}
    query_lower = movie_title.lower()

    if query_lower not in title_to_id:
        print(f" '{movie_title}' not found in dataset.")
        return

    query_id = title_to_id[query_lower]
    query_idx = movie_id_to_idx.get(query_id)

    if query_idx is None:
        print(f" '{movie_title}' has no content index.")
        return

    sim_scores = similarity_matrix[query_idx]
    top_indices = np.argsort(sim_scores)[::-1][1:k+1]  # skip index 0 (self)

    print(f"\n Top {k} movies similar to '{movie_title}':")
    for rank, idx in enumerate(top_indices, 1):
        mid = idx_to_movie_id[idx]
        title = movie_id_to_title.get(mid, "Unknown")
        score = sim_scores[idx]
        print(f"  {rank:2d}. {title:<45} (score: {score:.4f})")

get_similar_movies("The Dark Knight", k=10)
get_similar_movies("The Godfather", k=10)

# Generate recommendations for all test users
print("\n === Generating recommendations for all test users ===")

MAX_K = max(K_VALUES)  # generate 20, evaluate at 5/10/20
test_user_ids = test_ratings["userId"].unique()

print(f" Generating top-{MAX_K} recommendations for "
      f"{len(test_user_ids):,} test users...")

content_recs = {}  # userId -> list of recommended movieIds (length MAX_K)

for i, user_id in enumerate(test_user_ids):
    recs = get_content_recommendations(user_id, k=MAX_K, train_ratings_df=train_ratings)
    content_recs[user_id] = recs

    if (i + 1) % 10000 == 0:
        print(f" Progress: {i+1:,} / {len(test_user_ids):,} users done")

print(f" Done. Recommendations generated for {len(content_recs):,} users.")

# Quick coverage check
non_empty = sum(1 for recs in content_recs.values() if len(recs) > 0)
print(f" Users with at least 1 recommendation: {non_empty:,}")

# Save content-based recommendations
print("\n === Saving content-based recommendations ===")

with open(os.path.join(OUTPUT_DIR, "content_recs.pkl"), "wb") as f:
    pickle.dump(content_recs, f)

print(" Saved: outputs/results/content_recs.pkl")

# Also save a human-readable sample for inspection
sample_users = list(test_user_ids[:5])
print("\n Sample recommendations (first 5 test users):")
for uid in sample_users:
    recs = content_recs.get(uid, [])
    titles = [movie_id_to_title.get(mid, str(mid)) for mid in recs[:5]]
    print(f" User {uid}: {titles}")

print("\nContent-based model complete.")