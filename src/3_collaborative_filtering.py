import os
import pickle
import numpy as np
import pandas as pd
from surprise import SVD, Dataset, Reader
from surprise.model_selection import cross_validate
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

# Configuration
PROCESSED_DIR = "data/processed/"
OUTPUT_DIR = "outputs/results/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_SEED = 42
K_VALUES = [5, 10, 20]
MAX_K = max(K_VALUES)

# Load artifacts
print("=== Loading preprocessed artifacts ===")

with open(os.path.join(PROCESSED_DIR, "lookups.pkl"), "rb") as f:
    lookups = pickle.load(f)

movie_id_to_title = lookups["movie_id_to_title"]
user_id_to_idx = lookups["user_id_to_idx"]
movie_id_to_cf_idx = lookups["movie_id_to_cf_idx"]
all_user_ids = lookups["all_user_ids"]
all_movie_ids = lookups["all_movie_ids"]
ground_truth = lookups["ground_truth"]

train_ratings = pd.read_csv(os.path.join(PROCESSED_DIR, "train_ratings.csv"))
test_ratings = pd.read_csv(os.path.join(PROCESSED_DIR, "test_ratings.csv"))
rating_matrix = load_npz(os.path.join(PROCESSED_DIR, "rating_matrix.npz"))

print(f" Train ratings: {len(train_ratings):,}")
print(f" Test ratings: {len(test_ratings):,}")
print(f" Rating matrix shape: {rating_matrix.shape}")
print(f" All movies in CF: {len(all_movie_ids)}")

# Item-item collaborative filtering (baseline)
# Computes adjusted cosine similarity between items using the user-movie rating matrix
print("\n === Item-item similarity (CF baseline) ===")

# Convert sparse rating matrix to dense for cosine similarity
# Shape: (n_users, n_movies) -> transpose to (n_movies, n_users)
# so each row represents one movie's rating vector across all users
print(" Computing item-item cosine similarity...")
item_similarity = cosine_similarity(rating_matrix.T)

print(f" Item similarity matrix shape: {item_similarity.shape}")
print(f" Value range: [{item_similarity.min():.4f}, {item_similarity.max():.4f}]")

# Save for hybrid model
np.save(
    os.path.join(PROCESSED_DIR, "item_similarity_matrix.npy"),
    item_similarity
)
print(" Saved: item_similarity_matrix.npy")

# Reverse index: CF matrix column index -> movieId
cf_idx_to_movie_id = {v: k for k, v in movie_id_to_cf_idx.items()}

def get_item_item_recommendations(user_id, k):
    user_train = train_ratings[train_ratings["userId"] == user_id]
    rated_movie_ids = set(user_train["movieId"].tolist())

    # Keep only movies in the CF matrix
    seed_ids = [
        mid for mid in rated_movie_ids
        if mid in movie_id_to_cf_idx
    ]
    if not seed_ids:
        return []

    user_ratings_map = dict(zip(user_train["movieId"], user_train["rating"]))
    score_accumulator = np.zeros(len(all_movie_ids))

    for seed_id in seed_ids:
        seed_cf_idx = movie_id_to_cf_idx[seed_id]
        seed_rating = user_ratings_map.get(seed_id, 1.0)
        score_accumulator += item_similarity[seed_cf_idx] * seed_rating

    # Zero out already-rated movies
    for rated_id in rated_movie_ids:
        if rated_id in movie_id_to_cf_idx:
            score_accumulator[movie_id_to_cf_idx[rated_id]] = 0.0

    top_cf_indices = np.argsort(score_accumulator)[::-1]
    valid_recs = [
        cf_idx_to_movie_id[idx]
        for idx in top_cf_indices
        if idx in cf_idx_to_movie_id
    ]
    return valid_recs[:k]


# Generate item-item recommendations for all test users
print(f"\n === Generating top-{MAX_K} item-item recommendations "
      f"for {test_ratings['userId'].nunique():,} test users ===")

test_user_ids = test_ratings["userId"].unique()
item_item_recs = {}

for i, user_id in enumerate(test_user_ids):
    item_item_recs[user_id] = get_item_item_recommendations(user_id, k=MAX_K)
    if (i + 1) % 10000 == 0:
        print(f" Progress: {i+1:,} / {len(test_user_ids):,} users done")

print(f" Done. Item-item recs generated for {len(item_item_recs):,} users.")

with open(os.path.join(OUTPUT_DIR, "item_item_recs.pkl"), "wb") as f:
    pickle.dump(item_item_recs, f)
print(" Saved: outputs/results/item_item_recs.pkl")

# SVD collaborative filtering (primary model)
# Trained on train_ratings, predicts scores for all unrated movies per user
print("\n === SVD collaborative filtering (primary model) ===")

# Build Surprise dataset from train ratings
reader = Reader(rating_scale=(0.5, 5.0))
surprise_data = Dataset.load_from_df(
    train_ratings[["userId", "movieId", "rating"]],
    reader
)

# Hyperparameters (chosen to balance accuracy and speed)
# n_factors: number of latent dimensions
# n_epochs: number of SGD passes
# lr_all: learning rate
# reg_all: regularization to prevent overfitting
svd_model = SVD(
    n_factors=50,
    n_epochs=20,
    lr_all=0.005,
    reg_all=0.02,
    random_state=RANDOM_SEED,
    verbose=True
)

print("\n Running 3-fold cross-validation to confirm model quality...")
cv_results = cross_validate(
    svd_model,
    surprise_data,
    measures=["RMSE", "MAE"],
    cv=3,
    verbose=True
)
print(f"\n Cross-validation RMSE: {cv_results['test_rmse'].mean():.4f} "
      f"(± {cv_results['test_rmse'].std():.4f})")
print(f" Cross-validation MAE: {cv_results['test_mae'].mean():.4f} "
      f"(± {cv_results['test_mae'].std():.4f})")

# Train final model on full training set
print("\n Training final SVD model on full training set...")
trainset = surprise_data.build_full_trainset()
svd_model.fit(trainset)
print(" Svd training complete.")

# Generate SVD recommendations for all test users
print(f"\n === Generating top-{MAX_K} SVD recommendations "
      f"for {len(test_user_ids):,} test users ===")

# All movies available for recommendation
all_movie_ids_set = set(all_movie_ids)

svd_recs = {}  # userId -> ranked list of movieIds
svd_scores = {}  # userId -> dict of movieId -> predicted rating
                 # (scores saved separately for hybrid model)

for i, user_id in enumerate(test_user_ids):
    # Movies this user rated in training -> not recommend these
    user_train = train_ratings[train_ratings["userId"] == user_id]
    rated_ids = set(user_train["movieId"].tolist())
    candidate_ids = list(all_movie_ids_set - rated_ids)

    # Predict rating for every candidate movie
    predictions = [
        (mid, svd_model.predict(user_id, mid).est)
        for mid in candidate_ids
    ]

    # Sort by predicted rating descending
    predictions.sort(key=lambda x: x[1], reverse=True)

    top_preds = predictions[:MAX_K]
    svd_recs[user_id] = [mid for mid, _ in top_preds]
    svd_scores[user_id] = {mid: score for mid, score in predictions}

    if (i + 1) % 10000 == 0:
        print(f" Progress: {i+1:,} / {len(test_user_ids):,} users done")

print(f" Done. SVD recs generated for {len(svd_recs):,} users.")

# Save SVD outputs
print("\n === Saving SVD outputs ===")

with open(os.path.join(OUTPUT_DIR, "svd_recs.pkl"), "wb") as f:
    pickle.dump(svd_recs, f)

with open(os.path.join(OUTPUT_DIR, "svd_scores.pkl"), "wb") as f:
    pickle.dump(svd_scores, f)

with open(os.path.join(PROCESSED_DIR, "svd_model.pkl"), "wb") as f:
    pickle.dump(svd_model, f)

print(" Saved: outputs/results/svd_recs.pkl")
print(" Saved: outputs/results/svd_scores.pkl")
print(" Saved: data/processed/svd_model.pkl")

# Check sample recommendations
print("\n Sample SVD recommendations (first 5 test users):")
for uid in list(test_user_ids[:5]):
    recs = svd_recs.get(uid, [])[:5]
    titles = [movie_id_to_title.get(mid, str(mid)) for mid in recs]
    print(f" User {uid}: {titles}")

print("\nCollaborative filtering complete.")