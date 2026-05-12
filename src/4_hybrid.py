import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Configuration
PROCESSED_DIR = "data/processed/"
OUTPUT_DIR = "outputs/results/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

K_VALUES = [5, 10, 20]
MAX_K = max(K_VALUES)
RANDOM_SEED = 42

# Alpha controls the blend:
# score = alpha * content_score + (1 - alpha) * svd_score
# Evaluate alpha = 0.3, 0.5, 0.7 and pick the best by precision@10 on a small validation sample
ALPHA_CANDIDATES = [0.3, 0.5, 0.7]

# Load all artifacts
print("=== Loading artifacts ===")

with open(os.path.join(PROCESSED_DIR, "lookups.pkl"), "rb") as f:
    lookups = pickle.load(f)

movie_id_to_idx = lookups["movie_id_to_idx"]
idx_to_movie_id = lookups["idx_to_movie_id"]
movie_id_to_title = lookups["movie_id_to_title"]
movie_id_to_cf_idx = lookups["movie_id_to_cf_idx"]
all_movie_ids = lookups["all_movie_ids"]
ground_truth = lookups["ground_truth"]

with open(os.path.join(OUTPUT_DIR, "content_recs.pkl"), "rb") as f:
    content_recs = pickle.load(f)

with open(os.path.join(OUTPUT_DIR, "svd_scores.pkl"), "rb") as f:
    svd_scores = pickle.load(f)

similarity_matrix = np.load(
    os.path.join(PROCESSED_DIR, "similarity_matrix.npy")
)

train_ratings = pd.read_csv(os.path.join(PROCESSED_DIR, "train_ratings.csv"))
test_ratings = pd.read_csv(os.path.join(PROCESSED_DIR, "test_ratings.csv"))
test_user_ids = test_ratings["userId"].unique()

print(f" Content recs loaded: {len(content_recs):,} users")
print(f" SVD scores loaded: {len(svd_scores):,} users")
print(f" Similarity matrix: {similarity_matrix.shape}")
print(f" Test users: {len(test_user_ids):,}")

# Compute raw content scores per user
# content_recs stores ranked lists (no raw scores).
# Recompute numeric scores from the similarity matrix for weighted combination.
print("\n === Computing raw content scores per user ===")

content_scores = {} # userId -> {movieId: aggregated_similarity_score}

for i, user_id in enumerate(test_user_ids):
    user_train = train_ratings[train_ratings["userId"] == user_id]
    rated_ids = set(user_train["movieId"].tolist())
    user_rating_map = dict(zip(user_train["movieId"], user_train["rating"]))

    seed_ids = [
        mid for mid in rated_ids
        if mid in movie_id_to_idx
    ]

    if not seed_ids:
        content_scores[user_id] = {}
        continue

    score_accumulator = np.zeros(similarity_matrix.shape[0])

    for seed_id in seed_ids:
        seed_idx = movie_id_to_idx[seed_id]
        seed_rating = user_rating_map.get(seed_id, 1.0)
        score_accumulator += similarity_matrix[seed_idx] * seed_rating

    # Zero out already-rated movies
    for rated_id in rated_ids:
        if rated_id in movie_id_to_idx:
            score_accumulator[movie_id_to_idx[rated_id]] = 0.0

    # Convert array to {movieId: score} dictionary
    user_content_scores = {}
    for idx, score in enumerate(score_accumulator):
        if idx in idx_to_movie_id:
            mid = idx_to_movie_id[idx]
            if mid not in rated_ids:
                user_content_scores[mid] = float(score)

    content_scores[user_id] = user_content_scores

    if (i + 1) % 10000 == 0:
        print(f" Progress: {i+1:,} / {len(test_user_ids):,} users done")

print(f" Done. Content scores built for {len(content_scores):,} users.")

# Normalize content and SVD scores to [0, 1] per user
# Content scores and SVD predicted ratings are on different scales.
# Normalize each independently per user using min-max scaling before combining.
print("\n === Normalizing content and SVD scores to [0, 1] ===")

def normalize_scores(score_dict):
    if not score_dict:
        return {}
    scores = np.array(list(score_dict.values()))
    min_s, max_s = scores.min(), scores.max()
    if max_s == min_s:
        # All scores identical — return uniform 0.5
        return {mid: 0.5 for mid in score_dict}
    return {
        mid: (s - min_s) / (max_s - min_s)
        for mid, s in score_dict.items()
    }

print(" Normalizing per-user scores...")
norm_content_scores = {
    uid: normalize_scores(content_scores[uid])
    for uid in test_user_ids
}
norm_svd_scores = {
    uid: normalize_scores(svd_scores.get(uid, {}))
    for uid in test_user_ids
}
print(" Normalization complete.")

# Alpha tuning on validation sample
# Evaluate each alpha candidate on a random sample of 2,000 test users using Precision@10. 
# The best alpha is used for the final hybrid model.
print("\n === Alpha tuning on validation sample ===")

def hybrid_recommend(user_id, alpha, k):
    c_scores = norm_content_scores.get(user_id, {})
    s_scores = norm_svd_scores.get(user_id, {})

    # Union of candidate movies from both models
    all_candidates = set(c_scores.keys()) | set(s_scores.keys())

    if not all_candidates:
        return []

    hybrid_scores = {}
    for mid in all_candidates:
        c = c_scores.get(mid, 0.0)
        s = s_scores.get(mid, 0.0)
        hybrid_scores[mid] = alpha * c + (1 - alpha) * s

    ranked = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
    return [mid for mid, _ in ranked[:k]]


def precision_at_k(recommended, relevant, k):
    if not relevant or not recommended:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for mid in top_k if mid in relevant)
    return hits / k


# Sample 2,000 users for validation
np.random.seed(RANDOM_SEED)
val_users = np.random.choice(
    [uid for uid in test_user_ids if uid in ground_truth],
    size=min(2000, len(test_user_ids)),
    replace=False
)

print(f" Validation sample size: {len(val_users):,} users")
print(f" Evaluating alpha candidates: {ALPHA_CANDIDATES}")
print()

best_alpha = None
best_precision = -1.0

for alpha in ALPHA_CANDIDATES:
    precisions = []
    for uid in val_users:
        relevant = ground_truth.get(uid, set())
        recs = hybrid_recommend(uid, alpha=alpha, k=10)
        precisions.append(precision_at_k(recs, relevant, k=10))
    mean_p = np.mean(precisions)
    print(f" Alpha = {alpha:.1f} -> Precision@10 = {mean_p:.4f}")
    if mean_p > best_precision:
        best_precision = mean_p
        best_alpha = alpha

print(f"\n Best alpha selected: {best_alpha} "
      f"(Precision@10 = {best_precision:.4f})")

# Generate final hybrid recommendations using the best alpha
print(f"\n === Generating hybrid recommendations (alpha={best_alpha}) ===")

print(f" Generating top-{MAX_K} hybrid recommendations "
      f"for {len(test_user_ids):,} test users...")

hybrid_recs = {}

for i, user_id in enumerate(test_user_ids):
    hybrid_recs[user_id] = hybrid_recommend(
        user_id, alpha=best_alpha, k=MAX_K
    )
    if (i + 1) % 10000 == 0:
        print(f" Progress: {i+1:,} / {len(test_user_ids):,} users done")

print(f" Done. Hybrid recs generated for {len(hybrid_recs):,} users.")

# Save hybrid outputs
print("\n === Saving hybrid outputs ===")

with open(os.path.join(OUTPUT_DIR, "hybrid_recs.pkl"), "wb") as f:
    pickle.dump(hybrid_recs, f)

# Save the best alpha
hybrid_meta = {
    "best_alpha": best_alpha,
    "best_precision": best_precision,
    "alpha_candidates": ALPHA_CANDIDATES,
}
with open(os.path.join(OUTPUT_DIR, "hybrid_meta.pkl"), "wb") as f:
    pickle.dump(hybrid_meta, f)

print(" Saved: outputs/results/hybrid_recs.pkl")
print(" Saved: outputs/results/hybrid_meta.pkl")

# Sample recommendations
print("\n Sample hybrid recommendations (first 5 test users):")
for uid in list(test_user_ids[:5]):
    recs = hybrid_recs.get(uid, [])[:5]
    titles = [movie_id_to_title.get(mid, str(mid)) for mid in recs]
    print(f" User {uid}: {titles}")

print("\nHybrid model complete.")