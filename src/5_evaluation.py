import os
import pickle
import numpy as np
import pandas as pd

# Configuration
PROCESSED_DIR = "data/processed/"
OUTPUT_DIR = "outputs/results/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

K_VALUES = [5, 10, 20]
MIN_RATING = 4.0  # relevance threshold (must match preprocessing)

# Load all artifacts
print("=== Loading all artifacts ===")

with open(os.path.join(PROCESSED_DIR, "lookups.pkl"), "rb") as f:
    lookups = pickle.load(f)

ground_truth = lookups["ground_truth"]
movie_id_to_title = lookups["movie_id_to_title"]
all_genres = lookups["all_genres"]
genre_cols = lookups["genre_cols"]

with open(os.path.join(OUTPUT_DIR, "content_recs.pkl"), "rb") as f:
    content_recs = pickle.load(f)
with open(os.path.join(OUTPUT_DIR, "item_item_recs.pkl"), "rb") as f:
    item_item_recs = pickle.load(f)
with open(os.path.join(OUTPUT_DIR, "svd_recs.pkl"), "rb") as f:
    svd_recs = pickle.load(f)
with open(os.path.join(OUTPUT_DIR, "hybrid_recs.pkl"), "rb") as f:
    hybrid_recs = pickle.load(f)
with open(os.path.join(OUTPUT_DIR, "hybrid_meta.pkl"), "rb") as f:
    hybrid_meta = pickle.load(f)

imdb = pd.read_csv(os.path.join(PROCESSED_DIR, "imdb_clean.csv"))

# Build movieId -> genre set lookup
movie_genre_lookup = {}
for _, row in imdb.iterrows():
    mid = int(row["movieId"])
    genres = set(
        g for g in all_genres
        if row.get(f"genre_{g.replace(' ', '_').replace('-', '_')}", 0) == 1
    )
    movie_genre_lookup[mid] = genres

print(f" Ground truth users: {len(ground_truth):,}")
print(f" Content recs users: {len(content_recs):,}")
print(f" Item-item recs users: {len(item_item_recs):,}")
print(f" SVD recs users: {len(svd_recs):,}")
print(f" Hybrid recs users: {len(hybrid_recs):,}")
print(f" Best alpha: {hybrid_meta['best_alpha']}")

# Define evaluation metrics
print("\n === Defining evaluation metrics ===")

def precision_at_k(recommended, relevant, k):
    """
    Fraction of top-k recommendations that are relevant.
    P@K = |hits in top-k| / k
    """
    if not relevant or not recommended:
        return 0.0
    hits = sum(1 for mid in recommended[:k] if mid in relevant)
    return hits / k


def recall_at_k(recommended, relevant, k):
    """
    Fraction of all relevant items that appear in top-k.
    R@K = |hits in top-k| / |relevant|
    """
    if not relevant or not recommended:
        return 0.0
    hits = sum(1 for mid in recommended[:k] if mid in relevant)
    return hits / len(relevant)


def average_precision(recommended, relevant, k):
    """
    Average Precision for a single user up to cutoff k.
    AP = (1/|relevant|) * sum of P@i for each relevant item at position i
    """
    if not relevant or not recommended:
        return 0.0
    score = 0.0
    hits = 0
    for i, mid in enumerate(recommended[:k], 1):
        if mid in relevant:
            hits += 1
            score += hits / i
    return score / min(len(relevant), k)


def genre_dissimilarity(genres_a, genres_b):
    """
    1 - Jaccard similarity between two genre sets.
    = 1 - |intersection| / |union|
    Returns 1.0 (max dissimilarity) if either set is empty.
    """
    if not genres_a or not genres_b:
        return 1.0
    intersection = len(genres_a & genres_b)
    union = len(genres_a | genres_b)
    if union == 0:
        return 1.0
    return 1.0 - (intersection / union)


def intra_list_diversity(recommended, k):
    """
    Average pairwise genre dissimilarity across the top-k list.
    ILD = mean of genre_dissimilarity(i, j) for all pairs i != j in top-k.
    Measures how genre-diverse the recommendation list is.
    """
    top_k = recommended[:k]
    if len(top_k) < 2:
        return 0.0
    pairs = []
    n = len(top_k)
    for i in range(n):
        for j in range(i + 1, n):
            genres_i = movie_genre_lookup.get(top_k[i], set())
            genres_j = movie_genre_lookup.get(top_k[j], set())
            pairs.append(genre_dissimilarity(genres_i, genres_j))
    return np.mean(pairs) if pairs else 0.0

print(" Metrics defined: Precision@K, Recall@K, MAP@K, ILD@K")

# Compute all metrics for all models
print("\n === Computing metrics for all models ===")

MODELS = {
    "Content-Based": content_recs,
    "Item-Item CF": item_item_recs,
    "SVD CF": svd_recs,
    "Hybrid": hybrid_recs,
}

# Only evaluate users who appear in ground truth AND have recs
eval_user_ids = set(ground_truth.keys())

results = {}  # model_name -> {metric_name: mean_value}

for model_name, recs_dict in MODELS.items():
    print(f"\n Evaluating: {model_name}")

    # Per-user metric storage
    per_user = {
        f"P@{k}": [] for k in K_VALUES
    }
    per_user.update({f"R@{k}": [] for k in K_VALUES})
    per_user.update({f"AP@{k}": [] for k in K_VALUES})
    per_user.update({f"ILD@{k}": [] for k in K_VALUES})

    common_users = eval_user_ids & set(recs_dict.keys())
    print(f"   Users evaluated: {len(common_users):,}")

    for user_id in common_users:
        relevant = ground_truth[user_id]
        recommended = recs_dict[user_id]

        for k in K_VALUES:
            per_user[f"P@{k}"].append(
                precision_at_k(recommended, relevant, k)
            )
            per_user[f"R@{k}"].append(
                recall_at_k(recommended, relevant, k)
            )
            per_user[f"AP@{k}"].append(
                average_precision(recommended, relevant, k)
            )
            per_user[f"ILD@{k}"].append(
                intra_list_diversity(recommended, k)
            )

    # Aggregate means and standard deviations
    model_results = {}
    for metric, values in per_user.items():
        arr = np.array(values)
        model_results[metric] = arr.mean()
        model_results[f"{metric}_std"] = arr.std()

    results[model_name] = model_results

    for k in K_VALUES:
        print(f"K={k:2d} | "
              f"P@K={model_results[f'P@{k}']:.4f}  "
              f"R@K={model_results[f'R@{k}']:.4f}  "
              f"AP@K={model_results[f'AP@{k}']:.4f}  "
              f"ILD@K={model_results[f'ILD@{k}']:.4f}")

# Build summary tables
print("\n === Building summary tables ===")

# Accuracy table (P, R, MAP at K=5, 10, 20)
accuracy_rows = []
for model_name, res in results.items():
    row = {"Model": model_name}
    for k in K_VALUES:
        row[f"P@{k}"] = round(res[f"P@{k}"], 4)
        row[f"R@{k}"] = round(res[f"R@{k}"], 4)
        row[f"MAP@{k}"] = round(res[f"AP@{k}"], 4)
    accuracy_rows.append(row)

accuracy_table = pd.DataFrame(accuracy_rows).set_index("Model")

# Diversity table (ILD at K=5, 10, 20)
diversity_rows = []
for model_name, res in results.items():
    row = {"Model": model_name}
    for k in K_VALUES:
        row[f"ILD@{k}"] = round(res[f"ILD@{k}"], 4)
    diversity_rows.append(row)

diversity_table = pd.DataFrame(diversity_rows).set_index("Model")

print("\n Accuracy metrics:")
print(accuracy_table.to_string())

print("\n Diversity metrics (intra-list diversity):")
print(diversity_table.to_string())

# Genre distribution analysis
# Computes the average fraction of each genre across top-10 lists per model.
# Used to generate the stacked bar chart in visualization.
print("\n === Genre distribution analysis ===")

K_GENRE = 10
genre_distributions = {}  # model_name -> {genre: mean_fraction}

for model_name, recs_dict in MODELS.items():
    genre_counts = {g: [] for g in all_genres}

    common_users = eval_user_ids & set(recs_dict.keys())

    for user_id in common_users:
        top_k = recs_dict[user_id][:K_GENRE]
        if not top_k:
            continue

        # Count genre occurrences in this user's top-10
        list_genre_counts = {g: 0 for g in all_genres}
        for mid in top_k:
            for genre in movie_genre_lookup.get(mid, set()):
                if genre in list_genre_counts:
                    list_genre_counts[genre] += 1

        # Normalize by list length to get fraction
        for g in all_genres:
            genre_counts[g].append(list_genre_counts[g] / len(top_k))

    # Mean fraction per genre across all users
    genre_distributions[model_name] = {
        g: np.mean(vals) for g, vals in genre_counts.items()
    }

# Build genre distribution DataFrame
genre_dist_df = pd.DataFrame(genre_distributions).T
genre_dist_df.index.name = "Model"

print(f"\n Genre distribution across top-{K_GENRE} lists (mean fraction):")
print(genre_dist_df.round(4).to_string())

# Accuracy vs diversity trade-off summary
print("\n === Accuracy vs diversity trade-off ===")

print(f"\n {'Model':<20} {'P@10':>8} {'ILD@10':>8}")
print("  " + "-" * 38)
for model_name, res in results.items():
    print(f" {model_name:<20} "
          f"{res['P@10']:>8.4f} "
          f"{res['ILD@10']:>8.4f}")

# Save all results
print("\n === Saving results ===")

accuracy_table.to_csv(os.path.join(OUTPUT_DIR, "accuracy_metrics.csv"))
diversity_table.to_csv(os.path.join(OUTPUT_DIR, "diversity_metrics.csv"))
genre_dist_df.to_csv(os.path.join(OUTPUT_DIR, "genre_distributions.csv"))

with open(os.path.join(OUTPUT_DIR, "full_results.pkl"), "wb") as f:
    pickle.dump(results, f)

print(" Saved: outputs/results/accuracy_metrics.csv")
print(" Saved: outputs/results/diversity_metrics.csv")
print(" Saved: outputs/results/genre_distributions.csv")
print(" Saved: outputs/results/full_results.pkl")

print("\nEvaluation complete.")