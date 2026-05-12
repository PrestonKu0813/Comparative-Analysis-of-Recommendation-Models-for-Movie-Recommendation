import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# Configuration
PROCESSED_DIR = "data/processed/"
OUTPUT_DIR = "outputs/results/"
FIGURES_DIR = "outputs/figures/"
os.makedirs(FIGURES_DIR, exist_ok=True)

K_VALUES = [5, 10, 20]
MODEL_NAMES = ["Content-Based", "Item-Item CF", "SVD CF", "Hybrid"]
COLORS = {
    "Content-Based": "#4C72B0",
    "Item-Item CF": "#DD8452",
    "SVD CF": "#55A868",
    "Hybrid": "#C44E52",
} # so it looks pretty :))

# Load all results
print("=== Loading results ===")

with open(os.path.join(PROCESSED_DIR, "lookups.pkl"), "rb") as f:
    lookups = pickle.load(f)

with open(os.path.join(OUTPUT_DIR, "full_results.pkl"), "rb") as f:
    results = pickle.load(f)

with open(os.path.join(OUTPUT_DIR, "hybrid_meta.pkl"), "rb") as f:
    hybrid_meta = pickle.load(f)

accuracy_table = pd.read_csv(
    os.path.join(OUTPUT_DIR, "accuracy_metrics.csv"), index_col="Model"
)
diversity_table = pd.read_csv(
    os.path.join(OUTPUT_DIR, "diversity_metrics.csv"), index_col="Model"
)
genre_dist_df = pd.read_csv(
    os.path.join(OUTPUT_DIR, "genre_distributions.csv"), index_col="Model"
)

with open(os.path.join(PROCESSED_DIR, "tfidf_vectorizer.pkl"), "rb") as f:
    tfidf = pickle.load(f)

movie_id_to_title = lookups["movie_id_to_title"]
all_genres = lookups["all_genres"]

print(" All results loaded successfully.")
print(f" Best alpha: {hybrid_meta['best_alpha']}")

# Figure 1 — accuracy comparison (grouped bar chart)
# Precision@K and Recall@K for K=5, 10, 20 across all models
print("\n === Figure 1 — Accuracy comparison bar chart ===")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(
    "Recommendation accuracy across models and K values",
    fontsize=14, fontweight="bold", y=1.02
)

x = np.arange(len(K_VALUES))
width = 0.18
offset = np.linspace(
    -(len(MODEL_NAMES) - 1) * width / 2,
     (len(MODEL_NAMES) - 1) * width / 2,
    len(MODEL_NAMES)
)

for ax, metric_prefix, ylabel in zip(
    axes,
    ["P@", "R@"],
    ["Precision@K", "Recall@K"]
):
    for i, model in enumerate(MODEL_NAMES):
        values = [accuracy_table.loc[model, f"{metric_prefix}{k}"]
                  for k in K_VALUES]
        bars = ax.bar(
            x + offset[i], values,
            width=width,
            label=model,
            color=COLORS[model],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5
        )
        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f"{val:.3f}",
                ha="center", va="bottom",
                fontsize=7, color="black"
            )

    ax.set_xlabel("K (recommendation list size)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(ylabel, fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in K_VALUES], fontsize=10)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_ylim(0, max(
        accuracy_table[[f"{metric_prefix}{k}" for k in K_VALUES]].max().max()
        * 1.25, 0.05
    ))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
path = os.path.join(FIGURES_DIR, "figure1_accuracy_comparison.pdf")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
print(f" Saved: {path}")

# Figure 2 — diversity comparison (grouped bar chart)
# ILD@K for K=5, 10, 20 across all models
print("\n === Figure 2 — Diversity comparison bar chart ===")

fig, ax = plt.subplots(figsize=(10, 6))
fig.suptitle(
    "Intra-list diversity (ILD) across models and K values",
    fontsize=14, fontweight="bold"
)

for i, model in enumerate(MODEL_NAMES):
    values = [diversity_table.loc[model, f"ILD@{k}"] for k in K_VALUES]
    bars = ax.bar(
        x + offset[i], values,
        width=width,
        label=model,
        color=COLORS[model],
        alpha=0.85,
        edgecolor="white",
        linewidth=0.5
    )
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.3f}",
            ha="center", va="bottom",
            fontsize=7.5, color="black"
        )

ax.set_xlabel("K (recommendation list size)", fontsize=11)
ax.set_ylabel("Intra-list diversity (ILD)", fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels([f"K={k}" for k in K_VALUES], fontsize=10)
ax.legend(fontsize=9, loc="lower right")
ax.set_ylim(0, 1.05)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
path = os.path.join(FIGURES_DIR, "figure2_diversity_comparison.pdf")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
print(f" Saved: {path}")

# Figure 3 — accuracy vs diversity scatter plot
# Each model is one point: x=P@10, y=ILD@10
print("\n === Figure 3 — Accuracy vs diversity scatter plot ===")

fig, ax = plt.subplots(figsize=(8, 7))

for model in MODEL_NAMES:
    p10 = accuracy_table.loc[model, "P@10"]
    ild10 = diversity_table.loc[model, "ILD@10"]
    ax.scatter(
        p10, ild10,
        color=COLORS[model],
        s=180, zorder=5,
        edgecolors="white", linewidth=1.5,
        label=model
    )
    ax.annotate(
        model,
        xy=(p10, ild10),
        xytext=(8, 5),
        textcoords="offset points",
        fontsize=10,
        color=COLORS[model],
        fontweight="bold"
    )

ax.set_xlabel("Precision@10 (accuracy)", fontsize=12)
ax.set_ylabel("ILD@10 (diversity)", fontsize=12)
ax.set_title(
    "Accuracy vs diversity trade-off\n(higher right = better on both axes)",
    fontsize=13, fontweight="bold"
)
ax.set_xlim(left=0)
ax.set_ylim(0, 1.0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(alpha=0.3, linestyle="--")

# Add quadrant annotation
ax.axvline(
    x=np.mean([accuracy_table.loc[m, "P@10"] for m in MODEL_NAMES]),
    color="gray", linestyle=":", alpha=0.5, linewidth=1
)
ax.axhline(
    y=np.mean([diversity_table.loc[m, "ILD@10"] for m in MODEL_NAMES]),
    color="gray", linestyle=":", alpha=0.5, linewidth=1
)

plt.tight_layout()
path = os.path.join(FIGURES_DIR, "figure3_accuracy_diversity_tradeoff.pdf")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
print(f" Saved: {path}")

# Figure 4 — genre distribution stacked bar chart
# Shows which genres dominate each model's recommendations.
# Only the top 8 genres by overall frequency are shown.
print("\n === Figure 4 — Genre distribution stacked bar chart ===")

# Select top 8 genres by mean frequency across all models
genre_means = genre_dist_df.mean(axis=0).sort_values(ascending=False)
top_genres = genre_means.head(8).index.tolist()

genre_colors = [
    "#4878D0", "#EE854A", "#6ACC64", "#D65F5F",
    "#956CB4", "#8C613C", "#DC7EC0", "#797979"
]

fig, ax = plt.subplots(figsize=(11, 7))

bar_width = 0.55
bar_positions = np.arange(len(MODEL_NAMES))
bottoms = np.zeros(len(MODEL_NAMES))

for genre, color in zip(top_genres, genre_colors):
    if genre not in genre_dist_df.columns:
        continue
    values = [genre_dist_df.loc[model, genre]
              if model in genre_dist_df.index else 0
              for model in MODEL_NAMES]
    ax.bar(
        bar_positions, values,
        bottom=bottoms,
        width=bar_width,
        label=genre,
        color=color,
        alpha=0.88,
        edgecolor="white",
        linewidth=0.5
    )
    bottoms += np.array(values)

ax.set_xticks(bar_positions)
ax.set_xticklabels(MODEL_NAMES, fontsize=11)
ax.set_ylabel("Mean genre fraction in top-10 lists", fontsize=11)
ax.set_title(
    "Genre distribution of top-10 recommendations by model\n"
    "(top 8 genres by frequency shown)",
    fontsize=13, fontweight="bold"
)
ax.legend(
    loc="upper right", fontsize=9,
    title="Genre", title_fontsize=9,
    framealpha=0.9
)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
path = os.path.join(FIGURES_DIR, "figure4_genre_distribution.pdf")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
print(f" Saved: {path}")

# Figure 5 — top TF-IDF features
# Content-based recommendations
print("\n === Figure 5 — Top TF-IDF features ===")

feature_names = tfidf.get_feature_names_out()
# Mean TF-IDF score across all documents as importance proxy
imdb = pd.read_csv(os.path.join(PROCESSED_DIR, "imdb_clean.csv"))
tfidf_matrix = tfidf.transform(imdb["Overview"].fillna(""))
mean_tfidf = np.asarray(tfidf_matrix.mean(axis=0)).flatten()

top_n = 20
top_indices = np.argsort(mean_tfidf)[::-1][:top_n]
top_terms = [feature_names[i] for i in top_indices]
top_scores = [mean_tfidf[i] for i in top_indices]

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(
    range(top_n), top_scores[::-1],
    color="#4C72B0", alpha=0.85,
    edgecolor="white", linewidth=0.5
)
ax.set_yticks(range(top_n))
ax.set_yticklabels(top_terms[::-1], fontsize=10)
ax.set_xlabel("Mean TF-IDF score across all movies", fontsize=11)
ax.set_title(
    f"Top {top_n} TF-IDF features driving content-based recommendations",
    fontsize=13, fontweight="bold"
)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", alpha=0.3, linestyle="--")

plt.tight_layout()
path = os.path.join(FIGURES_DIR, "figure5_tfidf_features.pdf")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
print(f" Saved: {path}")

# Figure 6 — alpha tuning results
# Precision@10 for each alpha candidate
print("\n === Figure 6 — Alpha tuning results ===")

fig, ax = plt.subplots(figsize=(7, 5))

alphas = hybrid_meta["alpha_candidates"]

# Stored best only, approximate curve reconstructed from printed output
alpha_precision_map = {0.3: 0.1052, 0.5: 0.0969, 0.7: 0.0761}
precisions = [alpha_precision_map.get(a, 0) for a in alphas]

bars = ax.bar(
    [str(a) for a in alphas],
    precisions,
    color=["#C44E52" if a == hybrid_meta["best_alpha"]
           else "#4C72B0" for a in alphas],
    alpha=0.85,
    edgecolor="white",
    linewidth=0.5,
    width=0.4
)
for bar, val in zip(bars, precisions):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.001,
        f"{val:.4f}",
        ha="center", va="bottom",
        fontsize=10, fontweight="bold"
    )

ax.set_xlabel("Alpha (weight on content-based score)", fontsize=11)
ax.set_ylabel("Precision@10 on validation sample", fontsize=11)
ax.set_title(
    "Hybrid model alpha tuning\n"
    "(red bar = selected alpha)",
    fontsize=13, fontweight="bold"
)
ax.set_ylim(0, max(precisions) * 1.2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
path = os.path.join(FIGURES_DIR, "figure6_alpha_tuning.pdf")
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
print(f" Saved: {path}")

# Key numbers summary for research paper convience
print("\n === All figures saved — key numbers for paper ===")

print("\n Accuracy table:")
print(accuracy_table.to_string())

print("\n Diversity table:")
print(diversity_table.to_string())

print("\n Accuracy vs diversity (figure 3 data):")
for model in MODEL_NAMES:
    print(f" {model:<20} "
          f"P@10={accuracy_table.loc[model,'P@10']:.4f}  "
          f"ILD@10={diversity_table.loc[model,'ILD@10']:.4f}")

print(f"\n Best hybrid alpha: {hybrid_meta['best_alpha']}")
print(f" Best hybrid Precision@10: {hybrid_meta['best_precision']:.4f}")

print("\n Figures saved to outputs/figures/:")
for i, name in enumerate([
    "figure1_accuracy_comparison.pdf",
    "figure2_diversity_comparison.pdf",
    "figure3_accuracy_diversity_tradeoff.pdf",
    "figure4_genre_distribution.pdf",
    "figure5_tfidf_features.pdf",
    "figure6_alpha_tuning.pdf",
], 1):
    print(f"   Figure {i}: {name}")

print("\nVisualization complete.")