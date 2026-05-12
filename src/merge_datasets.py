import pandas as pd
import re
import os

# Configuration
RAW_DIR = "data/raw/"
OUT_DIR = "data/processed/"
os.makedirs(OUT_DIR, exist_ok=True)

# Load raw files
print("=== Loading raw files ===")
imdb = pd.read_csv(os.path.join(RAW_DIR, "imdb_top_1000.csv"))
movies = pd.read_csv(os.path.join(RAW_DIR, "movie.csv"))
ratings = pd.read_csv(os.path.join(RAW_DIR, "rating.csv"))

print(f" IMDb movies: {len(imdb):,}")
print(f" MovieLens movies: {len(movies):,}")
print(f" MovieLens ratings: {len(ratings):,}")

# Filter ratings
# Keep users with >=50 ratings, movies with >=100 ratings
print("\n === Filtering ratings ===")
user_counts = ratings["userId"].value_counts()
movie_counts = ratings["movieId"].value_counts()

active_users = user_counts[user_counts >= 50].index
active_movies = movie_counts[movie_counts >= 100].index

filtered_ratings = ratings[
    ratings["userId"].isin(active_users) &
    ratings["movieId"].isin(active_movies)
]

print(f" Ratings after filter: {len(filtered_ratings):,}")
print(f" Active users: {filtered_ratings['userId'].nunique():,}")
print(f" Active movies: {filtered_ratings['movieId'].nunique():,}")

# Clean MovieLens titles
# MovieLens has two major formatting differences vs IMDb:
#
# Issue 1: Articles moved to end:
#   "Shawshank Redemption, The (1994)" vs IMDb "The Shawshank Redemption"
#   Fix: move ", the" / ", a" / ", an" back to the front
#
# Issue 2: Foreign/alternative titles in parentheses:
#   "Spirited Away (Sen to Chihiro no kamikakushi) (2001)"
#   "City of God (Cidade de Deus) (2002)"
#   "Seven (a.k.a. Se7en) (1995)"
#   Fix: extract anything inside parentheses as an extra lookup key
print("\n === Cleaning MovieLens titles ===")

def clean_movielens_title(raw_title):
    # Extract year
    year_match = re.search(r"\((\d{4})\)$", raw_title.strip())
    year = year_match.group(1) if year_match else None

    # Remove the year from the end
    title_no_year = re.sub(r"\s*\(\d{4}\)$", "", raw_title.strip()).strip()

    # Collect all parenthetical groups as alternative titles
    # e.g. "(Sen to Chihiro no kamikakushi)", "(a.k.a. Se7en)", "(Cidade de Deus)"
    alternatives = []
    paren_contents = re.findall(r"\(([^)]+)\)", title_no_year)
    for content in paren_contents:
        # Clean "a.k.a." prefix if present
        clean_content = re.sub(r"a\.k\.a\.\s*", "", content, flags=re.IGNORECASE)
        alternatives.append(clean_content.strip().lower())

    # Strip all parenthetical groups to get the bare main title
    main_title = re.sub(r"\s*\([^)]*\)", "", title_no_year).strip().lower()

    # Fix the article: move ", the" / ", a" / ", an" from end back to front
    # e.g. "shawshank redemption, the" -> "the shawshank redemption"
    article_fixed = main_title
    for article in [", the", ", a", ", an"]:
        if main_title.endswith(article):
            core = main_title[: -len(article)].strip()
            article_word = article.replace(", ", "")
            article_fixed = f"{article_word} {core}"
            break

    return year, article_fixed, alternatives


# Build lookup: (clean_title, year) -> movieId
# Store both the article-fixed main title and every alternative
print(" Building title lookup dictionary...")
lookup = {}  # (title_string, year_string) -> movieId

for _, row in movies.iterrows():
    year, main_title, alternatives = clean_movielens_title(row["title"])

    # Register the main (article-fixed) title
    lookup[(main_title, str(year))] = row["movieId"]

    # Register every alternative title under the same year
    for alt in alternatives:
        if alt:  # skip empty strings
            lookup[(alt, str(year))] = row["movieId"]

print(f" Lookup keys built: {len(lookup):,}")

# Match IMDb titles to MovieLens IDs
print("\n === Matching IMDb titles to MovieLens IDs ===")

def find_movie_id(series_title, released_year):
    year = str(released_year).strip()
    clean = series_title.strip().lower()

    # Strategy 1: match with year
    if (clean, year) in lookup:
        return lookup[(clean, year)]

    # Strategy 2: match without year
    for (t, y), mid in lookup.items():
        if t == clean:
            return mid

    return None


imdb["movieId"] = imdb.apply(
    lambda row: find_movie_id(row["Series_Title"], row["Released_Year"]),
    axis=1
)

matched = imdb[imdb["movieId"].notna()].copy()
unmatched = imdb[imdb["movieId"].isna()].copy()
matched["movieId"] = matched["movieId"].astype(int)

print(f" IMDb total: {len(imdb)}")
print(f" Matched: {len(matched)}")
print(f" Unmatched: {len(unmatched)}")

# Restrict ratings to matched movies
print("\n === Restricting ratings to matched movies ===")
matched_ids = set(matched["movieId"].unique())
final_ratings = filtered_ratings[filtered_ratings["movieId"].isin(matched_ids)]

n_users = final_ratings["userId"].nunique()
n_movies = final_ratings["movieId"].nunique()
n_ratings = len(final_ratings)
sparsity = 1 - (n_ratings / (n_users * n_movies))

print(f" Final ratings: {n_ratings:,}")
print(f" Final users: {n_users:,}")
print(f" Final movies: {n_movies:,}")
print(f" Sparsity: {sparsity:.4%}")

# Report unmatched movies (for justification in the research paper)
print("\n === Unmatched movies ===")
print(unmatched[["Series_Title", "Released_Year"]].to_string(index=False))

# Save processed files
print("\n === Saving processed files ===")
matched.to_csv(os.path.join(OUT_DIR, "imdb_matched.csv"), index=False)
final_ratings.to_csv(os.path.join(OUT_DIR, "ratings_filtered.csv"), index=False)

print(f" Saved: data/processed/imdb_matched.csv ({len(matched)} rows)")
print(f" Saved: data/processed/ratings_filtered.csv ({len(final_ratings):,} rows)")
print("\nDone.")