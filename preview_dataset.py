import pandas as pd
df = pd.read_csv('data/raw/imdb_top_1000.csv')

print("=== Imdb_top_1000 ===")

print(df.shape)
print(df.columns.tolist())
print(df.head())
print(df.isnull().sum()) # missing values per column
print(df['Genre'].value_counts().head(20)) # know genre format

print("=== Ratings ===")

ratings = pd.read_csv('data/raw/rating.csv')
print(ratings.shape)
print(ratings.head())
print(ratings['rating'].value_counts())
print("number of unique users: ", ratings['userId'].nunique())
print("number of unique movies: ", ratings['movieId'].nunique())

print("=== Links ===")

links = pd.read_csv('data/raw/link.csv')
print(links.head())
print(links.columns.tolist())  # confirm imdbId column exists
print(links.isnull().sum())

print(links['imdbId'].head(10))
# Then check what format the IMDb dataset uses for its IDs
print(df.columns.tolist())  # see if there's an ID column at all

# Both dataset don't share the same movieID
# Apply movie title + year merge stategy considering edge cases in merge_dataset.py