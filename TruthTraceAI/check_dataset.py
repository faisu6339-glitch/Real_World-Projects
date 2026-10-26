
import pandas as pd

df = pd.read_csv("data/raw/social_posts.csv")

print("Dataset shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nNumber of unique agents:", df["agent_id"].nunique())
print("Number of rounds:", df["round"].nunique())

print("\nSample posts:")
print(df[["round", "agent_id", "text"]].head(10).to_string(index=False))
