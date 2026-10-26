
from datasets import load_dataset
import pandas as pd
from pathlib import Path

# 1. Define the dataset repository
DATASET_NAME = "ranausmans/synthetic-social-networks"

# 2. Define the local output directory
OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "social_posts.csv"

print("Loading the synthetic social network dataset...")

# 3. Stream the training split instead of downloading
#    the entire dataset into memory
ds = load_dataset(
    DATASET_NAME,
    split="train",
    streaming=True
)

# 4. Start with 5,000 rows for our first prototype
rows = list(ds.take(5000))

# 5. Convert the records into a Pandas DataFrame
df = pd.DataFrame(rows)

# 6. Save the dataset as a local CSV file
df.to_csv(OUTPUT_FILE, index=False)

# 7. Display basic information
print("\nDataset downloaded successfully!")
print("Number of rows:", len(df))
print("Number of columns:", len(df.columns))
print("Columns:", df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print(f"\nSaved dataset to: {OUTPUT_FILE.resolve()}")
