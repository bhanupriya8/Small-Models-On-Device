
from datasets import load_dataset
import pandas as pd
from pathlib import Path

# Reproducibility settings
SEED = 42
SAMPLES_PER_CLASS = 100

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = DATA_DIR / "benchmark_dataset.csv"

print("Loading GLUE SST-2 validation dataset...")

dataset = load_dataset(
    "nyu-mll/glue",
    "sst2",
    split="validation"
)

df = dataset.to_pandas()

# Keep only valid sentiment labels
df = df[df["label"].isin([0, 1])].copy()

# Separate positive and negative reviews
negative = df[df["label"] == 0].sample(
    n=SAMPLES_PER_CLASS,
    random_state=SEED
)

positive = df[df["label"] == 1].sample(
    n=SAMPLES_PER_CLASS,
    random_state=SEED
)

# Combine and shuffle both classes
sampled = pd.concat(
    [negative, positive],
    ignore_index=True
)

sampled = sampled.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

# Create clean experiment columns
final_df = pd.DataFrame({
    "review_id": [
        f"review_{i + 1:03d}"
        for i in range(len(sampled))
    ],
    "review": sampled["sentence"],
    "label": sampled["label"].map({
        0: "negative",
        1: "positive"
    })
})

# Save dataset
final_df.to_csv(OUTPUT_FILE, index=False)

# Verify dataset
print("\nDATASET PREPARATION COMPLETE")
print("=" * 45)

print("Total reviews:", len(final_df))
print("\nClass distribution:")
print(final_df["label"].value_counts())

print("\nMissing values:")
print(final_df.isnull().sum())

print("\nSaved to:", OUTPUT_FILE)

assert len(final_df) == 200
assert final_df["label"].value_counts().to_dict() == {
    "negative": 100,
    "positive": 100
}
assert final_df["review"].notna().all()

print("\nAll dataset checks passed!")
