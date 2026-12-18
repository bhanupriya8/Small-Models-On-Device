
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
PLOTS_DIR = PROJECT_ROOT / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_FILE = RESULTS_DIR / "model_summary.csv"

# Load evaluated results
df = pd.read_csv(SUMMARY_FILE)

# Consistent model display names
model_names = {
    "qwen2.5:0.5b": "Qwen 2.5 0.5B",
    "qwen2.5:1.5b": "Qwen 2.5 1.5B",
    "llama3.2:1b": "Llama 3.2 1B"
}

df["display_name"] = df["model"].map(model_names)

if df["display_name"].isna().any():
    raise ValueError("Unexpected model found in summary file.")


# ----------------------------------
# 1. Accuracy comparison
# ----------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    df["display_name"],
    df["accuracy"] * 100
)

plt.ylabel("Accuracy (%)")
plt.xlabel("Model")
plt.title("Sentiment Classification Accuracy")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "accuracy_comparison.png",
    dpi=300
)

plt.close()


# ----------------------------------
# 2. Mean vs P95 latency
# ----------------------------------

plt.figure(figsize=(9, 5))

x = range(len(df))
width = 0.35

plt.bar(
    [i - width / 2 for i in x],
    df["mean_latency_seconds"],
    width,
    label="Mean latency"
)

plt.bar(
    [i + width / 2 for i in x],
    df["p95_latency_seconds"],
    width,
    label="P95 latency"
)

plt.xticks(
    list(x),
    df["display_name"]
)

plt.ylabel("Latency (seconds)")
plt.xlabel("Model")
plt.title("Mean and P95 Inference Latency")
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "latency_comparison.png",
    dpi=300
)

plt.close()


# ----------------------------------
# 3. Token generation speed
# ----------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    df["display_name"],
    df["mean_tokens_per_second"]
)

plt.ylabel("Tokens per second")
plt.xlabel("Model")
plt.title("Average Token Generation Speed")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "generation_speed.png",
    dpi=300
)

plt.close()


# ----------------------------------
# 4. Quality vs latency
# ----------------------------------

plt.figure(figsize=(9, 6))

plt.scatter(
    df["mean_latency_seconds"],
    df["accuracy"] * 100,
    s=130
)

for _, row in df.iterrows():

    plt.annotate(
        row["display_name"],
        (
            row["mean_latency_seconds"],
            row["accuracy"] * 100
        ),
        xytext=(7, 7),
        textcoords="offset points"
    )

plt.xlabel("Mean inference latency (seconds)")
plt.ylabel("Accuracy (%)")
plt.title("Model Quality vs. Inference Latency")

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "quality_vs_latency.png",
    dpi=300
)

plt.close()


# ----------------------------------
# Completion report
# ----------------------------------

print("\nGRAPH GENERATION COMPLETE")
print("=" * 45)

for file in sorted(PLOTS_DIR.glob("*.png")):
    print(file.name, "-", file.stat().st_size, "bytes")

print("\nAll four graphs saved successfully.")
