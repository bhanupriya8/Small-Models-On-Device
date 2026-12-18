
import csv
import sys
from pathlib import Path

import pandas as pd

# Import our already-tested inference function
from inference import classify_review, MODELS


# ---------------- CONFIGURATION ----------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_FILE = PROJECT_ROOT / "data" / "benchmark_dataset.csv"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RESULTS_DIR / "raw_results.csv"
WARMUP_FILE = RESULTS_DIR / "warmup_results.csv"

REPETITIONS = 3


# ---------------- CSV HELPERS ----------------

RESULT_FIELDS = [
    "model",
    "review_id",
    "repetition",
    "true_label",
    "predicted_label",
    "correct",
    "raw_output",
    "wall_time_seconds",
    "generation_time_seconds",
    "generated_tokens",
    "tokens_per_second",
    "status",
    "error"
]


def append_csv(filename, fields, row):
    """Append one result immediately and flush it to disk."""

    file_exists = filename.exists()

    with open(filename, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)

        if not file_exists or filename.stat().st_size == 0:
            writer.writeheader()

        writer.writerow(row)
        file.flush()


def get_completed_runs():
    """Find successful runs so interrupted experiments can resume."""

    completed = set()

    if not OUTPUT_FILE.exists():
        return completed

    with open(OUTPUT_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row.get("status") == "success":
                key = (
                    row["model"],
                    row["review_id"],
                    int(row["repetition"])
                )
                completed.add(key)

    return completed


# ---------------- MAIN EXPERIMENT ----------------

def main():

    if not DATASET_FILE.exists():
        print("Dataset not found:", DATASET_FILE)
        sys.exit(1)

    df = pd.read_csv(DATASET_FILE)

    if len(df) != 200:
        print("Error: Expected exactly 200 reviews.")
        sys.exit(1)

    if df["review"].isna().any() or df["label"].isna().any():
        print("Error: Dataset contains missing values.")
        sys.exit(1)

    if set(df["label"].unique()) != {"positive", "negative"}:
        print("Error: Unexpected sentiment labels.")
        sys.exit(1)

    completed = get_completed_runs()

    total_runs = len(MODELS) * len(df) * REPETITIONS

    already_done = len(completed)

    print("\nSMALL LANGUAGE MODEL BENCHMARK")
    print("=" * 60)
    print("Models:", len(MODELS))
    print("Reviews:", len(df))
    print("Repetitions:", REPETITIONS)
    print("Total measured requests:", total_runs)
    print("Previously completed:", already_done)
    print("Remaining:", total_runs - already_done)
    print("=" * 60)

    try:

        for model in MODELS:

            print(f"\n\nMODEL: {model}")
            print("-" * 60)

            # Warm-up request (not included in benchmark results)
            print("Running warm-up...")

            try:
                warmup = classify_review(
                    model,
                    df.iloc[0]["review"]
                )

                append_csv(
                    WARMUP_FILE,
                    list(warmup.keys()),
                    warmup
                )

                print("Warm-up completed.")

            except Exception as error:
                print("Warm-up failed:", error)
                print("Skipping this model for now.")
                continue

            for repetition in range(1, REPETITIONS + 1):

                print(f"\nRepetition {repetition}/{REPETITIONS}")

                for index, row in df.iterrows():

                    review_id = row["review_id"]

                    key = (model, review_id, repetition)

                    if key in completed:
                        continue

                    try:

                        result = classify_review(
                            model,
                            row["review"]
                        )

                        prediction = result["prediction"]

                        record = {
                            "model": model,
                            "review_id": review_id,
                            "repetition": repetition,
                            "true_label": row["label"],
                            "predicted_label": prediction,
                            "correct": (
                                prediction == row["label"]
                            ),
                            "raw_output": result["raw_output"],
                            "wall_time_seconds": (
                                result["wall_time_seconds"]
                            ),
                            "generation_time_seconds": (
                                result["generation_time_seconds"]
                            ),
                            "generated_tokens": (
                                result["generated_tokens"]
                            ),
                            "tokens_per_second": (
                                result["tokens_per_second"]
                            ),
                            "status": "success",
                            "error": ""
                        }

                        append_csv(
                            OUTPUT_FILE,
                            RESULT_FIELDS,
                            record
                        )

                        completed.add(key)

                    except Exception as error:

                        error_record = {
                            "model": model,
                            "review_id": review_id,
                            "repetition": repetition,
                            "true_label": row["label"],
                            "predicted_label": "invalid",
                            "correct": False,
                            "raw_output": "",
                            "wall_time_seconds": "",
                            "generation_time_seconds": "",
                            "generated_tokens": "",
                            "tokens_per_second": "",
                            "status": "error",
                            "error": str(error)
                        }

                        append_csv(
                            OUTPUT_FILE,
                            RESULT_FIELDS,
                            error_record
                        )

                    done = len(completed)

                    if done % 10 == 0:
                        print(
                            f"Completed: {done}/{total_runs}"
                        )

        print("\nBENCHMARK RUN FINISHED")
        print("=" * 60)
        print("Successful requests:", len(completed))
        print("Expected requests:", total_runs)
        print("Results saved to:", OUTPUT_FILE)

    except KeyboardInterrupt:
        print("\n\nExperiment interrupted by user.")
        print("Completed results have been saved.")
        print("Run this script again to resume.")


if __name__ == "__main__":
    main()
