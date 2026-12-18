
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "experiments" / "results" / "raw_results.csv"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "results"

EXPECTED_REVIEWS = 200
EXPECTED_REPETITIONS = 3
EXPECTED_PER_MODEL = EXPECTED_REVIEWS * EXPECTED_REPETITIONS

LABELS = ["negative", "positive"]


def calculate_metrics(df):

    y_true = df["true_label"].astype(str).str.lower()
    y_pred = df["predicted_label"].fillna("invalid").astype(str).str.lower()

    total = len(df)

    # Invalid predictions and failed requests count as incorrect.
    correct = (
        (y_true == y_pred) &
        (df["status"] == "success")
    )

    accuracy = correct.sum() / total if total else 0

    # Calculate positive-class metrics.
    tp = ((y_true == "positive") & (y_pred == "positive")).sum()
    fp = ((y_true != "positive") & (y_pred == "positive")).sum()
    fn = ((y_true == "positive") & (y_pred != "positive")).sum()

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    # Calculate macro F1 across both sentiment classes.
    class_f1_scores = []

    for label in LABELS:

        class_tp = ((y_true == label) & (y_pred == label)).sum()
        class_fp = ((y_true != label) & (y_pred == label)).sum()
        class_fn = ((y_true == label) & (y_pred != label)).sum()

        class_precision = (
            class_tp / (class_tp + class_fp)
            if class_tp + class_fp else 0
        )

        class_recall = (
            class_tp / (class_tp + class_fn)
            if class_tp + class_fn else 0
        )

        class_f1 = (
            2 * class_precision * class_recall /
            (class_precision + class_recall)
            if class_precision + class_recall else 0
        )

        class_f1_scores.append(class_f1)

    macro_f1 = np.mean(class_f1_scores)

    # Count invalid model responses.
    invalid_count = (
        ~y_pred.isin(LABELS)
    ).sum()

    error_count = (df["status"] != "success").sum()

    # Performance measurements.
    latency = pd.to_numeric(
        df["wall_time_seconds"], errors="coerce"
    ).dropna()

    generation_time = pd.to_numeric(
        df["generation_time_seconds"], errors="coerce"
    ).dropna()

    token_speed = pd.to_numeric(
        df["tokens_per_second"], errors="coerce"
    ).dropna()

    return {
        "total_requests": total,
        "unique_reviews": df["review_id"].nunique(),
        "accuracy": accuracy,
        "precision_positive": precision,
        "recall_positive": recall,
        "f1_positive": f1,
        "macro_f1": macro_f1,
        "invalid_responses": invalid_count,
        "request_errors": error_count,
        "mean_latency_seconds": latency.mean(),
        "median_latency_seconds": latency.median(),
        "p95_latency_seconds": latency.quantile(0.95),
        "mean_generation_seconds": generation_time.mean(),
        "mean_tokens_per_second": token_speed.mean(),
        "measured_latency_requests": len(latency)
    }


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "model", "review_id", "repetition",
        "true_label", "predicted_label",
        "wall_time_seconds", "generation_time_seconds",
        "tokens_per_second", "status"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    expected_models = {
        "qwen2.5:0.5b",
        "qwen2.5:1.5b",
        "llama3.2:1b"
    }

    if set(df["model"].unique()) != expected_models:
        raise ValueError("Unexpected or missing models in results.")

    # Validate each model's experimental coverage.
    for model, group in df.groupby("model"):

        if len(group) != EXPECTED_PER_MODEL:
            raise ValueError(
                f"{model}: expected {EXPECTED_PER_MODEL} rows, "
                f"found {len(group)}"
            )

        if group["review_id"].nunique() != EXPECTED_REVIEWS:
            raise ValueError(
                f"{model}: expected 200 unique reviews."
            )

        if group.duplicated(
            subset=["review_id", "repetition"]
        ).any():
            raise ValueError(
                f"{model}: duplicate review/repetition records found."
            )

        repetition_counts = group["repetition"].value_counts()

        if any(
            repetition_counts.get(rep, 0) != EXPECTED_REVIEWS
            for rep in range(1, EXPECTED_REPETITIONS + 1)
        ):
            raise ValueError(
                f"{model}: incorrect repetition coverage."
            )

    # Overall model summary.
    summaries = []

    for model, group in df.groupby("model"):

        metrics = calculate_metrics(group)
        metrics["model"] = model
        summaries.append(metrics)

    summary_df = pd.DataFrame(summaries)

    columns = ["model"] + [
        col for col in summary_df.columns if col != "model"
    ]

    summary_df = summary_df[columns]

    summary_file = OUTPUT_DIR / "model_summary.csv"
    summary_df.to_csv(summary_file, index=False)

    # Calculate metrics separately for each repetition.
    repetition_results = []

    for (model, repetition), group in df.groupby(
        ["model", "repetition"]
    ):

        metrics = calculate_metrics(group)
        metrics["model"] = model
        metrics["repetition"] = repetition

        repetition_results.append(metrics)

    repetition_df = pd.DataFrame(repetition_results)

    repetition_file = OUTPUT_DIR / "per_repetition_summary.csv"
    repetition_df.to_csv(repetition_file, index=False)

    # Display readable results.
    display_columns = [
        "model",
        "accuracy",
        "precision_positive",
        "recall_positive",
        "f1_positive",
        "macro_f1",
        "mean_latency_seconds",
        "median_latency_seconds",
        "p95_latency_seconds",
        "mean_tokens_per_second",
        "invalid_responses",
        "request_errors"
    ]

    print("\nMODEL EVALUATION RESULTS")
    print("=" * 90)

    print(
        summary_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nVALIDATION PASSED")
    print("All models have 200 reviews x 3 repetitions.")

    print("\nSaved files:")
    print(summary_file)
    print(repetition_file)


if __name__ == "__main__":
    main()
