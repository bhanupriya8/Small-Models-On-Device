
import time
import requests
import re

OLLAMA_URL = "http://localhost:11434/api/generate"

MODELS = [
    "qwen2.5:0.5b",
    "qwen2.5:1.5b",
    "llama3.2:1b"
]


def classify_review(model, review):
    prompt = f"""
You are a sentiment classification system.

Classify the following movie review.

Return exactly ONE word:
positive
or
negative

Do not provide an explanation.

Review: {review}

Answer:
"""

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_predict": 10
        },
        "keep_alive": "5m"
    }

    start_time = time.perf_counter()

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=300
    )

    wall_time = time.perf_counter() - start_time
    response.raise_for_status()

    result = response.json()

    raw_output = result.get("response", "").strip()

    # Accept only a single positive/negative label.
    match = re.fullmatch(
        r"(positive|negative)[.!]?",
        raw_output,
        re.IGNORECASE
    )

    prediction = match.group(1).lower() if match else "invalid"

    eval_count = result.get("eval_count", 0)
    eval_duration = result.get("eval_duration", 0)

    tokens_per_second = (
        eval_count / (eval_duration / 1_000_000_000)
        if eval_duration > 0 else 0
    )

    return {
        "model": model,
        "prediction": prediction,
        "raw_output": raw_output,
        "wall_time_seconds": wall_time,
        "generation_time_seconds": (
            result.get("eval_duration", 0) / 1_000_000_000
        ),
        "generated_tokens": eval_count,
        "tokens_per_second": tokens_per_second
    }


if __name__ == "__main__":

    test_review = (
        "The movie was fantastic and I loved every minute."
    )

    print("\nLOCAL MODEL INFERENCE TEST")
    print("=" * 55)

    for model in MODELS:
        print(f"\nTesting: {model}")

        try:
            result = classify_review(model, test_review)

            print("Prediction:", result["prediction"])
            print("Raw output:", result["raw_output"])
            print(
                "Wall latency:",
                round(result["wall_time_seconds"], 3),
                "seconds"
            )
            print(
                "Generation speed:",
                round(result["tokens_per_second"], 2),
                "tokens/second"
            )

        except requests.RequestException as error:
            print("Ollama request failed:", error)
        except Exception as error:
            print("Error:", error)
