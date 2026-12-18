# Reproducibility Notes
## 1. Experiment Objective
This experiment compares the classification quality and inference latency of three small language models running locally on a laptop.
Task: Binary sentiment classification of movie reviews (positive or negative).
## 2. Hardware Environment
- Processor: 12th Gen Intel Core i7-1255U
- RAM: 15.68 GB
- GPU: Intel Iris Xe Graphics
- Operating System: Windows
- Ollama: 0.40.23
## 3. Software Environment
- Python: 3.12.10
- Pandas: 3.1.2
- NumPy: 2.5.5
- Scikit-learn: 1.10.0
- Matplotlib: 3.11.2
- Requests: 2.34.2
- Psutil: 7.2.2
- Hugging Face Datasets: 5.2.0
- Seaborn: 0.13.2
- tqdm: 4.70.2
Install dependencies:
    python -m pip install -r requirements.txt
## 4. Dataset
- Source: GLUE SST-2 validation split
- Total reviews: 200
- Positive: 100
- Negative: 100
- Sampling seed: 42
The same prepared dataset is used for all models. The selected sample is preserved in data/benchmark_dataset.csv.
## 5. Models
| Model | Parameters | Quantization |
|---|---:|---|
| qwen2.5:0.5b | 494.03M | Q4_K_M |
| qwen2.5:1.5b | 1.5B | Q4_K_M |
| llama3.2:1b | 1.2B | Q8_0 |
Inspect model details using:
    ollama show qwen2.5:0.5b
    ollama show qwen2.5:1.5b
    ollama show llama3.2:1b
## 6. Prompt and Inference Settings
The same prompt was used for every model:
    You are a sentiment classification system.
    Classify the following movie review.
    Return exactly ONE word:
    positive
    or
    negative
    Do not provide an explanation.
    Review: {review}
    Answer:
Settings:
- Temperature: 0
- Seed: 42
- Maximum predicted tokens: 10
- Streaming: Disabled
- Keep-alive: 5 minutes
- Request timeout: 300 seconds
- API: Ollama local /api/generate endpoint
Only valid positive or negative outputs were accepted.
## 7. Benchmark Procedure
1. Load the prepared dataset.
2. Perform one warm-up request for each model.
3. Evaluate all 200 reviews with each model.
4. Repeat the evaluation three times per model.
5. Save individual measurements in raw_results.csv.
6. Calculate evaluation metrics.
7. Generate comparison plots.
Total measured requests: 3 models x 200 reviews x 3 repetitions = 1,800.
Each model has 600 measured requests but only 200 unique reviews.
## 8. Measurement Definitions
- Accuracy: Correct predictions divided by all measured requests. Invalid or failed predictions count as incorrect.
- Precision: Correct positive predictions divided by all positive predictions.
- Recall: Correctly identified positive reviews divided by all actual positive reviews.
- Macro F1: Average F1-score across positive and negative classes.
- Mean latency: Average full HTTP request duration measured using Python time.perf_counter().
- Median latency: Middle value of measured request durations.
- P95 latency: 95th percentile of request durations.
- Generation duration: Separate evaluation-duration metric reported by Ollama.
- Tokens per second: Ollama evaluation token count divided by evaluation duration.
End-to-end latency measures the complete HTTP request. Generation duration is a separate Ollama-reported metric; they are not interchangeable.
## 9. Results
| Model | Accuracy | Mean Latency |
|---|---:|---:|
| qwen2.5:0.5b | 93% | 2.260 s |
| qwen2.5:1.5b | 93% | 2.362 s |
| llama3.2:1b | 82% | 2.421 s |
Qwen 2.5 0.5B achieved the same accuracy as Qwen 2.5 1.5B, with the lowest mean latency among the tested models.
## 10. Re-running the Experiment
Ensure Ollama is running and the models are available:
    ollama pull qwen2.5:0.5b
    ollama pull qwen2.5:1.5b
    ollama pull llama3.2:1b
Run from the project root:
    python src/benchmark.py
    python src/evaluate.py
    python src/plot_results.py
The benchmark may resume or append measurements depending on existing results. Back up the original results before running another experiment.
## 11. Limitations
- Only one laptop and hardware configuration were tested.
- Only 200 unique reviews were evaluated per model.
- Repeated requests are not independent test examples.
- Models use different quantization formats.
- Power consumption and peak model-specific RAM were not measured.
- Results may vary with background processes, runtime versions, and hardware conditions.
