# Small Models on Device: An Empirical Evaluation of Quality vs. Latency
## Project Overview
This project evaluates the quality and inference speed of small open-source language models running locally on a laptop.
The experiment focuses on binary sentiment classification of movie reviews (positive or negative). It compares three models using the same dataset, prompt, and inference settings.
The objective is to understand the trade-off between model quality and response latency when running small language models on consumer hardware.
## Models Evaluated
- Qwen 2.5 (0.5B)
- Qwen 2.5 (1.5B)
- Llama 3.2 (1B)
## Dataset
- Dataset: GLUE SST-2 validation split
- Sample size: 200 movie reviews
- Class distribution: 100 positive and 100 negative
- Random seed: 42
## Experimental Setup
- Local inference using Ollama
- Temperature: 0
- Seed: 42
- Maximum predicted tokens: 10
- Repetitions: 3 per review per model
- Total measured requests: 1,800
Each model was evaluated on the same 200 reviews across three repetitions.
## Hardware
- Processor: 12th Gen Intel Core i7-1255U
- RAM: 16 GB (15.68 GB detected)
- Graphics: Intel Iris Xe
- Operating System: Windows
## Main Results
| Model | Accuracy | Mean Latency |
|---|---:|---:|
| Qwen 2.5 (0.5B) | 93% | 2.260 s |
| Qwen 2.5 (1.5B) | 93% | 2.362 s |
| Llama 3.2 (1B) | 82% | 2.421 s |
Qwen 2.5 (0.5B) achieved the best overall balance of accuracy and latency among the tested models.
## Project Structure
```text
Small-Models-On-Device/
├── data/
│   └── benchmark_dataset.csv
├── experiments/
│   └── results/
│       ├── raw_results.csv
│       ├── model_summary.csv
│       ├── per_repetition_summary.csv
│       └── warmup_results.csv
├── plots/
│   ├── accuracy_comparison.png
│   ├── generation_speed.png
│   ├── latency_comparison.png
│   └── quality_vs_latency.png
├── src/
│   ├── inference.py
│   ├── benchmark.py
│   ├── evaluate.py
│   ├── prepare_dataset.py
│   └── plot_results.py
├── requirements.txt
├── README.md
└── REPRODUCIBILITY.md
