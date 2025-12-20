# Bird Migration Modeling - Instruction Manual

This document outlines the usage of the bird migration modeling pipeline, which uses the Qwen-0.6B model with H3 spatial indexing.

## 1. Data Processing Pipeline

### Step 1: Filter Data
Filter raw data to keep only birds with sufficient recording duration (>5000 hours). This step also converts CSVs to a single optimized Parquet file.

```bash
python scripts/filter_data.py \
    --input data/ \
    --output filtered/ \
    --min-hours 5000
```

**Output**: `filtered/processed.parquet`

### Step 2: Process & Feature Engineering
Resample data to regular intervals (2 hours) and compute features (H3 indices, normalized coordinates, time encoding).

```bash
python scripts/process_new_data.py \
    --input filtered/processed.parquet \
    --output results/processed \
    --save-vocabulary
```

**Output**: `results/processed/resampled.parquet`, `results/processed/features.parquet`

## 2. Model Training

The training script uses HuggingFace Trainer directly (no LLaMA-Factory dependency) for stability and control.

### Basic Training
```bash
python scripts/train.py \
    --data-path results/processed/resampled.parquet \
    --output-dir results/training \
    --epochs 3 \
    --batch-size 4 \
    --learning-rate 2e-5
```

### Key Arguments
- `--data-path`: Path to processed parquet file (or directory of CSVs)
- `--h3-resolution`: H3 grid resolution (default: 6)
- `--window-size`: Sequence window size (default: 64)
- `--stride`: Window stride (default: 32)
- `--bf16` / `--fp16`: Mixed precision training (auto-detected if not specified)

### Output Structure
```
results/training/
├── checkpoints/        # Intermediate checkpoints
├── final_model/        # Final trained model and tokenizer
├── features.parquet    # Engineered features used for training
└── h3_vocabulary.json  # H3 tokens used
```

## 3. Inference & Evaluation

Calculate perplexity for birds to evaluate model performance.

### Single Bird
```bash
python scripts/inference.py \
    --model-path results/training/final_model \
    --data-path results/processed/features.parquet \
    --bird-id "Bird_ID_Here"
```

### All Birds (Batch)
```bash
python scripts/inference.py \
    --model-path results/training/final_model \
    --data-path results/processed/features.parquet \
    --output-csv results/perplexity.csv
```

## 4. Visualization

Visualize perplexity distributions across species.

```bash
python scripts/visualize_perplexity.py \
    --input results/perplexity.csv \
    --output-dir results/figures
```

## Important Notes

### Vocabulary Handling
- The pipeline automatically replaces the Qwen vocabulary with H3 tokens found in the training data.
- **Global Vocabulary**: For best results across different regions (Europe, Asia, Africa), ensure your training data covers all relevant geographic areas. This avoids "UNK" tokens during inference.
- If you have new data with new regions, it is recommended to **retrain** or **fine-tune** with a combined dataset rather than incrementally expanding the vocabulary, to ensure stable embedding learning.

### Memory Optimization
- `filter_data.py` uses a streaming approach to handle large datasets without OOM.
- `train.py` uses `polars` for efficient data loading and `transformers.Trainer` for optimized training loop.
