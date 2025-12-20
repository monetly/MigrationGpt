CLI Orchestration

Added python -m src.train_pipeline as the single entry point from CSV folder to training config. It exposes knobs for interval, H3 resolution, displacement lags, LM windowing, optimizer hyperparameters, and precision (src/train_pipeline.py (lines 1-169)).
Typical run:
python -m src.train_pipeline --csv-path data/raw_csvs --model-name-or-path /path/to/Qwen3-0.6B --output-dir results/qwen_full --dataset-name migration_pt --batch-size 2 --grad-accum 8 --fp16.
The script prints where it saved engineered parquet, tokenizer/vocab, dataset JSON, and the generated train_config.json, plus the exact llamafactory-cli command to launch inside LLaMA-Factory/.


python -m src.train_pipeline --csv-path data --model-name-or-path /home/liuxh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B --output-dir results/qwen_full --dataset-name migration_pt --batch-size 2 --grad-accum 8 --fp16