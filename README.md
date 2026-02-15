# Fake News Classification - Baseline vs Unsloth SFT

Minimal research project for comparing:

- **Baseline** instruct model (no training)
- **Fine-tuned** model (Unsloth QLoRA)

Dataset: `data/fake_news_dataset_4000_rows.csv` (4k rows, binary labels).

Source: [Kaggle - Fake and Real News Dataset (4K)](https://www.kaggle.com/datasets/amar5693/fake-and-real-news-dataset-4k/data)

## Workflow

1. Prepare instruction data (3000 train / 1000 test)
2. Evaluate baseline model
3. Fine-tune with Unsloth
4. Evaluate fine-tuned model
5. Compare metrics and plots

## Setup

Using `uv`:

```bash
uv sync
```

## 1) Prepare Data

```bash
python -m app.prepare_data \
  --input-csv data/fake_news_dataset_4000_rows.csv \
  --output-dir data/processed \
  --train-size 3000 \
  --seed 42
```

Note: `prepare_data` drops articles with text length above `--max-text-chars` (default `3500`) instead of truncating, and prints how many rows were dropped.

## 2) Baseline Evaluation

```bash
python -m app.evaluate \
  --model-name-or-path unsloth/Qwen3-8B-unsloth-bnb-4bit \
  --test-jsonl data/processed/test.jsonl \
  --output-dir runs/baseline_qwen3_8b
```

## 3) Fine-Tune (Unsloth)

Optional W&B login:

```bash
wandb login
```

Training:

```bash
python -m app.train_unsloth \
  --model-name unsloth/Qwen3-8B-unsloth-bnb-4bit \
  --train-jsonl data/processed/train.jsonl \
  --output-dir runs/sft_qwen3_8b \
  --batch-size 2 \
  --grad-accum 8 \
  --learning-rate 2e-4 \
  --epochs 2 \
  --max-seq-length 4096 \
  --use-wandb
```

## 4) Evaluate Fine-Tuned Model

```bash
python -m app.evaluate \
  --model-name-or-path runs/sft_qwen3_8b/final \
  --test-jsonl data/processed/test.jsonl \
  --output-dir runs/eval_sft_qwen3_8b
```

## Outputs

Each evaluation directory contains:

- `metrics.json`
- `predictions.csv`
- `confusion_matrix.png`
- `roc_curve.png`
- `pr_curve.png`

## Results (Current Run)

### Experimental setup

- Train/test split: 3000 / 1000
- Base model: `unsloth/Qwen3-8B-unsloth-bnb-4bit`
- Fine-tuning: Unsloth QLoRA, 2 epochs
- Evaluation script: `app.evaluate` using first-token class logits for `0` and `1`

### Metric comparison

| Metric                  | Baseline | Fine-tuned |  Change |
| ----------------------- | -------: | ---------: | ------: |
| Accuracy                |   0.5020 |     0.6720 | +0.1700 |
| Precision               |   0.0000 |     0.6312 | +0.6312 |
| Recall                  |   0.0000 |     0.8213 | +0.8213 |
| F1                      |   0.0000 |     0.7138 | +0.7138 |
| ROC-AUC                 |   0.7535 |     0.8128 | +0.0593 |
| PR-AUC                  |   0.6783 |     0.8655 | +0.1872 |
| Brier (lower is better) |   0.3834 |     0.2239 | -0.1595 |

### Interpretation

- The baseline at threshold `0.5` collapsed to class `0` predictions, even though score-based metrics (ROC-AUC / PR-AUC) already showed useful ranking signal.
- Fine-tuning improved both hard-label metrics and probability quality substantially.
- This supports the project hypothesis: lightweight SFT on task-formatted data can significantly improve practical binary classification behavior.

### Visualizations

#### Baseline

- Confusion matrix: ![runs/baseline_qwen3_8b/confusion_matrix.png](runs/baseline_qwen3_8b/confusion_matrix.png)
- ROC curve: ![runs/baseline_qwen3_8b/roc_curve.png](runs/baseline_qwen3_8b/roc_curve.png)
- PR curve: ![runs/baseline_qwen3_8b/pr_curve.png](runs/baseline_qwen3_8b/pr_curve.png)

#### Fine-tuned

- Confusion matrix: ![runs/sft_qwen3_8b/confusion_matrix.png](runs/sft_qwen3_8b/confusion_matrix.png)
- ROC curve: ![runs/sft_qwen3_8b/roc_curve.png](runs/sft_qwen3_8b/roc_curve.png)
- PR curve: ![runs/sft_qwen3_8b/pr_curve.png](runs/sft_qwen3_8b/pr_curve.png)

### Reproducibility artifacts

- Baseline metrics: [runs/baseline_qwen3_8b/metrics.json](runs/baseline_qwen3_8b/metrics.json)
- Fine-tuned metrics: [runs/sft_qwen3_8b/metrics.json](runs/sft_qwen3_8b/metrics.json)
- Weights & Biases run: [wandb.ai/martinkozle/fake-news-llm-sft/runs/3n6wfa61](https://wandb.ai/martinkozle/fake-news-llm-sft/runs/3n6wfa61)
