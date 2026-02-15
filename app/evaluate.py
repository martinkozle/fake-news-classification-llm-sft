from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import typer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

app = typer.Typer(add_completion=False)


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as file_handle:
        for line in file_handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def get_class_token_ids(tokenizer: AutoTokenizer) -> tuple[list[int], list[int]]:
    variants_0 = ["0", " 0", "\n0"]
    variants_1 = ["1", " 1", "\n1"]

    ids_0 = set()
    ids_1 = set()

    for token_str in variants_0:
        pieces = tokenizer.encode(token_str, add_special_tokens=False)
        if len(pieces) == 1:
            ids_0.add(pieces[0])

    for token_str in variants_1:
        pieces = tokenizer.encode(token_str, add_special_tokens=False)
        if len(pieces) == 1:
            ids_1.add(pieces[0])

    if not ids_0 or not ids_1:
        raise RuntimeError(
            "Could not find single-token ids for class labels '0'/'1'. "
            "Try a different model tokenizer or adjust token variants."
        )

    return sorted(ids_0), sorted(ids_1)


@torch.no_grad()
def score_example(
    model,
    tokenizer,
    record: dict,
    class0_ids: list[int],
    class1_ids: list[int],
    threshold: float,
) -> tuple[int, float]:
    prompt_messages = [
        message for message in record["messages"] if message["role"] != "assistant"
    ]

    input_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    model_inputs = tokenizer(input_text, return_tensors="pt")
    model_inputs = {key: value.to(model.device) for key, value in model_inputs.items()}

    outputs = model(**model_inputs)
    next_token_logits = outputs.logits[:, -1, :].float()

    class0_logit = torch.max(next_token_logits[:, class0_ids], dim=1).values
    class1_logit = torch.max(next_token_logits[:, class1_ids], dim=1).values
    two_class_logits = torch.stack([class0_logit, class1_logit], dim=1)

    probs = torch.softmax(two_class_logits, dim=1)
    prob_1 = probs[0, 1].item()
    pred = 1 if prob_1 >= threshold else 0
    return pred, prob_1


def save_confusion_matrix(
    y_true: list[int], y_pred: list[int], output_path: Path
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=[0, 1], yticklabels=[0, 1]
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_roc_curve(y_true: list[int], y_score: list[float], output_path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_value = roc_auc_score(y_true, y_score)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"ROC AUC = {auc_value:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_pr_curve(y_true: list[int], y_score: list[float], output_path: Path) -> None:
    precision_values, recall_values, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    plt.figure(figsize=(5, 4))
    plt.plot(recall_values, precision_values, label=f"AP = {ap:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


@app.command()
def main(
    model_name_or_path: str = typer.Option(...),
    test_jsonl: Path = typer.Option(
        Path("data/processed/test.jsonl"),
        help="Path to processed test JSONL.",
    ),
    output_dir: Path = typer.Option(
        Path("runs/eval"),
        help="Directory for evaluation artifacts.",
    ),
    max_samples: int = typer.Option(0, help="Use >0 for a quick partial eval."),
    batch_size: int = typer.Option(1),
    threshold: float = typer.Option(
        0.5,
        help="Decision threshold for class 1 predictions based on P(y=1|x).",
        min=0.0,
        max=1.0,
    ),
) -> None:
    _ = batch_size
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(test_jsonl)
    if max_samples > 0:
        records = records[:max_samples]

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    class0_ids, class1_ids = get_class_token_ids(tokenizer)

    y_true: list[int] = []
    y_pred: list[int] = []
    y_score: list[float] = []
    prediction_rows: list[dict] = []

    for record in tqdm(records, desc="Evaluating", unit="sample"):
        true_label = int(record["label"])
        pred_label, prob_1 = score_example(
            model,
            tokenizer,
            record,
            class0_ids,
            class1_ids,
            threshold,
        )

        y_true.append(true_label)
        y_pred.append(pred_label)
        y_score.append(prob_1)
        prediction_rows.append(
            {
                "id": record["id"],
                "true_label": true_label,
                "pred_label": pred_label,
                "prob_1": prob_1,
            }
        )

    metrics = {
        "n_samples": len(y_true),
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
        "brier": brier_score_loss(y_true, y_score),
        "classification_report": classification_report(
            y_true,
            y_pred,
            digits=4,
            zero_division=0,
        ),
        "class_token_ids": {"0": class0_ids, "1": class1_ids},
        "score_stats": {
            "min": float(np.min(y_score)),
            "max": float(np.max(y_score)),
            "mean": float(np.mean(y_score)),
            "p10": float(np.quantile(y_score, 0.10)),
            "p50": float(np.quantile(y_score, 0.50)),
            "p90": float(np.quantile(y_score, 0.90)),
        },
    }

    precision_values, recall_values, pr_thresholds = precision_recall_curve(
        y_true, y_score
    )
    if len(pr_thresholds) > 0:
        f1_values = (
            2
            * precision_values[:-1]
            * recall_values[:-1]
            / (precision_values[:-1] + recall_values[:-1] + 1e-12)
        )
        best_index = int(np.argmax(f1_values))
        best_threshold = float(pr_thresholds[best_index])
        metrics["best_f1_threshold_on_this_split"] = best_threshold
        metrics["best_f1_on_this_split"] = float(f1_values[best_index])

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file_handle:
        json.dump(metrics, file_handle, indent=2)

    pd.DataFrame(prediction_rows).to_csv(output_dir / "predictions.csv", index=False)
    save_confusion_matrix(y_true, y_pred, output_dir / "confusion_matrix.png")
    save_roc_curve(y_true, y_score, output_dir / "roc_curve.png")
    save_pr_curve(y_true, y_score, output_dir / "pr_curve.png")

    print(
        json.dumps(
            {
                key: value
                for key, value in metrics.items()
                if key != "classification_report"
            },
            indent=2,
        )
    )
    print("\nClassification report:\n")
    print(metrics["classification_report"])


if __name__ == "__main__":
    app()
