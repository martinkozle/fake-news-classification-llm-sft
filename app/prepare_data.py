from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer
from sklearn.model_selection import train_test_split

from app.prompts import SYSTEM_PROMPT, build_user_prompt


def make_record(row: pd.Series) -> dict:
    user_prompt = build_user_prompt(
        title=str(row["title"]),
        topic=str(row["topic"]),
        publish_date=str(row["publish_date"]),
        text=str(row["text"]),
    )

    label = int(row["label"])
    assistant = "1" if label == 1 else "0"

    return {
        "id": int(row["id"]),
        "label": label,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant},
        ],
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_handle:
        for record in records:
            file_handle.write(json.dumps(record, ensure_ascii=False) + "\n")


app = typer.Typer(add_completion=False)


@app.command()
def main(
    input_csv: Path = typer.Option(
        Path("data/fake_news_dataset_4000_rows.csv"),
        help="Path to input CSV file.",
    ),
    output_dir: Path = typer.Option(
        Path("data/processed"),
        help="Output directory for JSONL files.",
    ),
    train_size: int = typer.Option(
        3000,
        help="Number of rows in train split.",
    ),
    seed: int = typer.Option(42, help="Random seed."),
    max_text_chars: int = typer.Option(
        3500,
        help="Maximum article length in characters. Rows above this are dropped. Set <=0 to disable filtering.",
    ),
) -> None:
    dataframe = pd.read_csv(input_csv)

    required_columns = {
        "id",
        "title",
        "text",
        "topic",
        "publish_date",
        "label",
    }
    missing = required_columns - set(dataframe.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    original_rows = len(dataframe)
    dropped_rows = 0
    if max_text_chars > 0:
        text_lengths = dataframe["text"].astype(str).str.len()
        keep_mask = text_lengths <= max_text_chars
        dropped_rows = int((~keep_mask).sum())
        dataframe = dataframe.loc[keep_mask].copy()

    if train_size <= 0 or train_size >= len(dataframe):
        raise ValueError(
            f"train_size must be between 1 and {len(dataframe) - 1} after filtering, got {train_size}."
        )

    train_df, test_df = train_test_split(
        dataframe,
        train_size=train_size,
        random_state=seed,
        stratify=dataframe["label"],
        shuffle=True,
    )

    train_records = [make_record(row) for _, row in train_df.iterrows()]
    test_records = [make_record(row) for _, row in test_df.iterrows()]

    write_jsonl(output_dir / "train.jsonl", train_records)
    write_jsonl(output_dir / "test.jsonl", test_records)

    summary = {
        "total_rows_before_filter": original_rows,
        "max_text_chars": max_text_chars,
        "dropped_rows": dropped_rows,
        "kept_rows": len(dataframe),
        "train_rows": len(train_records),
        "test_rows": len(test_records),
        "seed": seed,
        "train_label_distribution": train_df["label"]
        .value_counts()
        .sort_index()
        .to_dict(),
        "test_label_distribution": test_df["label"]
        .value_counts()
        .sort_index()
        .to_dict(),
    }

    with (output_dir / "split_summary.json").open("w", encoding="utf-8") as file_handle:
        json.dump(summary, file_handle, indent=2)

    typer.echo(
        f"Dropped {dropped_rows} rows with text length > {max_text_chars}. "
        f"Kept {len(dataframe)} / {original_rows} rows."
        if max_text_chars > 0
        else f"Length filtering disabled. Kept {len(dataframe)} rows."
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
