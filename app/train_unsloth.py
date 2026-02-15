from __future__ import annotations

import os
from pathlib import Path

if True:
    # import at top to patch other libraries
    from unsloth import FastLanguageModel, is_bfloat16_supported

import typer
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer

app = typer.Typer(add_completion=False)


@app.command()
def main(
    model_name: str = typer.Option(
        "unsloth/Qwen3-8B-unsloth-bnb-4bit",
        help="HF model name/path compatible with Unsloth.",
    ),
    train_jsonl: Path = typer.Option(
        Path("data/processed/train.jsonl"),
        help="Path to training JSONL.",
    ),
    output_dir: Path = typer.Option(
        Path("runs/sft_qwen3_8b"),
        help="Output directory.",
    ),
    max_seq_length: int = typer.Option(1024),
    batch_size: int = typer.Option(2),
    grad_accum: int = typer.Option(8),
    learning_rate: float = typer.Option(2e-4),
    epochs: float = typer.Option(2.0),
    warmup_ratio: float = typer.Option(0.03),
    seed: int = typer.Option(42),
    lora_r: int = typer.Option(16),
    lora_alpha: int = typer.Option(16),
    lora_dropout: float = typer.Option(0.0),
    use_wandb: bool = typer.Option(False),
    wandb_project: str = typer.Option(
        "fake-news-llm-sft",
        help="W&B project name when --use-wandb is set.",
    ),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if use_wandb:
        os.environ.setdefault("WANDB_PROJECT", wandb_project)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )

    dataset = load_dataset("json", data_files={"train": str(train_jsonl)})["train"]

    def to_text(example: dict) -> dict:
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    dataset = dataset.map(to_text)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=seed,
        report_to="wandb" if use_wandb else "none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        packing=False,
        args=training_args,
    )

    train_result = trainer.train()
    print(train_result)

    final_dir = output_dir / "final"
    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Saved final adapter/tokenizer to: {final_dir}")


if __name__ == "__main__":
    app()
