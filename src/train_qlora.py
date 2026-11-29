"""QLoRA fine-tuning script for Polyglot-ko 12.8B on NCS question-generation JSONL data.

Based on the Hugging Face PEFT / Beomi KoAlpaca QLoRA baseline, adapted for NCS domain
datasets on single Colab T4 (15GB VRAM) GPUs with consistent fp16 compute dtype, explicit
sequence truncation, and train/validation splitting.
"""

from __future__ import annotations

import argparse
from pathlib import Path

BASE_MODEL_ID = "EleutherAI/polyglot-ko-12.8b"


def resolve_compute_dtype(torch_module):
    """Use fp16 on Turing/T4 GPUs (native bf16 unavailable) and bf16 on Ampere+ GPUs."""
    if torch_module.cuda.is_available() and torch_module.cuda.is_bf16_supported():
        return torch_module.bfloat16, True, False
    return torch_module.float16, False, True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Polyglot-ko 12.8B with QLoRA on NCS JSONL data.")
    parser.add_argument("--dataset-path", type=Path, required=True, help="Path to local NCS JSONL file with 'text' field.")
    parser.add_argument("--model-id", default=BASE_MODEL_ID, help="Hugging Face base model ID.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ncs-qlora"), help="Checkpoint output directory.")
    parser.add_argument("--max-length", type=int, default=1024, help="Max token length for truncation to bound VRAM.")
    parser.add_argument("--max-steps", type=int, default=1000, help="Max optimizer steps.")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device train batch size.")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps.")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Peak learning rate.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio (0 to disable).")
    parser.add_argument("--push-to-hub-repo", default="", help="Optional HF Hub repo ID (e.g. wlsa/quiz) to upload LoRA weights.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.dataset_path.exists():
        raise FileNotFoundError(f"NCS dataset not found: {args.dataset_path}")

    import torch
    import transformers
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    compute_dtype, use_bf16, use_fp16 = resolve_compute_dtype(torch)

    raw_dataset = load_dataset("json", data_files={"train": str(args.dataset_path)})["train"]
    if args.val_ratio > 0 and len(raw_dataset) >= 10:
        split = raw_dataset.train_test_split(test_size=args.val_ratio, seed=42)
        train_ds, eval_ds = split["train"], split["test"]
    else:
        train_ds, eval_ds = raw_dataset, None

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_id)
    tokenizer.pad_token = tokenizer.eos_token

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_length,
        )

    tokenized_train = train_ds.map(tokenize_batch, batched=True, remove_columns=train_ds.column_names)
    tokenized_eval = (
        eval_ds.map(tokenize_batch, batched=True, remove_columns=eval_ds.column_names)
        if eval_ds is not None
        else None
    )

    bnb_config = transformers.BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["query_key_value"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = transformers.TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        fp16=use_fp16,
        bf16=use_bf16,
        logging_steps=10,
        eval_strategy="steps" if tokenized_eval is not None else "no",
        eval_steps=100 if tokenized_eval is not None else None,
        save_strategy="steps",
        save_steps=200,
        optim="paged_adamw_8bit",
        report_to="none",
    )

    trainer = transformers.Trainer(
        model=model,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        args=training_args,
        data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    model.config.use_cache = False
    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    if args.push_to_hub_repo:
        model.push_to_hub(args.push_to_hub_repo, commit_message="Upload NCS QLoRA adapter")


if __name__ == "__main__":
    main()
