import argparse
from typing import Dict

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune GPT-2 for meme caption generation.")
    parser.add_argument("--train_file", type=str, required=True, help="Path to CSV or JSONL with scenario,caption")
    parser.add_argument("--validation_file", type=str, default=None, help="Optional validation CSV or JSONL")
    parser.add_argument("--model_id", type=str, default="gpt2")
    parser.add_argument("--output_dir", type=str, default="outputs/memegpt2")
    parser.add_argument("--max_length", type=int, default=192)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    return parser.parse_args()


def infer_dataset_type(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".csv"):
        return "csv"
    if lower.endswith(".json") or lower.endswith(".jsonl"):
        return "json"
    raise ValueError("train/validation files must be .csv, .json, or .jsonl")


def format_example(example: Dict[str, str]) -> Dict[str, str]:
    scenario = str(example["scenario"]).strip()
    caption = str(example["caption"]).strip()
    text = f"Scenario: {scenario}\nCaption: {caption}"
    return {"text": text}


def main():
    args = parse_args()

    data_files = {"train": args.train_file}
    if args.validation_file:
        data_files["validation"] = args.validation_file

    dataset_type = infer_dataset_type(args.train_file)
    raw = load_dataset(dataset_type, data_files=data_files)

    required = {"scenario", "caption"}
    missing = required - set(raw["train"].column_names)
    if missing:
        raise ValueError(f"Missing required columns in training set: {sorted(missing)}")

    tokenized_text = raw.map(format_example)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    tokenized = tokenized_text.map(tokenize, batched=True, remove_columns=tokenized_text["train"].column_names)

    model = AutoModelForCausalLM.from_pretrained(args.model_id)
    model.resize_token_embeddings(len(tokenizer))

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        evaluation_strategy="steps" if "validation" in tokenized else "no",
        eval_steps=200 if "validation" in tokenized else None,
        save_strategy="steps",
        save_steps=200,
        logging_steps=50,
        fp16=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized.get("validation"),
        tokenizer=tokenizer,
        data_collator=collator,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
