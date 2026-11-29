"""Continue LoRA fine-tuning of Qwen/Qwen2.5-0.5B-Instruct on hospital_data.jsonl."""

import argparse
import json
from pathlib import Path
from typing import List

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

TEST_QUESTIONS: List[str] = [
    "Where is the pharmacy?",
    "What does OPD mean?",
    "I see a sign that says 'No Smoking'. What should I do?",
    "I don't have an appointment. Can I still see a doctor today?",
    "How much is the consultation fee and can I pay by card?",
]


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Continue training hospital LoRA adapter.")
    parser.add_argument("--adapter-dir", type=Path, default=Path("./hospital-model"))
    parser.add_argument("--output-dir", type=Path, default=Path("./hospital-model-v2"))
    parser.add_argument("--new-data", type=Path, default=Path("./hospital_data.jsonl"))
    parser.add_argument("--old-data", type=Path, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    if not args.adapter_dir.exists():
        raise FileNotFoundError(
            f"Existing LoRA adapter not found at {args.adapter_dir.resolve()}. "
            "Provide --adapter-dir pointing to your existing ./hospital-model."
        )
    if not args.new_data.exists():
        raise FileNotFoundError(f"Training dataset not found at {args.new_data.resolve()}")

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(base_model, str(args.adapter_dir), is_trainable=True)

    rows = load_jsonl(args.new_data)
    if args.old_data and args.old_data.exists():
        old_rows = load_jsonl(args.old_data)
        rows = old_rows + rows

    def _tokenize(example: dict) -> dict:
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        tok = tokenizer(text, truncation=True, max_length=512, padding="max_length")
        tok["labels"] = [
            tid if tid != tokenizer.pad_token_id else -100 for tid in tok["input_ids"]
        ]
        return tok

    ds = Dataset.from_list(rows).shuffle(seed=42).map(_tokenize, remove_columns=["messages"])

    train_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        logging_steps=5,
        save_strategy="no",
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Trainer(model=model, args=train_args, train_dataset=ds)
    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved updated adapter to {args.output_dir.resolve()}")

    model.eval()
    sys_msg = "You are a helpful hospital assistant. Reply politely, clearly and briefly in simple English."
    for q in TEST_QUESTIONS:
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        ans = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"\nQ: {q}\nA: {ans.strip()}")


if __name__ == "__main__":
    main()
