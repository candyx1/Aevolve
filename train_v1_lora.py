from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA SFT for one Aevolve Top-K dataset.")
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--model-max-length", type=int, default=2048)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules", default="q_proj,k_proj,v_proj,o_proj"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    import transformers
    from peft import LoraConfig, TaskType, get_peft_model
    from torch.utils.data import Dataset

    records = json.loads(args.dataset.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Top-K training dataset must be a non-empty JSON array")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(args.base_model), trust_remote_code=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.model_max_length = args.model_max_length

    class TopKDataset(Dataset):
        def __init__(self) -> None:
            self.rows = []
            for record in records:
                messages = [
                    {
                        "role": "user",
                        "content": (
                            str(record["input"])
                            + "\nPlease reason step by step and put the final answer in \\boxed{}."
                        ),
                    },
                    {"role": "assistant", "content": str(record["output"])},
                ]
                prompt = tokenizer.apply_chat_template(
                    messages[:1], tokenize=False, add_generation_prompt=True
                )
                full = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
                encoded = tokenizer(
                    full,
                    truncation=True,
                    max_length=args.model_max_length,
                    add_special_tokens=False,
                )["input_ids"]
                prompt_ids = tokenizer(
                    prompt,
                    truncation=True,
                    max_length=args.model_max_length,
                    add_special_tokens=False,
                )["input_ids"]
                labels = list(encoded)
                labels[: min(len(prompt_ids), len(labels))] = [-100] * min(
                    len(prompt_ids), len(labels)
                )
                self.rows.append({"input_ids": encoded, "labels": labels})

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]

    class Collator:
        def __call__(self, rows):
            input_ids = [torch.tensor(row["input_ids"], dtype=torch.long) for row in rows]
            labels = [torch.tensor(row["labels"], dtype=torch.long) for row in rows]
            return {
                "input_ids": torch.nn.utils.rnn.pad_sequence(
                    input_ids, batch_first=True, padding_value=tokenizer.pad_token_id
                ),
                "labels": torch.nn.utils.rnn.pad_sequence(
                    labels, batch_first=True, padding_value=-100
                ),
                "attention_mask": torch.nn.utils.rnn.pad_sequence(
                    [torch.ones_like(row) for row in input_ids],
                    batch_first=True,
                    padding_value=0,
                ),
            }

    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(args.base_model),
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=[value.strip() for value in args.target_modules.split(",") if value.strip()],
        ),
    )
    training_args = transformers.TrainingArguments(
        output_dir=str(args.output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.0,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        bf16=torch.cuda.is_available(),
        seed=args.seed,
        remove_unused_columns=False,
    )
    trainer = transformers.Trainer(
        model=model,
        args=training_args,
        train_dataset=TopKDataset(),
        data_collator=Collator(),
    )
    trainer.train()
    args.output.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))


if __name__ == "__main__":
    main()
