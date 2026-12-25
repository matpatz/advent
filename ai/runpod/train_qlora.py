"""QLoRA SFT for Qwen2.5-Coder on the exported Advent placeholder -> name data.

Designed for a single CUDA GPU with at least 24 GB (1.5B model, 8k context).
The assistant turn is supervised; the system prompt, source, and padding are
masked out of the loss.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

from sft_common import encode_ids, render_chat


def read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class ChatDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


class AssistantOnlyCollator:
    """Tokenize a Qwen ChatML example and keep loss only on the assistant turn."""

    def __init__(self, tokenizer, max_seq_len: int):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.pad_token_id = tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = tokenizer.eos_token_id

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        batch_ids: list[list[int]] = []
        batch_labels: list[list[int]] = []
        for example in features:
            messages = example["messages"]
            if len(messages) != 3 or messages[-1]["role"] != "assistant":
                raise ValueError(f"example {example.get('id')} is not a system/user/assistant chat")
            prompt_ids = encode_ids(
                self.tokenizer, render_chat(messages[:2], add_generation_prompt=True)
            )
            full_ids = encode_ids(self.tokenizer, render_chat(messages))
            if full_ids[:len(prompt_ids)] != prompt_ids:
                raise ValueError(f"prompt token prefix mismatch in {example.get('id')}")
            if len(full_ids) > self.max_seq_len:
                raise ValueError(
                    f"example {example.get('id')} has {len(full_ids)} tokens > "
                    f"--max-seq-len {self.max_seq_len}; re-export with that limit"
                )
            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
            if all(label == -100 for label in labels):
                raise ValueError(f"example {example.get('id')} has no assistant tokens")
            batch_ids.append(full_ids)
            batch_labels.append(labels)

        longest = max(len(ids) for ids in batch_ids)
        padded_ids: list[list[int]] = []
        padded_labels: list[list[int]] = []
        attention_mask: list[list[int]] = []
        for ids, labels in zip(batch_ids, batch_labels):
            padding = longest - len(ids)
            padded_ids.append(ids + [self.pad_token_id] * padding)
            padded_labels.append(labels + [-100] * padding)
            attention_mask.append([1] * len(ids) + [0] * padding)
        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--train-file", type=Path, default=Path("data/sft/train.jsonl.gz"))
    parser.add_argument("--output-dir", type=Path, default=Path("out/qwen25-coder-1.5b-lora"))
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=0, help="overrides epochs; use 20 for a smoke run")
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint", default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for this QLoRA script; use a GPU Pod.")
    set_seed(args.seed)
    print("GPU:", torch.cuda.get_device_name(0), "VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))

    rows = read_jsonl(args.train_file)
    if not rows:
        raise SystemExit(f"no training rows in {args.train_file}")
    over = sum(1 for row in rows if row.get("token_count", 0) > args.max_seq_len)
    if over:
        raise SystemExit(
            f"{over} rows were exported for a larger max_seq_len; re-run export_sft.py "
            f"with --max-seq-len {args.max_seq_len}"
        )
    print("training examples:", len(rows))

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quantization,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.01,
        max_grad_norm=0.3,
        optim="paged_adamw_8bit",
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=compute_dtype == torch.bfloat16,
        fp16=compute_dtype == torch.float16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ChatDataset(rows),
        data_collator=AssistantOnlyCollator(tokenizer, args.max_seq_len),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print("saved LoRA adapter and tokenizer to", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
