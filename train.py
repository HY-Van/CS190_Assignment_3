#!/usr/bin/env python3
"""Fine-tune Qwen2.5-7B on GSM8K with a manual LoRA implementation."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from datasets import load_dataset

from lora import LoRAConfig, inject_lora, save_lora_adapter, trainable_parameter_summary


PROMPT_TEMPLATE = (
    "Question: {question}\n"
    "Solve the problem step by step. End your answer with exactly one line in the form #### number.\n"
    "Answer:\n"
)


class GSM8KSFTDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_length: int) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        prompt = PROMPT_TEMPLATE.format(question=row["question"])
        answer = row["answer"].strip() + self.tokenizer.eos_token

        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = self.tokenizer(answer, add_special_tokens=False)["input_ids"]
        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids

        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]
            labels = labels[: self.max_length]

        attention_mask = [1] * len(input_ids)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def collate_batch(batch: list[dict[str, torch.Tensor]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].size(0) for item in batch)
    input_ids, attention_mask, labels = [], [], []
    for item in batch:
        pad_len = max_len - item["input_ids"].size(0)
        input_ids.append(torch.cat([item["input_ids"], torch.full((pad_len,), pad_token_id, dtype=torch.long)]))
        attention_mask.append(torch.cat([item["attention_mask"], torch.zeros((pad_len,), dtype=torch.long)]))
        labels.append(torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)]))
    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_mask),
        "labels": torch.stack(labels),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="./Qwen2.5-7B")
    parser.add_argument("--dataset_dir", type=str, default="./datasets/gsm8k")
    parser.add_argument("--split", type=str, default="train", choices=("train", "test"))
    parser.add_argument("--output_dir", type=str, default="./outputs/qwen25_7b_gsm8k_lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1919810)
    parser.add_argument("--dtype", type=str, default="bf16", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--gradient_checkpointing", action="store_true")
    return parser.parse_args()


def load_local_gsm8k(dataset_dir: Path, split: str):
    data_file = dataset_dir / "main" / f"{split}-00000-of-00001.parquet"
    if not data_file.exists():
        raise FileNotFoundError(f"{data_file} not found. Expected local GSM8K parquet files under {dataset_dir}/main")
    return load_dataset("parquet", data_files={split: str(data_file)}, split=split)


def resolve_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "bf16":
        return torch.bfloat16 if torch.cuda.is_available() else torch.float32
    if dtype_name == "fp16":
        return torch.float16 if torch.cuda.is_available() else torch.float32
    return torch.float32


def build_adamw(parameters, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    try:
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay, foreach=False, fused=False)
    except TypeError:
        try:
            return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay, foreach=False)
        except TypeError:
            return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)


def clip_grad_norm_stable(parameters, max_norm: float) -> torch.Tensor:
    params = list(parameters)
    try:
        return torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True, foreach=False)
    except TypeError:
        return torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"{model_dir} not found. Run: bash hf_download.sh")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_local_gsm8k(Path(args.dataset_dir), args.split)
    rows = [dict(row) for row in dataset]
    if args.max_train_samples is not None:
        rows = rows[: args.max_train_samples]

    train_dataset = GSM8KSFTDataset(rows, tokenizer, args.max_length)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_batch(batch, tokenizer.pad_token_id),
    )

    dtype = resolve_dtype(args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=dtype,
        trust_remote_code=True,
        device_map={"": 0} if torch.cuda.is_available() else None,
    )
    model.config.use_cache = False
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_config = LoRAConfig(r=args.r, alpha=args.alpha, dropout=args.dropout)
    replaced = inject_lora(model, lora_config)
    summary = trainable_parameter_summary(model)
    print(f"Injected LoRA into {len(replaced)} modules")
    print(json.dumps(summary, indent=2))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_adamw(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    total_update_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    warmup_steps = int(total_update_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_update_steps)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_dir": str(model_dir),
        "dataset": f"local gsm8k main {args.split}",
        "dataset_dir": str(Path(args.dataset_dir)),
        "split": args.split,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "max_length": args.max_length,
        "seed": args.seed,
        "train_samples": len(rows),
        "trainable_parameters": summary,
    }
    (output_dir / "training_config.json").write_text(json.dumps({**metadata, "lora": lora_config.to_dict()}, indent=2))

    model.train()
    global_step = 0
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        progress = tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}")
        running_loss = 0.0
        for step, batch in enumerate(progress, start=1):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / args.grad_accum
            if not torch.isfinite(loss.detach()):
                raise FloatingPointError(f"Non-finite loss at epoch={epoch + 1}, step={step}: {loss.item()}")
            loss.backward()
            running_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_loader):
                grad_norm = clip_grad_norm_stable(trainable_params, 1.0)
                if not torch.isfinite(grad_norm.detach()):
                    raise FloatingPointError(f"Non-finite grad norm at epoch={epoch + 1}, step={step}: {grad_norm.item()}")
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                progress.set_postfix(loss=running_loss / step, lr=scheduler.get_last_lr()[0])

                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    save_lora_adapter(model, str(output_dir / f"adapter_step_{global_step}.pt"), lora_config, metadata)

        save_lora_adapter(model, str(output_dir / f"adapter_epoch_{epoch + 1}.pt"), lora_config, metadata)

    save_lora_adapter(model, str(output_dir / "adapter.pt"), lora_config, metadata)
    print(f"Saved final adapter to {output_dir / 'adapter.pt'}")


if __name__ == "__main__":
    main()
