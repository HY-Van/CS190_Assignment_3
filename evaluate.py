#!/usr/bin/env python3
"""Evaluate the hand-written LoRA adapter on gsm8k_val.jsonl."""

from __future__ import annotations

import argparse
import json
import os
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora import LoRAConfig, inject_lora, load_lora_adapter
from train import PROMPT_TEMPLATE


FINAL_RE = re.compile(r"####\s*([-+]?\$?\s*[\d,]+(?:\.\d+)?)")
NUMBER_RE = re.compile(r"[-+]?\$?\s*[\d,]+(?:\.\d+)?")


def normalize_number(text: str | None) -> str | None:
    if text is None:
        return None
    cleaned = text.strip().replace(",", "").replace("$", "").replace(" ", "")
    if not cleaned:
        return None
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    return format(value.normalize(), "f").rstrip("0").rstrip(".") if "." in format(value, "f") else str(value)


def parse_answer(text: str) -> str | None:
    final_matches = FINAL_RE.findall(text)
    if final_matches:
        return normalize_number(final_matches[-1])
    matches = NUMBER_RE.findall(text)
    if matches:
        return normalize_number(matches[-1])
    return None


def extract_ground_truth(answer: str) -> str | None:
    return parse_answer(answer)


def numbers_equal(left: str | None, right: str | None) -> bool:
    left_norm = normalize_number(left)
    right_norm = normalize_number(right)
    if left_norm is None or right_norm is None:
        return False
    try:
        return Decimal(left_norm) == Decimal(right_norm)
    except InvalidOperation:
        return left_norm == right_norm


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def update_readme_accuracy(readme_path: Path, accuracy: float, correct: int, total: int) -> None:
    if not readme_path.exists():
        return
    marker = "Final accuracy:"
    replacement = f"Final accuracy: {accuracy:.4%} ({correct}/{total})"
    lines = readme_path.read_text().splitlines()
    updated = False
    for idx, line in enumerate(lines):
        if line.startswith(marker):
            lines[idx] = replacement
            updated = True
            break
    if not updated:
        lines.extend(["", replacement])
    readme_path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="./Qwen2.5-7B")
    parser.add_argument("--adapter_path", type=str, default="./outputs/qwen25_7b_gsm8k_lora/adapter.pt")
    parser.add_argument("--val_path", type=str, default="./gsm8k_val.jsonl")
    parser.add_argument("--output_path", type=str, default="./results.jsonl")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--readme_path", type=str, default="./README.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir)
    adapter_path = Path(args.adapter_path)
    val_path = Path(args.val_path)
    output_path = Path(args.output_path)

    if not model_dir.exists():
        raise FileNotFoundError(f"{model_dir} not found. Run: bash hf_download.sh")
    if not adapter_path.exists():
        raise FileNotFoundError(f"{adapter_path} not found. Run train.py first.")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map={"": 0} if torch.cuda.is_available() else None,
    )

    payload = torch.load(adapter_path, map_location="cpu")
    lora_config = LoRAConfig.from_dict(payload["config"])
    inject_lora(model, lora_config)
    load_lora_adapter(model, str(adapter_path), map_location="cpu")
    model.eval()

    rows = read_jsonl(val_path)
    if args.max_eval_samples is not None:
        rows = rows[: args.max_eval_samples]

    correct = 0
    results = []
    for row in tqdm(rows, desc="evaluating"):
        prompt = PROMPT_TEMPLATE.format(question=row["question"])
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        generation_kwargs = {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": args.temperature > 0,
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if args.temperature > 0:
            generation_kwargs["temperature"] = args.temperature
        with torch.no_grad():
            generated = model.generate(**inputs, **generation_kwargs)
        output_ids = generated[0][inputs["input_ids"].shape[1] :]
        model_output = tokenizer.decode(output_ids, skip_special_tokens=True)
        ground_truth = extract_ground_truth(row["answer"])
        parsed_answer = parse_answer(model_output)
        is_correct = numbers_equal(parsed_answer, ground_truth)
        correct += int(is_correct)
        results.append(
            {
                "question": row["question"],
                "ground_truth": ground_truth,
                "model_output": model_output,
                "parsed_answer": parsed_answer,
                "is_correct": is_correct,
            }
        )

    with output_path.open("w") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    accuracy = correct / len(results) if results else 0.0
    update_readme_accuracy(Path(args.readme_path), accuracy, correct, len(results))
    print(f"accuracy={accuracy:.4f} ({correct}/{len(results)})")
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
