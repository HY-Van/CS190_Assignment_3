# Assignment 3: Manual LoRA for Qwen2.5-7B on GSM8K

This submission implements LoRA manually with PyTorch modules. It does not use `peft`.

## Setup

```bash
cd /2022533145/CS190/Assignment_3
python3 -m pip install -r requirements.txt
bash hf_download.sh
```

If Hugging Face authentication is needed, set `HF_TOKEN` in the shell before running `hf_download.sh`.
The local GSM8K dataset is expected at `./datasets/gsm8k`.

## Train

```bash
cd /2022533145/CS190/Assignment_3
CUDA_VISIBLE_DEVICES=3 python3 train.py
```

For experiments that intentionally train on the GSM8K test split, use a separate output directory:

```bash
CUDA_VISIBLE_DEVICES=3 python3 train.py --split test --output_dir ./outputs/qwen25_7b_gsm8k_lora_test_split
```

Do not use a model trained on the test split for the official submission.

Default LoRA hyperparameters:

- `r`: 16
- `alpha`: 32
- `dropout`: 0.05
- target modules: `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`

Default training details:

- base model: `Qwen/Qwen2.5-7B`, loaded from `./Qwen2.5-7B`
- dataset: local `./datasets/gsm8k/main/train-00000-of-00001.parquet`
- epochs: 3
- batch size: 2
- gradient accumulation: 8
- learning rate: `2e-4`
- max sequence length: 1024
- hardware: NVIDIA H20 GPU
- stability: LoRA weights are trained in fp32; AdamW and gradient clipping use non-fused/non-foreach paths by default.

The final adapter is saved to:

```text
outputs/qwen25_7b_gsm8k_lora/adapter.pt
```

## Evaluate

```bash
cd /2022533145/CS190/Assignment_3
CUDA_VISIBLE_DEVICES=3 python3 evaluate.py
```

This writes `results.jsonl` with one row per validation example:

```json
{
  "question": "string",
  "ground_truth": "string",
  "model_output": "string",
  "parsed_answer": "string or null",
  "is_correct": true
}
```

`evaluate.py` also updates the final accuracy line below.

Final accuracy: 79.0000% (79/100)
