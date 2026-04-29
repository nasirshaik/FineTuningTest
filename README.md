# SmolLM2 Code Documentation Fine-Tuning

Fine-tune `HuggingFaceTB/SmolLM2-135M-Instruct` to generate concise docstrings for Python functions.

## Layout

```
.devcontainer/        # VS Code devcontainer (Python 3.11)
requirements.txt      # Python dependencies
scripts/
  prepare_dataset.py  # Download + clean code->doc dataset (CodeXGLUE / Python)
  finetune.py         # LoRA SFT fine-tuning via TRL
  test_model.py       # Single-shot inference + ROUGE-L eval
data/                 # Generated JSONL splits (train/val/test)
output/               # Trained adapter + tokenizer
```

## Quick Start

Open the folder in VS Code with the **Dev Containers** extension and reopen in container.
Or locally:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Prepare data

```bash
python scripts/prepare_dataset.py --train_limit 20000 --val_limit 1000 --test_limit 500
```

Produces `data/train.jsonl`, `data/val.jsonl`, `data/test.jsonl` with `{code, doc}` records.

### 2. Fine-tune (LoRA)

```bash
# CPU-friendly small run
python scripts/finetune.py --epochs 1 --batch_size 2 --grad_accum 8

# GPU (bf16) typical run
python scripts/finetune.py --epochs 2 --batch_size 8 --grad_accum 2 --bf16
```

LoRA adapters and tokenizer are written to `./output/`.

### 3. Test / Evaluate

```bash
# Document a function file
python scripts/test_model.py --code_file path/to/some_function.py

# Built-in demo snippet
python scripts/test_model.py

# ROUGE-L on held-out test split
python scripts/test_model.py --eval --num_samples 100
```

## Notes

- Dataset: `code_x_glue_ct_code_to_text` (Python config) — pairs of function source and natural-language docstring.
- Training uses TRL `SFTTrainer` with chat-template formatting and PEFT LoRA on attention + MLP projections.
- Default targets a small 135M model so it runs on a laptop; bump `--max_seq_len`, `--batch_size`, and epochs on a GPU.
# FineTuningTest
