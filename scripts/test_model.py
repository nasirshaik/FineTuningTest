"""
Test / evaluate the fine-tuned SmolLM2 code-doc model.

Loads base model + LoRA adapter (or merged model) and:
  1. Runs interactive / one-shot inference on a code snippet, OR
  2. Evaluates ROUGE-L on data/test.jsonl.

Examples:
  # Single snippet
  python scripts/test_model.py --code_file my_func.py

  # Eval on test set
  python scripts/test_model.py --eval --num_samples 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output"

SYSTEM_PROMPT = (
    "You are an expert programmer. Given a Python function, write a concise, "
    "accurate one-paragraph docstring describing what it does."
)

DEFAULT_CODE = '''def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
'''


def load_model(base_model: str, adapter_dir: str | None, dtype):
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir or base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype)
    if adapter_dir and (Path(adapter_dir) / "adapter_config.json").exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir)
        print(f"Loaded LoRA adapter from {adapter_dir}")
    elif adapter_dir:
        # Assume it's a fully saved (non-LoRA) model
        model = AutoModelForCausalLM.from_pretrained(adapter_dir, torch_dtype=dtype)
        print(f"Loaded full model from {adapter_dir}")

    model.eval()
    return model, tokenizer


def generate_doc(model, tokenizer, code: str, max_new_tokens: int = 160) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Document the following Python function:\n\n```python\n{code}\n```"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
        )
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.strip()


def evaluate(model, tokenizer, test_path: Path, num_samples: int) -> None:
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        print("Install rouge-score: pip install rouge-score", file=sys.stderr)
        sys.exit(1)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    total = 0
    sum_f = 0.0
    with test_path.open() as f:
        for i, line in enumerate(f):
            if i >= num_samples:
                break
            ex = json.loads(line)
            pred = generate_doc(model, tokenizer, ex["code"])
            score = scorer.score(ex["doc"], pred)["rougeL"].fmeasure
            sum_f += score
            total += 1
            print(f"[{i+1}] ROUGE-L={score:.3f}")
            print(f"  REF : {ex['doc'][:160]}")
            print(f"  PRED: {pred[:160]}\n")
    if total:
        print(f"\nAverage ROUGE-L over {total} samples: {sum_f/total:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--adapter_dir", default=str(OUT_DIR))
    parser.add_argument("--code_file", help="Path to a .py file to document")
    parser.add_argument("--code", help="Inline code string to document")
    parser.add_argument("--eval", action="store_true", help="Run ROUGE-L eval on test set")
    parser.add_argument("--test_file", default=str(DATA_DIR / "test.jsonl"))
    parser.add_argument("--num_samples", type=int, default=50)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    dtype = torch.float32
    if args.bf16:
        dtype = torch.bfloat16
    elif args.fp16:
        dtype = torch.float16

    adapter = args.adapter_dir if Path(args.adapter_dir).exists() else None
    model, tokenizer = load_model(args.base_model, adapter, dtype)

    if args.eval:
        evaluate(model, tokenizer, Path(args.test_file), args.num_samples)
        return

    if args.code_file:
        code = Path(args.code_file).read_text()
    elif args.code:
        code = args.code
    else:
        code = DEFAULT_CODE

    print("=== INPUT CODE ===")
    print(code)
    print("=== GENERATED DOC ===")
    print(generate_doc(model, tokenizer, code))


if __name__ == "__main__":
    main()
