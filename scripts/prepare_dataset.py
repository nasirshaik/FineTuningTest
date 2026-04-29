"""
Download and clean a code -> documentation dataset for fine-tuning.

Uses `code_x_glue_ct_code_to_text` (Python subset) which provides paired
function source code and natural-language docstrings.

Outputs JSONL files under ./data/ with fields: {"code": ..., "doc": ...}
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

MIN_CODE_CHARS = 40
MAX_CODE_CHARS = 2000
MIN_DOC_WORDS = 4
MAX_DOC_WORDS = 120


def clean_doc(doc: str) -> str:
    if not doc:
        return ""
    # Strip common docstring artifacts
    doc = doc.strip().strip('"').strip("'").strip()
    # Remove parameter / return blocks - keep first paragraph only
    doc = re.split(r"\n\s*(?:Args?|Arguments|Parameters|Returns?|Raises?|Yields?|Examples?|Note|See)\s*[:\n]", doc, maxsplit=1, flags=re.IGNORECASE)[0]
    # Collapse whitespace
    doc = re.sub(r"\s+", " ", doc).strip()
    # Drop trailing colons
    doc = doc.rstrip(":;,")
    return doc


def clean_code(code: str) -> str:
    if not code:
        return ""
    # Normalize line endings & trim trailing whitespace per line
    lines = [ln.rstrip() for ln in code.replace("\r\n", "\n").split("\n")]
    # Drop leading/trailing blank lines
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def is_valid(example: dict) -> bool:
    code = example["code"]
    doc = example["doc"]
    if not code or not doc:
        return False
    if len(code) < MIN_CODE_CHARS or len(code) > MAX_CODE_CHARS:
        return False
    words = doc.split()
    if len(words) < MIN_DOC_WORDS or len(words) > MAX_DOC_WORDS:
        return False
    # Skip non-English-ish docs (very crude heuristic)
    if sum(1 for c in doc if ord(c) > 127) > len(doc) * 0.2:
        return False
    return True


def process_split(ds, split_name: str, out_path: Path, limit: int | None) -> int:
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for ex in ds:
            code = clean_code(ex.get("code") or "")
            doc = clean_doc(ex.get("docstring") or "")
            rec = {"code": code, "doc": doc}
            if not is_valid(rec):
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
            if limit and count >= limit:
                break
    print(f"[{split_name}] wrote {count} records -> {out_path}")
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="code_x_glue_ct_code_to_text")
    parser.add_argument("--config", default="python")
    parser.add_argument("--train_limit", type=int, default=20000)
    parser.add_argument("--val_limit", type=int, default=1000)
    parser.add_argument("--test_limit", type=int, default=500)
    parser.add_argument("--out_dir", default=str(DATA_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.dataset} ({args.config}) ...")
    ds = load_dataset(args.dataset, args.config, trust_remote_code=True)

    process_split(ds["train"], "train", out_dir / "train.jsonl", args.train_limit)
    process_split(ds["validation"], "validation", out_dir / "val.jsonl", args.val_limit)
    process_split(ds["test"], "test", out_dir / "test.jsonl", args.test_limit)

    print("Done.")


if __name__ == "__main__":
    main()
