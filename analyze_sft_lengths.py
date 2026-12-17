"""Measure SFT input/target token lengths using the project's exact chat template.

Run from the repository root:
    python analyze_sft_lengths.py
    python analyze_sft_lengths.py --split train validation --max-length 384
"""

import argparse
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from transformers import AutoTokenizer

from src.data.prepare_sft import load_raw_splits, prepare_webnlg_dataset
from src.models.pretrained.prompt import SYSTEM_PROMPT
from src.utils.config import load_config


def percentile(values, percent):
    """Nearest-rank percentile; returns an observed integer token length."""
    ordered = sorted(values)
    index = max(0, math.ceil(percent / 100 * len(ordered)) - 1)
    return ordered[index]


def summarize(label, values):
    if not values:
        print(f"  {label}: no samples")
        return
    print(
        f"  {label}: mean={sum(values) / len(values):.1f}, "
        f"median={percentile(values, 50)}, p90={percentile(values, 90)}, "
        f"p95={percentile(values, 95)}, p99={percentile(values, 99)}, "
        f"max={max(values)} tokens"
    )


def token_lengths(tokenizer, example):
    prompt_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["input"]},
    ]
    full_messages = prompt_messages + [
        {"role": "assistant", "content": example["target"]},
    ]

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("Prompt token IDs are not a prefix of full SFT sequence")

    # These two lengths are useful for understanding the data itself. The
    # full length is the one that must fit in SFT max_length.
    input_ids = tokenizer(example["input"], add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(example["target"], add_special_tokens=False)["input_ids"]
    return len(input_ids), len(target_ids), len(prompt_ids), len(full_ids)


def main():
    config = load_config(PROJECT_ROOT / "configs/fine_tuning.yaml")
    parser = argparse.ArgumentParser(
        description="Analyze SFT token lengths and estimate a suitable max_length."
    )
    parser.add_argument(
        "--split", nargs="+", default=config["dataset"].get("splits", ["train"]),
        choices=["train", "validation", "test"],
        help="Dataset splits to inspect (default: all configured splits).",
    )
    parser.add_argument(
        "--max-length", type=int, default=config["training"]["max_length"],
        help="Current max_length, used to report truncation estimates.",
    )
    parser.add_argument(
        "--cache-dir", type=Path,
        help="Override the Hugging Face cache path from the YAML config.",
    )
    parser.add_argument(
        "--local-files-only", action="store_true",
        help="Load tokenizer only from the local Hugging Face cache.",
    )
    args = parser.parse_args()

    raw_dir = PROJECT_ROOT / config["dataset"]["raw_dir"]
    raw = load_raw_splits(raw_dir, args.split)
    prepared = prepare_webnlg_dataset(raw)

    model = config["model"]
    cache_dir = args.cache_dir or (PROJECT_ROOT / model["cache_dir"])
    print(f"Loading tokenizer: {model['id']}")
    print(f"Cache directory: {cache_dir}")
    tokenizer = AutoTokenizer.from_pretrained(
        model["id"],
        revision=model.get("revision", "main"),
        cache_dir=str(cache_dir),
        local_files_only=args.local_files_only,
    )

    combined_full_lengths = []
    combined_prompt_lengths = []
    for split in args.split:
        rows = prepared[split]
        measured = [token_lengths(tokenizer, row) for row in rows]
        input_lengths = [row[0] for row in measured]
        target_lengths = [row[1] for row in measured]
        prompt_lengths = [row[2] for row in measured]
        full_lengths = [row[3] for row in measured]
        combined_full_lengths.extend(full_lengths)
        combined_prompt_lengths.extend(prompt_lengths)

        truncated = sum(length > args.max_length for length in full_lengths)
        prompts_too_long = sum(length >= args.max_length for length in prompt_lengths)
        print(f"\n[{split}] {len(rows):,} examples")
        summarize("Input text only", input_lengths)
        summarize("Target text only", target_lengths)
        summarize("Prompt with system/chat template", prompt_lengths)
        summarize("Complete SFT sequence", full_lengths)
        print(
            f"  At max_length={args.max_length}: {truncated:,}/{len(rows):,} "
            f"({100 * truncated / max(1, len(rows)):.2f}%) would be truncated; "
            f"{prompts_too_long:,} prompts leave no room for target."
        )

    if combined_full_lengths:
        p99 = percentile(combined_full_lengths, 99)
        p995 = percentile(combined_full_lengths, 99.5)
        maximum = max(combined_full_lengths)
        print("\n[Recommendation across selected splits]")
        print(f"  99% coverage: max_length >= {p99}")
        print(f"  99.5% coverage: max_length >= {p995}")
        print(f"  100% coverage: max_length >= {maximum}")
        print(
            "  Choose a rounded-up value above the desired percentile, subject "
            "to GPU memory. For a training-only choice, inspect train (and use "
            "validation only to check that it is not unexpectedly longer)."
        )
        if max(combined_prompt_lengths) >= args.max_length:
            print(
                "  WARNING: at least one prompt is already as long as max_length; "
                "that example cannot contribute target tokens and the current "
                "SFT preprocessing raises an error for it."
            )


if __name__ == "__main__":
    main()
