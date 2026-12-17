import json
from pathlib import Path

from datasets import Dataset
from src.models.pretrained.prompt import SYSTEM_PROMPT


def format_dpo_example(example):
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["input"]},
        ],
        "chosen": [{"role": "assistant", "content": example["chosen"]}],
        "rejected": [{"role": "assistant", "content": example["rejected"]}],
    }


def load_dpo_dataset(path):
    """Load JSONL pairs and format them for DPOTrainer.

    DPOTrainer applies the supplied tokenizer's chat template and tokenizes
    prompt/chosen/rejected internally, so this function keeps messages intact.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"DPO pair file not found: {path}")
    dataset = Dataset.from_json(str(path))
    required = {"input", "chosen", "rejected"}
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(f"DPO pair dataset is missing columns: {sorted(missing)}")
    if len(dataset) == 0:
        raise ValueError(f"DPO pair dataset is empty: {path}")
    return dataset.map(
        format_dpo_example,
        remove_columns=dataset.column_names,
        desc="Formatting DPO prompts and completions",
    )



