import json
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.pretrained.evaluate import evaluate
from src.utils.config import load_config


def main():
    config = load_config(PROJECT_ROOT / "configs/fine_tuning.yaml")
    parser = argparse.ArgumentParser(description="Evaluate saved Text2KG predictions")
    parser.add_argument(
        "--stage",
        choices=("sft", "dpo"),
        default="sft",
        help="Which model's predictions to evaluate",
    )
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        help="Override the default prediction directory for the selected stage",
    )
    args = parser.parse_args()
    if args.prediction_dir is not None:
        prediction_dir = args.prediction_dir
    elif args.stage == "sft":
        prediction_dir = PROJECT_ROOT / config["dataset"]["results"]
    else:
        prediction_dir = PROJECT_ROOT / "outputs/prediction_qwen35_dpo"
    if not prediction_dir.is_absolute():
        prediction_dir = PROJECT_ROOT / prediction_dir
    prediction_path = prediction_dir / f"prediction_{args.stage}.jsonl"
    metrics_path = prediction_dir / f"metrics_{args.stage}.jsonl"

    metrics = evaluate(prediction_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as file:
        file.write(json.dumps(metrics, ensure_ascii=False) + "\n")
    print(f"Full-triple Micro Precision: {metrics['micro_precision']:.4f}")
    print(f"Full-triple Micro Recall:    {metrics['micro_recall']:.4f}")
    print(f"Full-triple Micro F1:        {metrics['micro_f1']:.4f}")
    print(
        "Normalized Micro F1:          "
        f"{metrics['normalized_micro_f1']:.4f}"
    )
    print(
        "Literal-split malformed segments: "
        f"{metrics['literal_split_malformed_segments']} in "
        f"{metrics['examples_with_literal_split_malformed_segments']} examples"
    )
    print(f"Metrics saved to: {metrics_path}")

if __name__ == "__main__":
    main()
