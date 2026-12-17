"""Evaluate triple-level self-consistency with an SFT LoRA model.

On validation, sweeps vote thresholds and selects one by strict F1. On test,
applies a fixed threshold selected from validation without tuning on test.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prepare_sft import load_raw_splits
from src.models.pretrained.evaluate import evaluate, parse_triples
from src.models.pretrained.loading import download_model
from src.models.pretrained.predict import build_prompt, generate_for_eval, load_inference_model
from src.utils.config import load_config
from vllm import SamplingParams
from vllm.lora.request import LoRARequest


def vote_triples(candidate_texts, threshold):
    """Return triples present in at least ``threshold`` sampled generations."""
    if threshold < 1 or threshold > len(candidate_texts):
        raise ValueError("threshold must be between 1 and the number of candidates")
    votes = Counter()
    for text in candidate_texts:
        # Count a triple at most once per sampled response.
        votes.update(parse_triples(text))
    selected = sorted(triple for triple, count in votes.items() if count >= threshold)
    return " ; ".join(" | ".join(triple) for triple in selected)


def save_predictions(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def score_rows(rows, output_dir, name):
    prediction_path = output_dir / f"prediction_{name}.jsonl"
    metrics_path = output_dir / f"metrics_{name}.json"
    save_predictions(rows, prediction_path)
    metrics = evaluate(prediction_path)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metrics, prediction_path, metrics_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation",
                        help="Tune vote threshold on validation or apply a fixed threshold on test")
    parser.add_argument("--threshold", type=int, default=None,
                        help="Required with --split test; use best_threshold from validation summary.json")
    parser.add_argument("--num-samples", type=int, default=5,
                        help="Number of sampled outputs per input (default: 5)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-examples", type=int, default=None,
                        help="Optional split subset for a quick smoke run")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory; defaults to outputs/self_consistency_qwen35/<split>")
    args = parser.parse_args()
    if args.num_samples < 2:
        parser.error("--num-samples must be at least 2")
    if not 0.0 < args.temperature or not 0.0 < args.top_p <= 1.0:
        parser.error("temperature must be positive and top-p must be in (0, 1]")
    if args.max_examples is not None and args.max_examples < 1:
        parser.error("--max-examples must be positive")
    if args.split == "test":
        if args.threshold is None:
            parser.error("--threshold is required with --split test; choose it on validation first")
        if not 1 <= args.threshold <= args.num_samples:
            parser.error("--threshold must be between 1 and --num-samples")
    elif args.threshold is not None:
        parser.error("Do not pass --threshold on validation; validation sweeps all thresholds")

    config = load_config(PROJECT_ROOT / "configs/fine_tuning.yaml")
    training, data = config["training"], config["dataset"]
    split_index = 1 if args.split == "validation" else 2
    split_name = data["splits"][split_index]
    dataset = load_raw_splits(
        PROJECT_ROOT / data["processed_dir"], splits=(split_name,)
    )[split_name]
    if args.max_examples is not None:
        dataset = dataset.select(range(min(args.max_examples, len(dataset))))

    adapter_path = PROJECT_ROOT / training["output_dir"] / "final_adapter_sft"
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"SFT adapter not found: {adapter_path}")
    base_model_path = download_model(config["model"])
    llm, tokenizer = load_inference_model(base_model_path, adapter_path, config)
    lora_request = LoRARequest("text2kg-sft-self-consistency", 1, str(adapter_path))
    max_tokens = config["generation"]["max_tokens"]

    output_dir = args.output_dir or Path(f"outputs/self_consistency_qwen35/{args.split}")
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    greedy = generate_for_eval(
        llm, tokenizer, dataset, max_tokens=max_tokens, lora_request=lora_request
    )
    baseline_rows = [dict(row) for row in greedy]
    baseline_metrics, baseline_path, baseline_metrics_path = score_rows(
        baseline_rows, output_dir, "greedy"
    )
    print(f"greedy: P={baseline_metrics['micro_precision']:.4f} "
          f"R={baseline_metrics['micro_recall']:.4f} F1={baseline_metrics['micro_f1']:.4f}")

    prompts = [build_prompt(text, tokenizer) for text in dataset["input"]]
    sampling = SamplingParams(
        n=args.num_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=max_tokens,
        stop_token_ids=list({
            token_id for token_id in (
                tokenizer.eos_token_id,
                tokenizer.convert_tokens_to_ids("<|im_end|>"),
            ) if token_id is not None
        }),
        seed=args.seed,
    )
    outputs = llm.generate(prompts, sampling, lora_request=lora_request)
    candidates = [
        [candidate.text.strip() for candidate in request.outputs]
        for request in outputs
    ]
    candidate_rows = [
        {"input": row["input"], "target": row["target"], "candidates": samples}
        for row, samples in zip(dataset, candidates)
    ]
    candidates_path = output_dir / f"candidates_{args.split}.jsonl"
    save_predictions(candidate_rows, candidates_path)

    threshold_results = {}
    if args.split == "validation":
        thresholds = range(1, args.num_samples + 1)
    else:
        thresholds = (args.threshold,)

    scores = {}
    for threshold in thresholds:
        rows = [
            {
                "input": row["input"],
                "target": row["target"],
                "predict": vote_triples(samples, threshold),
            }
            for row, samples in zip(dataset, candidates)
        ]
        metrics, prediction_path, metrics_path = score_rows(
            rows, output_dir, f"vote_k{threshold}"
        )
        scores[threshold] = metrics["micro_f1"]
        threshold_results[str(threshold)] = {
            "metrics": metrics,
            "prediction": str(prediction_path),
            "metrics_file": str(metrics_path),
        }
        print(f"vote k={threshold}/{args.num_samples}: "
              f"P={metrics['micro_precision']:.4f} "
              f"R={metrics['micro_recall']:.4f} F1={metrics['micro_f1']:.4f}")

    if args.split == "validation":
        # On equal F1, favor the larger threshold to reduce unsupported triples.
        selected_threshold = max(scores, key=lambda threshold: (scores[threshold], threshold))
        selected_metrics = threshold_results[str(selected_threshold)]["metrics"]
        selected_prediction = threshold_results[str(selected_threshold)]["prediction"]
        selected_metrics_file = threshold_results[str(selected_threshold)]["metrics_file"]
        print(f"Best validation threshold: k={selected_threshold}/{args.num_samples}")
    else:
        selected_threshold = args.threshold
        selected_metrics = threshold_results[str(selected_threshold)]["metrics"]
        selected_prediction = threshold_results[str(selected_threshold)]["prediction"]
        selected_metrics_file = threshold_results[str(selected_threshold)]["metrics_file"]

    summary = {
        "split": args.split,
        "examples": len(dataset),
        "num_samples": args.num_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "greedy_baseline": {
            "metrics": baseline_metrics,
            "prediction": str(baseline_path),
            "metrics_file": str(baseline_metrics_path),
        },
        "threshold_results": threshold_results,
        "selected_threshold": selected_threshold,
        "selected_metrics": selected_metrics,
        "selected_prediction": selected_prediction,
        "selected_metrics_file": selected_metrics_file,
        "candidates": str(candidates_path),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
