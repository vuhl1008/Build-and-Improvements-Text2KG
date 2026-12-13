"""Error analysis tool for Text2KGTransformer (Section VI: Discussion & Error Analysis).

Categorizes errors on test/validation splits:
  - Seen vs. Unseen predicates (critical for WebNLG+ 2020 test split, especially 1-triple bucket)
  - Unparseable output, Wrong Predicate, Entity/Format Mismatch (case / '_' / quotes),
    Missing Triples, Hallucinated Extra Triples
  - Prints concrete qualitative examples per bucket (1, 2, >=3 triples)

Usage:
    python -m src.models.transformer.error_analysis --checkpoint result_hung/best_improved.pt
    python -m src.models.transformer.error_analysis --checkpoint best.pt --bucket 1 --show-examples 15
    python -m src.models.transformer.error_analysis --self-test
"""

import argparse
from collections import Counter
import json
import random
import re
import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.models.transformer.dataset import Text2KGDataset, load_examples
from src.models.transformer.decoding import greedy_decode_cached
from src.models.transformer.evaluate import Triple, load_checkpoint, parse_triples


def _norm_entity(text: str) -> str:
    """Normalize quotes, underscores, and case to detect pure formatting mismatches."""
    text = text.strip().strip('"').strip("'").lower()
    text = text.replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


def classify_example_errors(
    pred_text: str,
    ref_text: str,
    seen_predicates: set[str],
) -> dict:
    """Classify errors for one (prediction, reference) pair."""
    pred_set, parse_err = parse_triples(pred_text)
    ref_set, _ = parse_triples(ref_text)

    ref_preds = {p for _, p, _ in ref_set}
    unseen_ref_preds = ref_preds - seen_predicates
    has_unseen_pred = len(unseen_ref_preds) > 0

    if pred_set == ref_set and not parse_err:
        return {
            "exact_match": True,
            "has_unseen_pred": has_unseen_pred,
            "unseen_ref_preds": sorted(unseen_ref_preds),
            "categories": [],
            "ref_count": len(ref_set),
            "pred_count": len(pred_set),
        }

    categories: list[str] = []
    if parse_err:
        categories.append("unparseable")
    if len(pred_set) < len(ref_set):
        categories.append("missing_triples")
    elif len(pred_set) > len(ref_set):
        categories.append("hallucinated_extra_triples")

    missed_refs = ref_set - pred_set
    wrong_preds = pred_set - ref_set

    if missed_refs:
        pred_by_p = {p for _, p, _ in pred_set}
        norm_pred_triples = {(_norm_entity(s), p.lower(), _norm_entity(o)) for s, p, o in pred_set}

        format_mismatch = False
        wrong_predicate = False
        wrong_entity = False

        for rs, rp, ro in missed_refs:
            if (_norm_entity(rs), rp.lower(), _norm_entity(ro)) in norm_pred_triples:
                format_mismatch = True
            elif rp not in pred_by_p:
                wrong_predicate = True
            else:
                wrong_entity = True

        if has_unseen_pred:
            categories.append("unseen_predicate_in_ref")
        if format_mismatch:
            categories.append("format_mismatch_only")
        if wrong_preds:
            if wrong_predicate:
                categories.append("wrong_predicate")
            if wrong_entity:
                categories.append("wrong_entity")
    elif wrong_preds and "hallucinated_extra_triples" not in categories:
        categories.append("hallucinated_extra_triples")

    return {
        "exact_match": False,
        "has_unseen_pred": has_unseen_pred,
        "unseen_ref_preds": sorted(unseen_ref_preds),
        "categories": categories,
        "ref_count": len(ref_set),
        "pred_count": len(pred_set),
    }


def analyze_predictions(
    sources: list[str],
    predictions: list[str],
    references: list[str],
    seen_predicates: set[str],
    *,
    max_examples: int = 10,
    bucket_filter: str | None = None,
) -> dict:
    """Aggregate error statistics across overall + (1, 2, >=3) triple buckets + seen/unseen split."""
    overall_cats: Counter[str] = Counter()
    bucket_stats: dict[str, dict] = {
        key: {
            "count": 0,
            "exact_match": 0,
            "has_unseen_pred": 0,
            "seen_exact_match": 0,
            "seen_count": 0,
            "unseen_exact_match": 0,
            "unseen_count": 0,
            "error_counts": Counter(),
        }
        for key in ("1", "2", ">=3")
    }
    examples_out: list[dict] = []

    for src, pred, ref in zip(sources, predictions, references):
        info = classify_example_errors(pred, ref, seen_predicates)
        r_cnt = info["ref_count"]
        b_key = "1" if r_cnt <= 1 else ("2" if r_cnt == 2 else ">=3")
        b = bucket_stats[b_key]
        b["count"] += 1
        if info["exact_match"]:
            b["exact_match"] += 1
        if info["has_unseen_pred"]:
            b["has_unseen_pred"] += 1
            b["unseen_count"] += 1
            if info["exact_match"]:
                b["unseen_exact_match"] += 1
        else:
            b["seen_count"] += 1
            if info["exact_match"]:
                b["seen_exact_match"] += 1

        for cat in info["categories"]:
            overall_cats[cat] += 1
            b["error_counts"][cat] += 1

        if not info["exact_match"] and len(examples_out) < max_examples:
            if bucket_filter is None or b_key == bucket_filter:
                examples_out.append({
                    "bucket": b_key,
                    "source": src,
                    "reference": ref,
                    "prediction": pred,
                    "categories": info["categories"],
                    "unseen_ref_preds": info["unseen_ref_preds"],
                })

    # Convert Counters to plain dicts for JSON serialization.
    serialized_buckets = {}
    for key, b in bucket_stats.items():
        cnt = max(b["count"], 1)
        serialized_buckets[key] = {
            "count": b["count"],
            "exact_set_accuracy": b["exact_match"] / cnt,
            "unseen_pred_rate": b["has_unseen_pred"] / cnt,
            "seen_count": b["seen_count"],
            "seen_exact_set_accuracy": b["seen_exact_match"] / max(b["seen_count"], 1),
            "unseen_count": b["unseen_count"],
            "unseen_exact_set_accuracy": b["unseen_exact_match"] / max(b["unseen_count"], 1),
            "error_counts": dict(b["error_counts"]),
        }

    return {
        "total_samples": len(references),
        "overall_error_counts": dict(overall_cats),
        "by_triple_count": serialized_buckets,
        "sample_errors": examples_out,
    }


def print_report(report: dict) -> None:
    print(f"\n=== Error Analysis Summary ({report['total_samples']} samples) ===")
    print("\n1. Seen vs. Unseen Predicate Breakdown by Triple Count:")
    header = (
        f"{'Bucket':<8} {'Count':>6} {'ExactAll':>9} {'Unseen%':>9} "
        f"{'SeenCnt':>8} {'SeenAcc':>9} {'UnseenCnt':>10} {'UnseenAcc':>10}"
    )
    print(header)
    print("-" * len(header))
    for key in ("1", "2", ">=3"):
        b = report["by_triple_count"][key]
        print(
            f"{key:<8} {b['count']:>6d} {b['exact_set_accuracy']*100:>8.2f}% "
            f"{b['unseen_pred_rate']*100:>8.2f}% "
            f"{b['seen_count']:>8d} {b['seen_exact_set_accuracy']*100:>8.2f}% "
            f"{b['unseen_count']:>10d} {b['unseen_exact_set_accuracy']*100:>9.2f}%"
        )

    print("\n2. Error Category Counts (non-exclusive):")
    for cat, count in sorted(report["overall_error_counts"].items(), key=lambda kv: -kv[1]):
        pct = count / max(report["total_samples"], 1) * 100.0
        print(f"  - {cat:<28}: {count:>5d} ({pct:5.2f}%)")

    if report["sample_errors"]:
        print(f"\n3. Sample Errors (showing {len(report['sample_errors'])}):")
        for idx, ex in enumerate(report["sample_errors"], start=1):
            print(f"\n[{idx}] Bucket={ex['bucket']} | Errors={ex['categories']} | UnseenPreds={ex['unseen_ref_preds']}")
            print(f"    SRC : {ex['source']}")
            print(f"    REF : {ex['reference']}")
            print(f"    PRED: {ex['prediction']}")


def _run_self_test() -> None:
    seen = {"leader", "birthDate", "occupation"}
    sources = [
        "The leader of Aarhus is Jacob Bundsgaard.",
        "Alan Shepard was born in New Hampshire.",
        "Nie Haisheng was born on 1964-10-13 and is a fighter pilot.",
    ]
    refs = [
        "Aarhus | leader | Jacob_Bundsgaard",
        "Alan_Shepard | birthPlace | New_Hampshire",
        "Nie_Haisheng | birthDate | 1964-10-13 ; Nie_Haisheng | occupation | Fighter_pilot",
    ]
    preds = [
        'Aarhus | leader | "Jacob Bundsgaard"',  # pure formatting mismatch
        "Alan_Shepard | location | New_Hampshire",  # unseen predicate -> wrong predicate
        "Nie_Haisheng | birthDate | 1964-10-13",  # missing triple
    ]
    report = analyze_predictions(sources, preds, refs, seen, max_examples=5)
    assert report["overall_error_counts"]["format_mismatch_only"] == 1
    assert report["overall_error_counts"]["unseen_predicate_in_ref"] == 1
    assert report["overall_error_counts"]["wrong_predicate"] == 1
    assert report["overall_error_counts"]["missing_triples"] == 1
    assert report["by_triple_count"]["1"]["unseen_count"] == 1
    print("Self-test PASSED: error_analysis verified.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Text2KGTransformer errors and seen/unseen predicates.")
    parser.add_argument("--checkpoint", type=Path, help="Path to best.pt checkpoint.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Override raw WebNLG directory.")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--num-samples", type=int, default=0, help="0 analyzes the full split.")
    parser.add_argument("--max-gen-len", type=int, default=128)
    parser.add_argument("--bucket", choices=("1", "2", ">=3"), default=None, help="Filter printed examples by bucket.")
    parser.add_argument("--show-examples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        _run_self_test()
        return
    if args.checkpoint is None:
        raise ValueError("--checkpoint is required unless --self-test is passed")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, config = load_checkpoint(args.checkpoint, device)

    raw_dir = args.raw_dir if args.raw_dir is not None else config.raw_dir
    examples = load_examples(raw_dir)

    seen_predicates: set[str] = set()
    for row in examples["train"]:
        ref_triples, _ = parse_triples(row["target"])
        seen_predicates.update(p for _, p, _ in ref_triples)

    dataset = Text2KGDataset(examples[args.split], tokenizer, config.max_len)
    total = len(dataset)
    if args.num_samples > 0 and args.num_samples < total:
        indices = random.Random(args.seed).sample(range(total), args.num_samples)
    else:
        indices = list(range(total))

    max_gen_len = min(args.max_gen_len, config.max_len)
    sources: list[str] = []
    references: list[str] = []
    predictions: list[str] = []

    for idx in indices:
        src = dataset[idx]["src"].to(device)
        out_ids, _ = greedy_decode_cached(model, src, max_gen_len)
        sources.append(dataset.examples[idx]["input"])
        references.append(dataset.examples[idx]["target"])
        predictions.append(tokenizer.decode(out_ids, skip_special_tokens=False))

    report = analyze_predictions(
        sources, predictions, references, seen_predicates,
        max_examples=args.show_examples, bucket_filter=args.bucket,
    )
    print_report(report)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved error analysis JSON to {args.output_json}")


if __name__ == "__main__":
    main()
