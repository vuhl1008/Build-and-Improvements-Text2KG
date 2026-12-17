"""Classify triple-extraction errors in a prediction JSONL file.

Run from the repository root:
    python analyze_pretrained_error_types.py
    python analyze_pretrained_error_types.py --prediction outputs/prediction_qwen35/prediction_sft.jsonl

The summary is printed to the terminal. Per-example error details are written
to outputs/prediction_qwen35/error_analysis_sft.jsonl by default.
"""

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.pretrained.evaluate import _split_segments, parse_triples


def normalize_component(value):
    """Normalize formatting using the same rules as normalized Micro F1."""
    value = unicodedata.normalize("NFKC", value).casefold().strip()
    value = value.strip("\"'").strip().replace("_", " ")
    return re.sub(r"\s+", " ", value)


def malformed_segments(text):
    """Return non-empty output segments that do not match S | R | O."""
    if not isinstance(text, str):
        return ["<prediction is not a string>"]
    malformed = []
    for segment in _split_segments(text):
        if not segment:
            continue
        fields = [field.strip() for field in segment.split("|")]
        if len(fields) != 3 or any(not field for field in fields):
            malformed.append(segment)
    return malformed


def relation_error_pairs(missing, extra):
    """Match missing/reference and extra/predicted triples with same S/O.

    An augmenting-path matcher makes the pair count one-to-one when a sample
    has several relations between the same subject and object.
    """
    adjacency = []
    for ref_triple in missing:
        ref_subject, ref_relation, ref_object = ref_triple
        candidates = []
        for pred_index, pred_triple in enumerate(extra):
            pred_subject, pred_relation, pred_object = pred_triple
            same_entities = (
                normalize_component(ref_subject) == normalize_component(pred_subject)
                and normalize_component(ref_object) == normalize_component(pred_object)
            )
            different_relation = (
                normalize_component(ref_relation) != normalize_component(pred_relation)
            )
            if same_entities and different_relation:
                candidates.append(pred_index)
        adjacency.append(candidates)

    matched_prediction = {}

    def match(ref_index, seen):
        for pred_index in adjacency[ref_index]:
            if pred_index in seen:
                continue
            seen.add(pred_index)
            if pred_index not in matched_prediction or match(matched_prediction[pred_index], seen):
                matched_prediction[pred_index] = ref_index
                return True
        return False

    for ref_index in range(len(missing)):
        match(ref_index, set())

    return [
        {"reference": missing[ref_index], "prediction": extra[pred_index]}
        for pred_index, ref_index in sorted(matched_prediction.items())
    ]


def classify_row(row, row_number):
    missing_fields = {"target", "predict"}.difference(row)
    if missing_fields:
        raise ValueError(
            f"Row {row_number} is missing required fields: {sorted(missing_fields)}"
        )

    target = row["target"]
    prediction = row["predict"]
    if not isinstance(target, str):
        raise ValueError(f"Row {row_number}: target must be a string")

    reference_triples = parse_triples(target)
    predicted_triples = parse_triples(prediction)
    missing = sorted(reference_triples - predicted_triples)
    extra = sorted(predicted_triples - reference_triples)

    if missing and extra:
        category = "mixed"
    elif missing:
        category = "missing_only"
    elif extra:
        category = "extra_only"
    else:
        category = "exact"

    malformed = malformed_segments(prediction)
    relation_errors = relation_error_pairs(missing, extra)
    return {
        "row": row_number,
        "category": category,
        "missing_triples": missing,
        "extra_triples": extra,
        "relation_errors": relation_errors,
        "format_errors": malformed,
        "input": row.get("input"),
        "target": target,
        "predict": prediction,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Classify missing, extra, mixed, relation, and format errors."
    )
    parser.add_argument(
        "--prediction",
        type=Path,
        default=Path("outputs/prediction_qwen35/prediction_sft.jsonl"),
        help="Prediction/evaluation JSONL containing target and predict fields.",
    )
    parser.add_argument(
        "--details",
        type=Path,
        default=None,
        help="Output JSONL for per-example details (default: next to prediction file).",
    )
    args = parser.parse_args()

    prediction_path = args.prediction
    if not prediction_path.is_absolute():
        prediction_path = PROJECT_ROOT / prediction_path
    if not prediction_path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {prediction_path}")

    details_path = args.details or prediction_path.with_name(
        f"error_analysis_{prediction_path.stem.removeprefix('prediction_')}.jsonl"
    )
    if not details_path.is_absolute():
        details_path = PROJECT_ROOT / details_path

    results = []
    with prediction_path.open(encoding="utf-8") as file:
        for row_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {prediction_path}:{row_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {prediction_path}:{row_number}")
            results.append(classify_row(row, row_number))

    counts = Counter(result["category"] for result in results)
    relation_error_count = sum(len(result["relation_errors"]) for result in results)
    relation_error_examples = sum(bool(result["relation_errors"]) for result in results)
    format_error_examples = sum(bool(result["format_errors"]) for result in results)
    format_error_segments = sum(len(result["format_errors"]) for result in results)
    total = len(results)

    print(f"File: {prediction_path}")
    print(f"Examples: {total:,}")
    print("\nError type (by example):")
    for category in ("exact", "missing_only", "extra_only", "mixed"):
        count = counts[category]
        print(f"  {category}: {count:,} ({count / max(total, 1):.1%})")
    print("\nRelation errors (same subject/object, different relation after normalization):")
    print(f"  mismatched triple pairs: {relation_error_count:,}")
    print(f"  examples affected: {relation_error_examples:,} ({relation_error_examples / max(total, 1):.1%})")
    print("\nFormat errors (malformed non-empty prediction segments):")
    print(f"  examples affected: {format_error_examples:,} ({format_error_examples / max(total, 1):.1%})")
    print(f"  malformed segments: {format_error_segments:,}")

    details_path.parent.mkdir(parents=True, exist_ok=True)
    with details_path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"\nPer-example details: {details_path}")


if __name__ == "__main__":
    main()
