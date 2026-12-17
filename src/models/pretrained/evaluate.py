
import json
import re
from pathlib import Path

Triple = tuple[str, str, str]
_SEMICOLON = re.compile(r'"(?:\\.|[^"\\])*"|&(?:[A-Za-z][A-Za-z0-9]*|#\d+|#[xX][0-9a-fA-F]+);|;')


def parse_triples(text):

    if not isinstance(text, str) or not text.strip():
        return set()

    boundaries = [m.start() for m in _SEMICOLON.finditer(text) if m.group() == ";"]
    segments = [text[left + 1:right].strip()
                for left, right in zip([-1, *boundaries], [*boundaries, len(text)])]
    triples: set[Triple] = set()
    for segment in segments:
        parts = [part.strip() for part in segment.split("|")]
        if len(parts) == 3 and all(parts):
            triples.add((parts[0], parts[1], parts[2]))
    return triples


def parse(dataset):
    """Parse prediction rows into predicted and reference triple sets."""
    predictions: list[set[Triple]] = []
    references: list[set[Triple]] = []
    for index, row in enumerate(dataset, start=1):
        missing = {"target", "predict"}.difference(row)
        if missing:
            raise ValueError(f"Prediction row {index} is missing fields: {sorted(missing)}")
        predictions.append(parse_triples(row["predict"]))
        references.append(parse_triples(row["target"]))
    return predictions, references


def compute_micro_metrics(predictions, references):
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same number of rows")

    true_positives = sum(len(pred & ref) for pred, ref in zip(predictions, references))
    predicted_count = sum(map(len, predictions))
    reference_count = sum(map(len, references))
    precision = true_positives / predicted_count if predicted_count else 0.0
    recall = true_positives / reference_count if reference_count else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "level": "full_triple",
        "examples": len(references),
        "true_positives": true_positives,
        "predicted_triples": predicted_count,
        "reference_triples": reference_count,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
    }


def evaluate(prediction_path):
    """Load prediction JSONL and return full-triple micro metrics."""
    prediction_path = Path(prediction_path)
    rows = []
    with prediction_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {prediction_path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object in {prediction_path}:{line_number}")
            rows.append(row)

    predictions, references = parse(rows)
    return compute_micro_metrics(predictions, references)
