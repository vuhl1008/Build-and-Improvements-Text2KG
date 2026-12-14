import json
from pathlib import Path

from src.models.pretrained.evaluate import parse_triples

#Load candidates đã tạo
def load_candidates(path):
    path = Path(path)
    rows = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object in {path}:{line_number}")
            missing = {"input", "target", "predict"}.difference(row)
            if missing:
                raise ValueError(f"Candidate row {line_number} is missing fields: {sorted(missing)}")
            if not isinstance(row["predict"], list):
                raise ValueError(f"Candidate row {line_number}: 'predict' must be a list")
            rows.append(row)
    return rows


#Tính F1 từng cặp
def _triple_f1(candidate, target_triples):
    candidate_triples = parse_triples(candidate)
    true_positives = len(candidate_triples & target_triples)
    denominator = len(candidate_triples) + len(target_triples)
    return 2 * true_positives / denominator if denominator else 0.0

#Tạo cặp
def create_pairs(candidates, min_f1_gap):
    """Build pairs using a perfect candidate or the gold target as chosen.

    Keep a pair only when chosen F1 minus rejected F1 is at least
    ``min_f1_gap``. When no generated candidate has F1=1, the gold target is
    used as chosen. The lowest-scoring generated candidate is always rejected.
    """
    if not 0.0 <= min_f1_gap <= 1.0:
        raise ValueError("min_f1_gap must be between 0.0 and 1.0")

    pairs = []
    skipped = 0
    for row in candidates:
        valid = [candidate.strip() for candidate in row["predict"]
                 if isinstance(candidate, str) and candidate.strip()]
        if not valid:
            skipped += 1
            continue

        target_triples = parse_triples(row["target"])
        scored = [(_triple_f1(candidate, target_triples), index, candidate)
                  for index, candidate in enumerate(valid)]
        rejected_score, _, rejected = min(scored, key=lambda item: (item[0], item[1]))

        perfect_candidates = [item for item in scored if item[0] == 1.0]
        if perfect_candidates:
            chosen_score, _, chosen = perfect_candidates[0]
        else:
            chosen_score = _triple_f1(row["target"], target_triples)
            chosen = row["target"]

        if chosen == rejected or chosen_score - rejected_score < min_f1_gap:
            skipped += 1
            continue

        pairs.append({
            "input": row["input"],
            "target": row["target"],
            "chosen": chosen,
            "rejected": rejected,
            "chosen_f1": chosen_score,
            "rejected_f1": rejected_score,
        })
    return pairs, skipped


def create_pairs_for_split(candidates_path, output_path, min_f1_gap):
    """Create a JSONL preference dataset for one split."""
    candidates_path = Path(candidates_path)
    output_path = Path(output_path)
    if not 0.0 <= min_f1_gap <= 1.0:
        raise ValueError("min_f1_gap must be between 0.0 and 1.0")
    candidates = load_candidates(candidates_path)
    pairs, skipped = create_pairs(candidates, min_f1_gap=min_f1_gap)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for pair in pairs:
            file.write(json.dumps(pair, ensure_ascii=False) + "\n")
    return {
        "candidates": len(candidates),
        "pairs": len(pairs),
        "skipped": skipped,
        "min_f1_gap": min_f1_gap,
        "output": str(output_path),
    }

