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
            chosen_source = "generated"
        else:
            chosen_score = _triple_f1(row["target"], target_triples)
            chosen = row["target"]
            chosen_source = "gold"

        if chosen == rejected or chosen_score - rejected_score < min_f1_gap:
            skipped += 1
            continue

        pairs.append({
            "input": row["input"],
            "target": row["target"],
            "chosen": chosen,
            "rejected": rejected,
            "chosen_source": chosen_source,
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
    gold_chosen = sum(pair["chosen_source"] == "gold" for pair in pairs)
    generated_chosen = len(pairs) - gold_chosen
    candidate_scores = []
    best_scores = []
    worst_scores = []
    rows_with_perfect_candidate = 0
    for row in candidates:
        target_triples = parse_triples(row["target"])
        valid = [
            candidate.strip()
            for candidate in row["predict"]
            if isinstance(candidate, str) and candidate.strip()
        ]
        scores = [_triple_f1(candidate, target_triples) for candidate in valid]
        candidate_scores.extend(scores)
        if scores:
            best_scores.append(max(scores))
            worst_scores.append(min(scores))
            rows_with_perfect_candidate += max(scores) == 1.0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for pair in pairs:
            file.write(json.dumps(pair, ensure_ascii=False) + "\n")
    return {
        "candidates": len(candidates),
        "pairs": len(pairs),
        "skipped": skipped,
        "chosen_from_gold": gold_chosen,
        "chosen_from_generated": generated_chosen,
        "rows_with_perfect_candidate": rows_with_perfect_candidate,
        "candidate_count": len(candidate_scores),
        "mean_candidate_f1": (
            sum(candidate_scores) / len(candidate_scores) if candidate_scores else 0.0
        ),
        "mean_best_candidate_f1": (
            sum(best_scores) / len(best_scores) if best_scores else 0.0
        ),
        "mean_worst_candidate_f1": (
            sum(worst_scores) / len(worst_scores) if worst_scores else 0.0
        ),
        "mean_chosen_f1": (
            sum(pair["chosen_f1"] for pair in pairs) / len(pairs) if pairs else 0.0
        ),
        "mean_rejected_f1": (
            sum(pair["rejected_f1"] for pair in pairs) / len(pairs) if pairs else 0.0
        ),
        "min_f1_gap": min_f1_gap,
        "output": str(output_path),
    }

