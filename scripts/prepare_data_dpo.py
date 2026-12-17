import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prepare_dpo import create_pairs_for_split
from src.utils.config import load_config


def main():
    config = load_config(PROJECT_ROOT / "configs/dpo.yaml")
    d = config['dataset']
    p = config['pairing']
    data_dir = PROJECT_ROOT / d["data_dir"]
    candidates_dir = data_dir / "candidates"
    min_f1_gap = float(p["min_f1_gap"])
    pairs_dir = data_dir / "pairs"

    for split in ("train", "val"):
        summary = create_pairs_for_split(
            candidates_dir / f"{split}.jsonl",
            pairs_dir / f"{split}.jsonl",
            min_f1_gap=min_f1_gap,
        )
        print(
            f"{split}: {summary['pairs']} pairs from {summary['candidates']} candidates; "
            f"skipped {summary['skipped']}; "
            f"chosen gold/generated={summary['chosen_from_gold']}/"
            f"{summary['chosen_from_generated']}; "
            f"perfect-candidate rows={summary['rows_with_perfect_candidate']}; "
            f"candidate F1 mean/best/worst={summary['mean_candidate_f1']:.3f}/"
            f"{summary['mean_best_candidate_f1']:.3f}/"
            f"{summary['mean_worst_candidate_f1']:.3f}; "
            f"mean F1 chosen/rejected={summary['mean_chosen_f1']:.3f}/"
            f"{summary['mean_rejected_f1']:.3f} -> {summary['output']}"
        )

if __name__ == "__main__":
    main()
