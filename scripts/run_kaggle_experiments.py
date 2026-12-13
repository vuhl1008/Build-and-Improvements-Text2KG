"""All-in-one overnight Kaggle runner for Text2KG Transformer improvements.

Runs automatically without manual 'run-xxxx' copy-pasting and zips all results into
<out-dir>/kaggle_results.zip after EVERY stage so nothing is lost.

Recommended on Kaggle before going to sleep:
    Use "Save Version" -> "Save & Run All (Commit)" (runs headlessly up to 12h,
    you can close your laptop and download kaggle_results.zip from the Output tab!).

Usage:
    python scripts/run_kaggle_experiments.py \
        --target-checkpoint result_hung/best_improved.pt \
        --out-dir /kaggle/working/kaggle_results
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str], step_name: str) -> None:
    print(f"\n{'=' * 70}\n[STEP] {step_name}\nCMD: {' '.join(cmd)}\n{'=' * 70}", flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def _zip_results(out_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(out_dir.rglob("*")):
            if file_path.is_file() and file_path != zip_path:
                zf.write(file_path, arcname=file_path.relative_to(out_dir))
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[SAVED] Updated {zip_path} ({size_mb:.2f} MB)", flush=True)


def _find_latest_run(runs_dir: Path) -> Path:
    runs = [p for p in runs_dir.iterdir() if p.is_dir() and (p / "best.pt").exists()]
    if not runs:
        raise FileNotFoundError(f"No completed run with best.pt found in {runs_dir}")
    return max(runs, key=lambda p: (p / "best.pt").stat().st_mtime)


def main() -> None:
    parser = argparse.ArgumentParser(description="Overnight Kaggle experiment runner.")
    parser.add_argument(
        "--target-checkpoint", type=Path, default=PROJECT_ROOT / "result_hung/best_improved.pt",
        help="Path to trained 6L target checkpoint.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("/kaggle/working/kaggle_results"),
        help="Directory where all JSONs, draft checkpoint, and zip archive are saved.",
    )
    parser.add_argument("--draft-epochs", type=int, default=15)
    parser.add_argument("--draft-batch-size", type=int, default=64)
    parser.add_argument("--num-samples", type=int, default=0, help="0 = full split (1779 test).")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir.parent / "kaggle_results.zip"
    py = sys.executable

    target_ckpt = args.target_checkpoint.resolve()
    if not target_ckpt.exists():
        raise FileNotFoundError(f"Target checkpoint not found: {target_ckpt}")

    # Step 1: Ensure WebNLG raw dataset is downloaded.
    raw_dir = PROJECT_ROOT / "data/raw"
    if not (raw_dir / "test.jsonl").exists():
        _run(
            [
                py, "-c",
                "from src.data.loading import download_dataset; "
                "from src.utils.config import load_config; "
                "print(download_dataset(load_config('configs/download.yaml')['dataset']))",
            ],
            "Download WebNLG dataset",
        )

    # Step 2: Train Small Draft Model (2L, d=128) sharing the target tokenizer.
    draft_runs_dir = out_dir / "draft_runs"
    _run(
        [
            py, "-m", "src.models.transformer.train",
            "--tokenizer-path", str(target_ckpt),
            "--output-dir", str(draft_runs_dir),
            "--num-layers", "2",
            "--d-model", "128",
            "--num-heads", "4",
            "--d-ff", "512",
            "--epochs", str(args.draft_epochs),
            "--batch-size", str(args.draft_batch_size),
            "--use-rope",
            "--pre-norm",
            "--tie-weights",
        ],
        "Train Small Draft Model (2L, d=128)",
    )
    latest_draft_run = _find_latest_run(draft_runs_dir)
    draft_ckpt = out_dir / "best_draft_2L.pt"
    shutil.copy2(latest_draft_run / "best.pt", draft_ckpt)
    if (latest_draft_run / "history.json").exists():
        shutil.copy2(latest_draft_run / "history.json", out_dir / "history_draft_2L.json")
    _zip_results(out_dir, zip_path)

    # Step 3: Evaluate all 5 modes at gamma=4 (greedy, greedy_cached, pld, pld_v2, draft_model).
    eval_5_cmd = [
        py, "-m", "src.models.transformer.evaluate",
        "--checkpoint", str(target_ckpt),
        "--draft-checkpoint", str(draft_ckpt),
        "--split", "test",
        "--modes", "greedy", "greedy_cached", "pld", "pld_v2", "draft_model",
        "--gamma", "4",
        "--output-json", str(out_dir / "eval_all_5_modes_g4.json"),
    ]
    if args.num_samples > 0:
        eval_5_cmd += ["--num-samples", str(args.num_samples)]
    _run(eval_5_cmd, "Evaluate all 5 decoding modes (gamma=4)")
    _zip_results(out_dir, zip_path)

    # Step 4: Fast gamma=6 sweep for speculative modes (skipping slow uncached greedy).
    eval_g6_cmd = [
        py, "-m", "src.models.transformer.evaluate",
        "--checkpoint", str(target_ckpt),
        "--draft-checkpoint", str(draft_ckpt),
        "--split", "test",
        "--modes", "greedy_cached", "pld_v2", "draft_model",
        "--gamma", "6",
        "--output-json", str(out_dir / "eval_spec_g6.json"),
    ]
    if args.num_samples > 0:
        eval_g6_cmd += ["--num-samples", str(args.num_samples)]
    _run(eval_g6_cmd, "Evaluate speculative modes (gamma=6)")
    _zip_results(out_dir, zip_path)

    # Step 5: Error Analysis on test split (Seen vs. Unseen predicates + 1-triple examples).
    err_cmd = [
        py, "-m", "src.models.transformer.error_analysis",
        "--checkpoint", str(target_ckpt),
        "--split", "test",
        "--bucket", "1",
        "--show-examples", "15",
        "--output-json", str(out_dir / "error_analysis_test.json"),
    ]
    if args.num_samples > 0:
        err_cmd += ["--num-samples", str(args.num_samples)]
    _run(err_cmd, "Error Analysis on test split")
    _zip_results(out_dir, zip_path)

    # Step 6: Evaluate on Validation split (Seen domains) for Seen vs. Unseen comparison.
    if not args.skip_validation:
        val_cmd = [
            py, "-m", "src.models.transformer.evaluate",
            "--checkpoint", str(target_ckpt),
            "--split", "validation",
            "--modes", "greedy_cached",
            "--output-json", str(out_dir / "eval_validation_seen.json"),
        ]
        if args.num_samples > 0:
            val_cmd += ["--num-samples", str(args.num_samples)]
        _run(val_cmd, "Evaluate on validation split (Seen domains)")
        _zip_results(out_dir, zip_path)

    print(f"\nALL DONE! Download your results from: {zip_path}", flush=True)


if __name__ == "__main__":
    main()
