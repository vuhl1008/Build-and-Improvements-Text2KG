"""All-in-one Kaggle ablation runner for:
  Exp A: Stronger Regularization (dropout=0.3, weight_decay=0.05)
  Exp B: Copy Mechanism / Pointer-Generator + Regularization (--use-copy, dropout=0.25, weight_decay=0.05)

Reuses the exact tokenizer from best_improved.pt (if provided) for 100% fair comparison,
evaluates Test (with greedy_cached + pld_v2 gamma=6), Validation (Seen), and Error Analysis,
and zips everything into /kaggle/working/kaggle_copy_results.zip after EVERY stage!

Usage on Kaggle ("Save Version" -> "Save & Run All (Commit)"):
    python scripts/run_kaggle_copy_ablation.py \
        --tokenizer-from /kaggle/input/datasets/stormcloud393/filept/best_improved.pt \
        --out-dir /kaggle/working/kaggle_copy_results
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str], step_name: str) -> None:
    print(f"\n{'=' * 72}\n[STEP] {step_name}\nCMD: {' '.join(cmd)}\n{'=' * 72}", flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def _zip_results(out_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(out_dir.rglob("*")):
            if file_path.is_file() and file_path != zip_path:
                # Keep zip compact by skipping duplicate draft_runs / sub-run best.pt copies
                if file_path.suffix == ".pt" and file_path.parent != out_dir:
                    continue
                zf.write(file_path, arcname=file_path.relative_to(out_dir))
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[SAVED] Updated {zip_path} ({size_mb:.2f} MB)", flush=True)


def _find_latest_run(runs_dir: Path) -> Path:
    runs = [p for p in runs_dir.iterdir() if p.is_dir() and (p / "best.pt").exists()]
    if not runs:
        raise FileNotFoundError(f"No completed run with best.pt found in {runs_dir}")
    return max(runs, key=lambda p: (p / "best.pt").stat().st_mtime)


def _run_experiment(
    py: str,
    name: str,
    out_dir: Path,
    zip_path: Path,
    extra_train_flags: list[str],
    *,
    tokenizer_from: Path | None,
    epochs: int,
    batch_size: int,
    num_samples: int,
    eval_modes: list[str],
) -> None:
    runs_dir = out_dir / f"{name}_runs"
    train_cmd = [
        py, "-m", "src.models.transformer.train",
        "--output-dir", str(runs_dir),
        "--num-layers", "6",
        "--d-model", "512",
        "--num-heads", "8",
        "--d-ff", "2048",
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--use-rope",
        "--pre-norm",
        "--tie-weights",
        *extra_train_flags,
    ]
    if tokenizer_from is not None:
        train_cmd += ["--tokenizer-path", str(tokenizer_from)]

    _run(train_cmd, f"[{name}] Train 6L Transformer")
    latest = _find_latest_run(runs_dir)
    best_ckpt = out_dir / f"best_{name}.pt"
    shutil.copy2(latest / "best.pt", best_ckpt)
    if (latest / "history.json").exists():
        shutil.copy2(latest / "history.json", out_dir / f"history_{name}.json")
    _zip_results(out_dir, zip_path)

    # Evaluate on Test (Speedup + Quality)
    eval_test_cmd = [
        py, "-m", "src.models.transformer.evaluate",
        "--checkpoint", str(best_ckpt),
        "--split", "test",
        "--modes", *eval_modes,
        "--gamma", "6",
        "--output-json", str(out_dir / f"eval_{name}_test.json"),
    ]
    if num_samples > 0:
        eval_test_cmd += ["--num-samples", str(num_samples)]
    _run(eval_test_cmd, f"[{name}] Evaluate on Test ({', '.join(eval_modes)}, gamma=6)")
    _zip_results(out_dir, zip_path)

    # Error Analysis on Test
    err_cmd = [
        py, "-m", "src.models.transformer.error_analysis",
        "--checkpoint", str(best_ckpt),
        "--split", "test",
        "--bucket", "1",
        "--show-examples", "15",
        "--output-json", str(out_dir / f"error_{name}_test.json"),
    ]
    if num_samples > 0:
        err_cmd += ["--num-samples", str(num_samples)]
    _run(err_cmd, f"[{name}] Error Analysis on Test")
    _zip_results(out_dir, zip_path)

    # Evaluate on Validation (Seen domains)
    eval_val_cmd = [
        py, "-m", "src.models.transformer.evaluate",
        "--checkpoint", str(best_ckpt),
        "--split", "validation",
        "--modes", "greedy_cached",
        "--output-json", str(out_dir / f"eval_{name}_val.json"),
    ]
    if num_samples > 0:
        eval_val_cmd += ["--num-samples", str(num_samples)]
    _run(eval_val_cmd, f"[{name}] Evaluate on Validation (Seen domains)")
    _zip_results(out_dir, zip_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Regularization & Copy Mechanism ablation on Kaggle.")
    parser.add_argument(
        "--tokenizer-from", type=Path, default=None,
        help="Optional best_improved.pt path to reuse exact same vocabulary.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/kaggle_copy_results"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-samples", type=int, default=0, help="0 = full split (1779 test).")
    parser.add_argument("--skip-reg", action="store_true", help="Skip Exp A (regularization only).")
    parser.add_argument("--skip-copy", action="store_true", help="Skip Exp B (Copy Mechanism).")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir.parent / "kaggle_copy_results.zip"
    py = sys.executable

    tokenizer_from = args.tokenizer_from.resolve() if args.tokenizer_from is not None else None
    if tokenizer_from is not None and not tokenizer_from.exists():
        raise FileNotFoundError(f"Tokenizer source not found: {tokenizer_from}")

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

    # Exp B FIRST (Copy Mechanism is the headline architectural upgrade!)
    if not args.skip_copy:
        _run_experiment(
            py, "copy_reg", out_dir, zip_path,
            extra_train_flags=["--use-copy", "--dropout", "0.25", "--weight-decay", "0.05"],
            tokenizer_from=tokenizer_from,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_samples=args.num_samples,
            eval_modes=["greedy_cached", "pld_v2"],
        )

    # Exp A: Regularization only (dropout=0.3, weight_decay=0.05)
    if not args.skip_reg:
        _run_experiment(
            py, "strong_reg", out_dir, zip_path,
            extra_train_flags=["--dropout", "0.3", "--weight-decay", "0.05"],
            tokenizer_from=tokenizer_from,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_samples=args.num_samples,
            eval_modes=["greedy_cached", "pld_v2"],
        )

    print(f"\nALL DONE! Download your results from: {zip_path}", flush=True)


if __name__ == "__main__":
    main()
