"""Train Transformer-base and keep the checkpoint with the lowest validation loss."""

import argparse
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from src.models.transformer.config import PROJECT_ROOT
from src.models.transformer.dataset import Text2KGDataset, collate_batch, train_tokenizer
from src.models.transformer.normal_transformer.data import hardware, lengths, load_split, save_json
from src.models.transformer.normal_transformer.model import TransformerBase
from src.models.transformer.train import run_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw")
    parser.add_argument("--run-dir", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", type=int, help="Use only the first N rows for a smoke test")
    parser.add_argument("--limit-validation", type=int)
    args = parser.parse_args()
    if any(n is not None and n <= 0 for n in (
        args.epochs, args.batch_size, args.max_len, args.lr, args.limit_train, args.limit_validation,
    )):
        parser.error("Epochs, batch size, length, learning rate and optional limits must be positive.")

    start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = load_split(args.raw_dir, "train", args.limit_train)
    tokenizer = train_tokenizer(rows, args.vocab_size)
    train = Text2KGDataset(rows, tokenizer, args.max_len)
    valid = Text2KGDataset(load_split(args.raw_dir, "validation", args.limit_validation), tokenizer, args.max_len)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch,
                              generator=torch.Generator().manual_seed(args.seed))
    valid_loader = DataLoader(valid, batch_size=args.batch_size, collate_fn=collate_batch)
    vocab_size = tokenizer.get_vocab_size()
    model = TransformerBase(vocab_size, args.max_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    tokenizer.save(str(args.run_dir / "tokenizer.json"))
    config = {
        **vars(args), "run_dir": str(args.run_dir), "raw_dir": str(args.raw_dir.resolve()),
        "actual_vocab_size": vocab_size, "encoder_layers": 6, "decoder_layers": 6,
        "d_model": 512, "heads": 8, "d_ff": 2048, "dropout": 0.1,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    report = {
        "config": config, "hardware": hardware(device), "train": lengths(train),
        "validation": lengths(valid), "epochs": [], "loss": "mean cross-entropy per non-PAD target token",
    }
    print(f"Device={device}, train={len(train)}, validation={len(valid)}, parameters={config['parameters']:,}", flush=True)
    best_loss = math.inf
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss = run_epoch(model, train_loader, device, optimizer)
        valid_loss = run_epoch(model, valid_loader, device)
        if not all(map(math.isfinite, (train_loss, valid_loss))):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
        if valid_loss < best_loss:
            best_loss = valid_loss
            pending = args.run_dir / "best.tmp"
            torch.save({
                "config": config, "model": model.state_dict(), "tokenizer": tokenizer.to_str(),
                "epoch": epoch, "validation_loss": valid_loss,
            }, pending)
            pending.replace(args.run_dir / "best.pt")
            report.update(best_epoch=epoch, best_validation_loss=valid_loss)
        report["epochs"].append({
            "epoch": epoch, "train_loss": train_loss, "validation_loss": valid_loss,
            "seconds": time.perf_counter() - epoch_start,
        })
        report["elapsed_seconds"] = time.perf_counter() - start
        save_json(args.run_dir / "training.json", report)
        print(f"Epoch {epoch}/{args.epochs} train={train_loss:.4f} validation={valid_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
