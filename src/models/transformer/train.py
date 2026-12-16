"""Train the text-to-KG Transformer directly or with python -m src.models.transformer.train."""

import json
import math
import random
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp

import torch
from tokenizers import Tokenizer
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.models.transformer.config import BOS_ID, EOS_ID, PAD_ID, TrainConfig, config_from_args
from src.models.transformer.dataset import Text2KGDataset, collate_batch, load_examples, train_tokenizer
from src.models.transformer.model import Text2KGTransformer


def _build_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float, min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio * base_lr."""
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if warmup_ratio > 0 else 0

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_epoch(
    model: Text2KGTransformer, loader: DataLoader, device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    label_smoothing: float = 0.0,
    grad_clip: float = 0.0,
    desc: str | None = None,
) -> float:
    """Return mean cross-entropy per non-padding target token."""
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss(
        ignore_index=PAD_ID, reduction="sum",
        label_smoothing=label_smoothing if training else 0.0,
    )
    total_loss = 0.0
    total_tokens = 0
    progress = tqdm(
        loader,
        desc=desc or ("train" if training else "val"),
        leave=False,
        dynamic_ncols=True,
    )
    with torch.set_grad_enabled(training):
        for batch in progress:
            token_count = batch["labels"].ne(PAD_ID).sum().item()
            batch = {key: value.to(device) for key, value in batch.items()}
            if training:
                optimizer.zero_grad(set_to_none=True)
            memory = model.encode(batch["src"], src_padding_mask=batch["src_padding_mask"])
            hidden = model.decode(
                batch["tgt"], memory,
                src_padding_mask=batch["src_padding_mask"],
                tgt_padding_mask=batch["tgt_padding_mask"],
                causal_mask=batch["causal_mask"],
            )
            logits = model.project(hidden, memory=memory, src=batch["src"])
            if model.use_copy:
                nll = F.nll_loss(
                    logits.flatten(0, 1), batch["labels"].flatten(),
                    ignore_index=PAD_ID, reduction="sum",
                )
                if training and label_smoothing > 0.0:
                    non_pad = batch["labels"].ne(PAD_ID)
                    smooth_loss = -logits[non_pad].mean(dim=-1).sum()
                    loss = (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss
                else:
                    loss = nll
            else:
                loss = criterion(logits.flatten(0, 1), batch["labels"].flatten())
            if training:
                (loss / token_count).backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total_loss += loss.item()
            total_tokens += token_count
            postfix = {"loss": f"{total_loss / total_tokens:.4f}"}
            if training:
                postfix["lr"] = f"{optimizer.param_groups[0]['lr']:.2e}"
            progress.set_postfix(postfix)
    if total_tokens == 0:
        raise ValueError("Cannot run an epoch on an empty split")
    return total_loss / total_tokens


def evaluation_indices(num_examples: int, count: int, seed: int) -> list[int]:
    """Choose held-out rows reproducibly, independently of training order."""
    return random.Random(seed).sample(range(num_examples), min(count, num_examples))


@torch.inference_mode()
def greedy_decode(model: Text2KGTransformer, src: Tensor, max_len: int) -> list[int]:
    """Decode a single source on the model's device and return generated content IDs."""
    model.eval()
    src = src.unsqueeze(0)
    src_padding_mask = src.eq(PAD_ID)
    memory = model.encode(src, src_padding_mask)
    tgt = src.new_full((1, 1), BOS_ID)
    causal_mask = torch.ones(max_len, max_len, dtype=torch.bool, device=src.device).triu(1)
    for _ in range(max_len):
        length = tgt.size(1)
        hidden = model.decode(
            tgt, memory, src_padding_mask=src_padding_mask,
            tgt_padding_mask=tgt.eq(PAD_ID), causal_mask=causal_mask[:length, :length],
        )
        logits = model.project(hidden[:, -1:], memory=memory, src=src).squeeze(1)
        logits[:, [BOS_ID, PAD_ID]] = -torch.inf
        next_id = logits.argmax(dim=-1, keepdim=True)
        if next_id.item() == EOS_ID:
            break
        tgt = torch.cat((tgt, next_id), dim=1)
    return tgt[0, 1:].tolist()


def write_evaluation(
    path: Path, model: Text2KGTransformer, dataset: Text2KGDataset,
    tokenizer: Tokenizer, indices: list[int], max_len: int, device: torch.device,
) -> None:
    with path.open("w", encoding="utf-8") as output:
        for index in tqdm(indices, desc="eval", leave=False, dynamic_ncols=True):
            example = dataset.examples[index]
            src = dataset[index]["src"].to(device)
            prediction = tokenizer.decode(greedy_decode(model, src, max_len), skip_special_tokens=False)
            row = {
                "split": "test", "index": index, "source": example["input"],
                "reference": example["target"], "prediction": prediction,
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_shared_tokenizer(path: Path) -> Tokenizer:
    """Load an existing tokenizer from a tokenizer.json file or a saved .pt checkpoint."""
    if path.suffix == ".pt":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        tokenizer = Tokenizer.from_str(ckpt["tokenizer_json"])
    else:
        tokenizer = Tokenizer.from_file(str(path))
    tokenizer.encode_special_tokens = True
    return tokenizer


def train(config: TrainConfig) -> Path:
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    examples = load_examples(config.raw_dir)
    if config.tokenizer_path is not None:
        tokenizer = _load_shared_tokenizer(config.tokenizer_path)
    else:
        tokenizer = train_tokenizer(examples["train"], config.vocab_size)
    datasets = {
        split: Text2KGDataset(rows, tokenizer, config.max_len)
        for split, rows in examples.items()
    }
    train_loader = DataLoader(
        datasets["train"], batch_size=config.batch_size, collate_fn=collate_batch,
        shuffle=True, generator=torch.Generator().manual_seed(config.seed),
    )
    validation_loader = DataLoader(
        datasets["validation"], batch_size=config.batch_size, collate_fn=collate_batch,
    )
    vocab_size = tokenizer.get_vocab_size()
    model = Text2KGTransformer(config, vocab_size).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=config.weight_decay,
    )
    total_steps = len(train_loader) * config.epochs
    scheduler = _build_scheduler(optimizer, total_steps, config.warmup_ratio)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(dir=config.output_dir, prefix="run-"))
    tokenizer.save(str(run_dir / "tokenizer.json"))
    settings = asdict(config)
    settings.update(
        raw_dir=str(config.raw_dir),
        output_dir=str(config.output_dir),
        tokenizer_path=str(config.tokenizer_path) if config.tokenizer_path is not None else None,
    )
    best_loss = math.inf
    checkpoint = run_dir / "best.pt"
    history: list[dict[str, float | int]] = []
    history_path = run_dir / "history.json"
    print(f"Training on {device}, writing to {run_dir}", flush=True)
    for epoch in range(1, config.epochs + 1):
        train_loss = run_epoch(
            model, train_loader, device, optimizer,
            scheduler=scheduler,
            label_smoothing=config.label_smoothing,
            grad_clip=config.grad_clip,
            desc=f"Epoch {epoch}/{config.epochs} [train]",
        )
        validation_loss = run_epoch(
            model, validation_loader, device,
            desc=f"Epoch {epoch}/{config.epochs} [val]",
        )
        current_lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "lr": current_lr,
        })
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(
            f"Epoch {epoch}/{config.epochs}  train_loss={train_loss:.4f}  "
            f"validation_loss={validation_loss:.4f}  lr={current_lr:.2e}", flush=True,
        )
        if not math.isfinite(validation_loss):
            raise FloatingPointError(f"Non-finite validation loss at epoch {epoch}")
        if validation_loss < best_loss:
            best_loss = validation_loss
            pending = checkpoint.with_suffix(".tmp")
            torch.save({
                "model_state_dict": model.state_dict(), "config": settings,
                "vocab_size": vocab_size, "tokenizer_json": tokenizer.to_str(),
                "epoch": epoch, "validation_loss": validation_loss,
            }, pending)
            pending.replace(checkpoint)

    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"])
    indices = evaluation_indices(len(datasets["test"]), config.eval_samples, config.seed)
    write_evaluation(
        run_dir / "evaluation.jsonl", model, datasets["test"], tokenizer, indices, config.max_len, device,
    )
    return run_dir


if __name__ == "__main__":
    train(config_from_args())
