"""Evaluate a trained checkpoint on held-out WebNLG documents."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from src.models.transformer.config import BOS_ID, EOS_ID, PAD_ID
from src.models.transformer.dataset import Text2KGDataset, collate_batch
from src.models.transformer.evaluate import compute_kg_metrics
from src.models.transformer.normal_transformer.data import hardware, lengths, load_split, save_json
from src.models.transformer.normal_transformer.model import TransformerBase
from src.models.transformer.train import run_epoch


@torch.inference_mode()
def generate(model, src, max_new_tokens, beam_size):
    """Batched greedy (width 1) or beam search by cumulative log probability."""
    batch = src.size(0)
    device = src.device
    src_mask = src.eq(PAD_ID)
    memory = model.encode(src, src_mask).repeat_interleave(beam_size, dim=0)
    src_mask = src_mask.repeat_interleave(beam_size, dim=0)
    seq = src.new_full((batch * beam_size, 1), BOS_ID)
    scores = memory.new_full((batch, beam_size), -torch.inf)
    scores[:, 0] = 0.0
    batch_offsets = torch.arange(batch, device=device).unsqueeze(1) * beam_size
    cache = None
    for step in range(max_new_tokens):
        hidden, cache = model.decode(
            seq[:, -1:], memory, src_mask, past_kvs=cache, use_cache=True, offset=step,
        )
        log_probs = model.project(hidden[:, -1]).log_softmax(-1)
        log_probs[:, [PAD_ID, BOS_ID]] = -torch.inf
        # A completed hypothesis can only extend with EOS, at zero additional cost.
        done = seq[:, -1].eq(EOS_ID)
        log_probs[done] = -torch.inf
        log_probs[done, EOS_ID] = 0.0
        vocab = log_probs.size(-1)
        candidates = scores.unsqueeze(-1) + log_probs.view(batch, beam_size, vocab)
        scores, choices = candidates.flatten(1).topk(beam_size, dim=1)
        parents = (batch_offsets + choices // vocab).flatten()
        seq = torch.cat((seq.index_select(0, parents), (choices % vocab).reshape(-1, 1)), dim=1)
        if seq[:, -1].eq(EOS_ID).all():
            break
        if beam_size > 1:
            # Children may share a parent. Gather both self- and cross-attention K/V.
            cache = [
                tuple(tuple(t.index_select(0, parents) for t in pair) for pair in layer)
                for layer in cache
            ]
    best = seq[::beam_size, 1:].tolist()
    return [ids[:ids.index(EOS_ID)] if EOS_ID in ids else ids for ids in best]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, help="Override data path stored at train time")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--beam-size", type=int, default=1, help="1 for greedy, >1 for beam search")
    parser.add_argument("--max-new-tokens", type=int, help="Default: checkpoint positional limit")
    parser.add_argument("--limit", type=int, help="Only evaluate the first N rows for a smoke test")
    args = parser.parse_args()
    start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = state["config"]
    max_new = cfg["max_len"] if args.max_new_tokens is None else args.max_new_tokens
    if not 0 < max_new <= cfg["max_len"] or not 0 < args.beam_size <= cfg["actual_vocab_size"] - 2:
        parser.error("Invalid generation length or beam size for this checkpoint")
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and optional limit must be positive")
    tokenizer = Tokenizer.from_str(state["tokenizer"])
    model = TransformerBase(cfg["actual_vocab_size"], cfg["max_len"]).to(device)
    model.load_state_dict(state.pop("model"))
    model.eval()
    rows = load_split(args.raw_dir or cfg["raw_dir"], args.split, args.limit)
    dataset = Text2KGDataset(rows, tokenizer, cfg["max_len"])
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_batch)
    loss = run_epoch(model, loader, device)
    mode = "greedy" if args.beam_size == 1 else f"beam{args.beam_size}"
    tag = f"{args.split}-{mode}-max{max_new}" + (f"-first{args.limit}" if args.limit else "")
    predictions = []
    decode_start = time.perf_counter()
    for batch in loader:
        outputs = generate(model, batch["src"].to(device), max_new, args.beam_size)
        for ids in outputs:
            row = rows[len(predictions)]
            predictions.append({
                "id": row["id"], "domain": row["domain"], "source": row["input"],
                "reference": row["target"], "prediction": tokenizer.decode(ids, skip_special_tokens=False),
            })
    decode_seconds = time.perf_counter() - decode_start
    report = {
        "checkpoint": str(args.checkpoint), "epoch": state["epoch"], "validation_loss": state["validation_loss"],
        "training_config": cfg, "split": args.split, "limit": args.limit, "batch_size": args.batch_size,
        "decoding": mode, "beam_size": args.beam_size, "max_new_tokens": max_new,
        "lengths": lengths(dataset), "loss": loss,
        "metrics": compute_kg_metrics(
            [row["prediction"] for row in predictions], [row["reference"] for row in predictions],
            domains=[row["domain"] for row in predictions],
        ),
        "hardware": hardware(device), "decode_seconds": decode_seconds,
    }
    directory = args.checkpoint.parent
    with (directory / f"{tag}-predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report["elapsed_seconds"] = time.perf_counter() - start
    save_json(directory / f"{tag}.json", report)
    print(json.dumps(report["metrics"]["overall"], indent=2))
    print(f"Loss={loss:.4f}, report={directory / (tag + '.json')}")


if __name__ == "__main__":
    main()
