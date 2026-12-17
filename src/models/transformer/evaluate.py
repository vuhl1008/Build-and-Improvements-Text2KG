"""Evaluate a Text2KGTransformer checkpoint on WebNLG metrics and 3 decoding modes.

Usage on Kaggle / Colab / local machine:
    python -m src.models.transformer.evaluate --checkpoint data/transformer/runs/run-xxxx/best.pt
    python -m src.models.transformer.evaluate --checkpoint best.pt --num-samples 200 --gamma 4
    python -m src.models.transformer.evaluate --self-test
"""

import argparse
from dataclasses import fields
import json
import random
import re
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.models.transformer.config import TrainConfig
from src.models.transformer.dataset import Text2KGDataset, load_examples
from src.models.transformer.decoding import (
    DecodeStats,
    NgramStore,
    build_ngram_datastore,
    greedy_decode_cached,
    greedy_decode_uncached,
    speculative_decode_draft_model,
    speculative_decode_pld,
)
from src.models.transformer.model import Text2KGTransformer

Triple = tuple[str, str, str]
# Consume quoted WebNLG literals and character references before matching separators.
_GRAPH_PUNCTUATION = re.compile(r'"(?:\\.|[^"\\])*"|&(?:[A-Za-z][A-Za-z0-9]*|#\d+|#[xX][0-9a-fA-F]+);|;')


def parse_triples(text: str) -> tuple[set[Triple], bool]:
    """Parse 'S | P | O ; S2 | P2 | O2' into a deduplicated set of triples and a parse-error flag."""
    cleaned = text.strip()
    if not cleaned:
        return set(), True

    triples: set[Triple] = set()
    has_error = False
    boundaries = [m.start() for m in _GRAPH_PUNCTUATION.finditer(cleaned) if m.group() == ";"]
    segments = [cleaned[left + 1:right].strip()
                for left, right in zip([-1, *boundaries], [*boundaries, len(cleaned)])]
    for seg in segments:
        if not seg:
            has_error = True
            continue
        parts = [part.strip() for part in seg.split("|")]
        if len(parts) != 3 or any(not part for part in parts):
            has_error = True
            continue
        triples.add((parts[0], parts[1], parts[2]))

    if not triples:
        has_error = True
    return triples, has_error


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def _summarize_bucket(pred_sets: list[set[Triple]], ref_sets: list[set[Triple]], parse_errors: list[bool]) -> dict:
    n = len(ref_sets)
    if n == 0:
        return {
            "count": 0,
            "micro_precision": 0.0,
            "micro_recall": 0.0,
            "micro_f1": 0.0,
            "macro_f1": 0.0,
            "exact_set_accuracy": 0.0,
            "unparseable_rate": 0.0,
        }

    total_tp = 0
    total_pred = 0
    total_ref = 0
    macro_f1_sum = 0.0
    exact_matches = 0

    for pred, ref in zip(pred_sets, ref_sets):
        tp = len(pred & ref)
        total_tp += tp
        total_pred += len(pred)
        total_ref += len(ref)

        if not pred and not ref:
            macro_f1_sum += 1.0
        else:
            macro_f1_sum += _safe_div(2.0 * tp, len(pred) + len(ref))
        if pred == ref:
            exact_matches += 1

    micro_p = _safe_div(total_tp, total_pred)
    micro_r = _safe_div(total_tp, total_ref)
    micro_f1 = _safe_div(2.0 * micro_p * micro_r, micro_p + micro_r)

    return {
        "count": n,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1_sum / n,
        "exact_set_accuracy": exact_matches / n,
        "unparseable_rate": sum(parse_errors) / n,
    }


def compute_kg_metrics(predictions: list[str], references: list[str], *, domains: list[str] | None = None) -> dict:
    """Compute FULL-TRIPLE Micro P/R/F1, Macro F1, Exact-set Accuracy, parse error, and 1/2/>=3 buckets."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    if domains is not None and len(domains) != len(references):
        raise ValueError("domains and references must have the same length")

    pred_sets: list[set[Triple]] = []
    ref_sets: list[set[Triple]] = []
    parse_errors: list[bool] = []

    buckets: dict[str, tuple[list[set[Triple]], list[set[Triple]], list[bool]]] = {
        "1": ([], [], []),
        "2": ([], [], []),
        ">=3": ([], [], []),
    }

    domain_buckets = {}
    for i, (pred_text, ref_text) in enumerate(zip(predictions, references)):
        pred_set, err = parse_triples(pred_text)
        ref_set, _ = parse_triples(ref_text)
        pred_sets.append(pred_set)
        ref_sets.append(ref_set)
        parse_errors.append(err)

        ref_count = len(ref_set)
        key = "1" if ref_count <= 1 else ("2" if ref_count == 2 else ">=3")
        buckets[key][0].append(pred_set)
        buckets[key][1].append(ref_set)
        buckets[key][2].append(err)
        if domains is not None:
            preds, refs, errors = domain_buckets.setdefault(domains[i], ([], [], []))
            preds.append(pred_set)
            refs.append(ref_set)
            errors.append(err)

    scores = {
        "overall": _summarize_bucket(pred_sets, ref_sets, parse_errors),
        "by_triple_count": {
            key: _summarize_bucket(p_list, r_list, e_list)
            for key, (p_list, r_list, e_list) in buckets.items()
        },
    }
    if domains is not None:
        scores["by_domain"] = {name: _summarize_bucket(*bucket) for name, bucket in sorted(domain_buckets.items())}
    return scores


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[Text2KGTransformer, Tokenizer, TrainConfig]:
    """Load model weights, config, and tokenizer from a best.pt checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    valid_names = {f.name for f in fields(TrainConfig)}
    raw_cfg = {k: v for k, v in ckpt["config"].items() if k in valid_names}
    for path_field in ("raw_dir", "output_dir", "tokenizer_path"):
        if path_field in raw_cfg and raw_cfg[path_field] is not None:
            raw_cfg[path_field] = Path(raw_cfg[path_field])
    config = TrainConfig(**raw_cfg)

    tokenizer = Tokenizer.from_str(ckpt["tokenizer_json"])
    tokenizer.encode_special_tokens = True

    model = Text2KGTransformer(config, ckpt["vocab_size"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, tokenizer, config


def _decode_one(
    mode: str,
    model: Text2KGTransformer,
    src: torch.Tensor,
    max_len: int,
    gamma: int,
    max_ngram: int,
    *,
    extra_source_ids: list[int] | None = None,
    ngram_store: NgramStore | None = None,
    draft_model: Text2KGTransformer | None = None,
) -> tuple[list[int], DecodeStats]:
    if mode == "greedy":
        return greedy_decode_uncached(model, src, max_len)
    if mode == "greedy_cached":
        return greedy_decode_cached(model, src, max_len)
    if mode == "pld":
        return speculative_decode_pld(model, src, max_len, gamma=gamma, max_ngram=max_ngram)
    if mode == "pld_v2":
        return speculative_decode_pld(
            model, src, max_len, gamma=gamma, max_ngram=max_ngram,
            extra_source_ids=extra_source_ids, ngram_store=ngram_store,
            adaptive_gamma=True,
        )
    if mode == "draft_model":
        if draft_model is None:
            raise ValueError("Mode 'draft_model' requires --draft-checkpoint")
        return speculative_decode_draft_model(model, draft_model, src, max_len, gamma=gamma)
    raise ValueError(f"Unknown decoding mode: {mode}")


def benchmark_modes(
    model: Text2KGTransformer,
    dataset: Text2KGDataset,
    tokenizer: Tokenizer,
    indices: list[int],
    modes: list[str],
    device: torch.device,
    *,
    max_len: int,
    gamma: int = 4,
    max_ngram: int = 4,
    warmup_samples: int = 3,
    ngram_store: NgramStore | None = None,
    draft_model: Text2KGTransformer | None = None,
) -> dict:
    """Run all requested decoding modes on the same indices and compare quality + latency."""
    def _extra_ids(idx: int) -> list[int]:
        underscored = dataset.examples[idx]["input"].replace(" ", "_")
        return tokenizer.encode(underscored).ids

    # GPU / JIT warmup before timing.
    warmup_indices = indices[: min(warmup_samples, len(indices))]
    for mode in modes:
        for idx in warmup_indices:
            src = dataset[idx]["src"].to(device)
            extra = _extra_ids(idx) if mode == "pld_v2" else None
            _decode_one(
                mode, model, src, max_len, gamma, max_ngram,
                extra_source_ids=extra, ngram_store=ngram_store, draft_model=draft_model,
            )

    references = [dataset.examples[idx]["target"] for idx in indices]
    mode_results: dict[str, dict] = {}
    reference_token_outputs: list[list[int]] | None = None
    baseline_total_ms: float | None = None

    for mode in modes:
        token_outputs: list[list[int]] = []
        predictions: list[str] = []
        total_ms = 0.0
        total_tokens = 0
        total_passes = 0
        total_proposed = 0
        total_accepted = 0

        for idx in indices:
            src = dataset[idx]["src"].to(device)
            extra = _extra_ids(idx) if mode == "pld_v2" else None
            out_ids, stats = _decode_one(
                mode, model, src, max_len, gamma, max_ngram,
                extra_source_ids=extra, ngram_store=ngram_store, draft_model=draft_model,
            )
            token_outputs.append(out_ids)
            predictions.append(tokenizer.decode(out_ids, skip_special_tokens=False))
            total_ms += stats.elapsed_ms
            total_tokens += stats.tokens_generated
            total_passes += stats.target_passes
            total_proposed += stats.draft_tokens_proposed
            total_accepted += stats.draft_tokens_accepted

        if reference_token_outputs is None:
            reference_token_outputs = token_outputs
            baseline_total_ms = total_ms

        exact_vs_first = sum(a == b for a, b in zip(token_outputs, reference_token_outputs)) / max(len(indices), 1)
        kg_metrics = compute_kg_metrics(predictions, references)
        efficiency = {
            "num_samples": len(indices),
            "total_time_s": total_ms / 1000.0,
            "latency_ms_per_sample": _safe_div(total_ms, len(indices)),
            "tokens_per_second": _safe_div(total_tokens, total_ms / 1000.0),
            "speedup_vs_first_mode": _safe_div(baseline_total_ms or total_ms, total_ms),
            "total_tokens": total_tokens,
            "total_target_passes": total_passes,
            "mean_tokens_per_pass": _safe_div(total_tokens, total_passes),
            "draft_tokens_proposed": total_proposed,
            "draft_tokens_accepted": total_accepted,
            "acceptance_rate": _safe_div(total_accepted, total_proposed),
            "exact_token_match_vs_first_mode": exact_vs_first,
        }
        mode_results[mode] = {
            "quality": kg_metrics,
            "efficiency": efficiency,
        }

    return mode_results


def print_summary(results: dict, device: torch.device, use_rope: bool, use_copy: bool = False) -> None:
    print(f"\n=== Evaluation Summary (device={device}, use_rope={use_rope}, use_copy={use_copy}) ===")
    header = (
        f"{'Mode':<15} {'Micro-F1':>9} {'Macro-F1':>9} {'ExactSet':>9} {'ParseErr':>9} "
        f"{'ms/sample':>10} {'tok/s':>8} {'Speedup':>8} {'Tok/Pass':>9} {'Alpha':>7} {'Lossless':>9}"
    )
    print(header)
    print("-" * len(header))
    for mode, data in results.items():
        q = data["quality"]["overall"]
        e = data["efficiency"]
        print(
            f"{mode:<15} "
            f"{q['micro_f1']*100:>8.2f}% {q['macro_f1']*100:>8.2f}% "
            f"{q['exact_set_accuracy']*100:>8.2f}% {q['unparseable_rate']*100:>8.2f}% "
            f"{e['latency_ms_per_sample']:>10.2f} {e['tokens_per_second']:>8.1f} "
            f"{e['speedup_vs_first_mode']:>7.2f}x {e['mean_tokens_per_pass']:>9.2f} "
            f"{e['acceptance_rate']*100:>6.1f}% {e['exact_token_match_vs_first_mode']*100:>8.1f}%"
        )

    first_mode = next(iter(results))
    buckets = results[first_mode]["quality"]["by_triple_count"]
    print(f"\n=== Breakdown by Triple Count ({first_mode}) ===")
    print(f"{'Triples':<10} {'Count':>7} {'Micro-P':>9} {'Micro-R':>9} {'Micro-F1':>9} {'Macro-F1':>9} {'ExactSet':>9}")
    for key in ("1", "2", ">=3"):
        b = buckets[key]
        print(
            f"{key:<10} {b['count']:>7d} "
            f"{b['micro_precision']*100:>8.2f}% {b['micro_recall']*100:>8.2f}% "
            f"{b['micro_f1']*100:>8.2f}% {b['macro_f1']*100:>8.2f}% {b['exact_set_accuracy']*100:>8.2f}%"
        )


def _run_self_test() -> None:
    # 1. Verify triple parser and WebNLG metrics (order-invariant, deduplicated, parse error).
    refs = [
        'Aarhus | leader | Jacob_Bundsgaard',
        'Nie_Haisheng | birthDate | 1964-10-13 ; Nie_Haisheng | occupation | Fighter_pilot',
        'A | r1 | B ; A | r2 | C ; A | r3 | D',
    ]
    preds = [
        # Duplicate triple should only count once -> exact match!
        'Aarhus | leader | Jacob_Bundsgaard ; Aarhus | leader | Jacob_Bundsgaard',
        # Reversed order -> exact match!
        'Nie_Haisheng | occupation | Fighter_pilot ; Nie_Haisheng | birthDate | 1964-10-13',
        # 1 valid match, 1 wrong, 1 malformed segment -> parse error flagged!
        'A | r1 | B ; A | r2 | WRONG ; bad_segment_without_pipes',
    ]
    metrics = compute_kg_metrics(preds, refs)
    overall = metrics["overall"]
    assert overall["exact_set_accuracy"] == 2 / 3
    assert overall["unparseable_rate"] == 1 / 3
    assert abs(overall["micro_precision"] - 4 / 5) < 1e-9
    assert abs(overall["micro_recall"] - 4 / 6) < 1e-9
    assert metrics["by_triple_count"]["1"]["exact_set_accuracy"] == 1.0
    assert metrics["by_triple_count"]["2"]["exact_set_accuracy"] == 1.0
    assert metrics["by_triple_count"][">=3"]["count"] == 1
    literal_graph = 'A | name | "ST; HE4" ; B | offset | &minus;7'
    literals, error = parse_triples(literal_graph)
    assert not error and literals == {("A", "name", '"ST; HE4"'), ("B", "offset", "&minus;7")}
    grouped = compute_kg_metrics([literal_graph, ""], [literal_graph, refs[0]], domains=["City", "Airport"])
    assert grouped["by_domain"]["City"]["exact_set_accuracy"] == 1
    assert grouped["by_domain"]["Airport"]["unparseable_rate"] == 1
    print("Self-test PASSED: parse_triples and compute_kg_metrics verified.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Text2KGTransformer across decoding modes.")
    parser.add_argument("--checkpoint", type=Path, help="Path to best.pt checkpoint.")
    parser.add_argument(
        "--draft-checkpoint", type=Path, default=None,
        help="Path to small draft model .pt checkpoint (required for mode 'draft_model').",
    )
    parser.add_argument("--raw-dir", type=Path, default=None, help="Override raw WebNLG directory.")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument(
        "--modes", nargs="+", default=["greedy", "greedy_cached", "pld", "pld_v2"],
        choices=("greedy", "greedy_cached", "pld", "pld_v2", "draft_model"),
    )
    parser.add_argument("--num-samples", type=int, default=0, help="0 evaluates the full split.")
    parser.add_argument("--gamma", type=int, default=4, help="Max draft tokens per PLD step.")
    parser.add_argument("--max-ngram", type=int, default=4, help="Max suffix n-gram for PLD.")
    parser.add_argument("--max-gen-len", type=int, default=128, help="Max generated target tokens.")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup samples before timing.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save JSON report.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in metric unit tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        _run_self_test()
        return
    if args.checkpoint is None:
        raise ValueError("--checkpoint is required unless --self-test is passed")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, config = load_checkpoint(args.checkpoint, device)

    raw_dir = args.raw_dir if args.raw_dir is not None else config.raw_dir
    examples = load_examples(raw_dir)
    dataset = Text2KGDataset(examples[args.split], tokenizer, config.max_len)

    ngram_store: NgramStore | None = None
    if "pld_v2" in args.modes:
        train_target_seqs = [tokenizer.encode(row["target"]).ids for row in examples["train"]]
        ngram_store = build_ngram_datastore(
            train_target_seqs, max_n=min(3, args.max_ngram), continuation_len=args.gamma,
        )

    draft_model: Text2KGTransformer | None = None
    if "draft_model" in args.modes:
        if args.draft_checkpoint is None:
            raise ValueError("--draft-checkpoint is required when 'draft_model' is in --modes")
        draft_model, draft_tokenizer, _ = load_checkpoint(args.draft_checkpoint, device)
        if draft_tokenizer.get_vocab() != tokenizer.get_vocab():
            raise ValueError("Draft model and target model must share the exact same tokenizer/vocabulary")

    total = len(dataset)
    if args.num_samples > 0 and args.num_samples < total:
        indices = random.Random(args.seed).sample(range(total), args.num_samples)
    else:
        indices = list(range(total))

    max_gen_len = min(args.max_gen_len, config.max_len)
    results = benchmark_modes(
        model, dataset, tokenizer, indices, args.modes, device,
        max_len=max_gen_len, gamma=args.gamma, max_ngram=args.max_ngram,
        warmup_samples=args.warmup, ngram_store=ngram_store, draft_model=draft_model,
    )
    print_summary(results, device, config.use_rope, config.use_copy)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps({
                "device": str(device),
                "use_rope": config.use_rope,
                "use_copy": config.use_copy,
                "results": results,
            }, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
