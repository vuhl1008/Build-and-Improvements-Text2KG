"""Fast decoding utilities: KV-cached greedy decoding and Prompt Lookup Speculative Decoding."""

from dataclasses import dataclass
import time

import torch
from torch import Tensor

from src.models.transformer.config import BOS_ID, EOS_ID, PAD_ID
from src.models.transformer.model import Text2KGTransformer

PastKVs = list[tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]]


@dataclass
class DecodeStats:
    """Efficiency metrics for comparing autoregressive vs. speculative decoding."""

    tokens_generated: int = 0
    target_passes: int = 0
    draft_tokens_proposed: int = 0
    draft_tokens_accepted: int = 0
    elapsed_ms: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        if self.draft_tokens_proposed == 0:
            return 0.0
        return self.draft_tokens_accepted / self.draft_tokens_proposed

    @property
    def mean_tokens_per_pass(self) -> float:
        if self.target_passes == 0:
            return 0.0
        return self.tokens_generated / self.target_passes

    @property
    def tokens_per_second(self) -> float:
        if self.elapsed_ms <= 0:
            return 0.0
        return self.tokens_generated / (self.elapsed_ms / 1000.0)


def truncate_past_kvs(past_kvs: PastKVs, valid_len: int) -> PastKVs:
    """Rollback self-attention KV cache to valid_len tokens while keeping cross-attention cache."""
    truncated: PastKVs = []
    for (self_k, self_v), cross_kv in past_kvs:
        truncated.append(((self_k[:, :, :valid_len, :], self_v[:, :, :valid_len, :]), cross_kv))
    return truncated

# Đo thời gian trên cpu chính xác
def _sync_device(device: torch.device) -> None:
    """Wait for queued CUDA kernels to finish so wall-clock latency is accurate on GPU."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _greedy_next_ids(model: Text2KGTransformer, hidden: Tensor) -> Tensor:
    logits = model.project(hidden)
    logits[..., [BOS_ID, PAD_ID]] = -torch.inf
    return logits.argmax(dim=-1)


@torch.inference_mode()
def greedy_decode_uncached(
    model: Text2KGTransformer, src: Tensor, max_len: int,
) -> tuple[list[int], DecodeStats]:
    """Baseline autoregressive greedy decoding without KV cache (recomputes prefix every step)."""
    model.eval()
    _sync_device(src.device)
    start = time.perf_counter()

    src_batch = src.unsqueeze(0)
    src_padding_mask = src_batch.eq(PAD_ID)
    memory = model.encode(src_batch, src_padding_mask)

    tgt = src_batch.new_full((1, 1), BOS_ID)
    causal_mask = torch.ones(max_len, max_len, dtype=torch.bool, device=src.device).triu(1)
    passes = 0

    for _ in range(max_len):
        length = tgt.size(1)
        hidden = model.decode(
            tgt, memory, src_padding_mask=src_padding_mask,
            tgt_padding_mask=tgt.eq(PAD_ID), causal_mask=causal_mask[:length, :length],
        )
        passes += 1
        next_id = _greedy_next_ids(model, hidden[:, -1:])
        if next_id.item() == EOS_ID:
            break
        tgt = torch.cat((tgt, next_id), dim=1)

    _sync_device(src.device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    generated = tgt[0, 1:].tolist()
    stats = DecodeStats(
        tokens_generated=len(generated),
        target_passes=passes,
        elapsed_ms=elapsed_ms,
    )
    return generated, stats


@torch.inference_mode()
def greedy_decode_cached(
    model: Text2KGTransformer, src: Tensor, max_len: int,
) -> tuple[list[int], DecodeStats]:
    """Autoregressive greedy decoding using self-attention and cross-attention KV caches."""
    model.eval()
    _sync_device(src.device)
    start = time.perf_counter()

    src_batch = src.unsqueeze(0)
    src_padding_mask = src_batch.eq(PAD_ID)
    memory = model.encode(src_batch, src_padding_mask)

    past_kvs: PastKVs | None = None
    next_token = src_batch.new_full((1, 1), BOS_ID)
    generated: list[int] = []
    passes = 0

    for step in range(max_len):
        hidden, past_kvs = model.decode(
            next_token, memory, src_padding_mask=src_padding_mask,
            past_kvs=past_kvs, use_cache=True, offset=step,
        )
        passes += 1
        next_id = _greedy_next_ids(model, hidden[:, -1:])
        token = next_id.item()
        if token == EOS_ID:
            break
        generated.append(token)
        next_token = next_id

    _sync_device(src.device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    stats = DecodeStats(
        tokens_generated=len(generated),
        target_passes=passes,
        elapsed_ms=elapsed_ms,
    )
    return generated, stats


def prompt_lookup_draft(
    source_ids: list[int],
    generated_ids: list[int],
    gamma: int,
    *,
    max_ngram: int = 4,
    min_ngram: int = 1,
) -> list[int]:
    """Training-free Prompt Lookup Decoding (PLD) drafter.

    Matches the longest recent suffix of generated_ids inside source_ids (and earlier
    generated_ids) to propose up to gamma continuation tokens for parallel verification.
    """
    if gamma <= 0 or len(generated_ids) < min_ngram:
        return []

    # Search source text first (entities are often copied verbatim in WebNLG),
    # then earlier generated output (repeated triple templates / entities).
    search_pools = (source_ids, generated_ids[:-1])
    upper_n = min(max_ngram, len(generated_ids))

    for n in range(upper_n, min_ngram - 1, -1):
        suffix = generated_ids[-n:]
        for pool in search_pools:
            limit = len(pool) - n
            if limit <= 0:
                continue
            for i in range(limit - 1, -1, -1):
                if pool[i : i + n] == suffix:
                    cand = pool[i + n : i + n + gamma]
                    # Filter out special tokens that cannot be valid content continuations.
                    cand = [tok for tok in cand if tok not in (PAD_ID, BOS_ID, EOS_ID)]
                    if cand:
                        return cand
    return []


@torch.inference_mode()
def speculative_decode_pld(
    model: Text2KGTransformer,
    src: Tensor,
    max_len: int,
    *,
    gamma: int = 4,
    max_ngram: int = 4,
    min_ngram: int = 1,
) -> tuple[list[int], DecodeStats]:
    """Lossless greedy Speculative Decoding using Prompt Lookup Drafting + KV-cache rollback.

    Produces the exact same token sequence as greedy_decode / greedy_decode_cached.
    """
    model.eval()
    _sync_device(src.device)
    start = time.perf_counter()

    src_batch = src.unsqueeze(0)
    src_padding_mask = src_batch.eq(PAD_ID)
    memory = model.encode(src_batch, src_padding_mask)

    source_content = [tok for tok in src.tolist() if tok not in (PAD_ID, BOS_ID, EOS_ID)]
    generated: list[int] = [BOS_ID]  # generated[1:] holds confirmed content tokens
    past_kvs: PastKVs | None = None

    passes = 0
    proposed = 0
    accepted = 0

    while len(generated) - 1 < max_len:
        # Invariant: past_kvs holds keys/values for generated[:-1] (length = past_len).
        # generated[-1] is the last c onfirmed token not yet fed into the decoder.
        past_len = len(generated) - 1
        remaining_slots = max_len - past_len  # >= 1
        max_draft = min(gamma, remaining_slots - 1)

        draft = prompt_lookup_draft(
            source_content, generated[1:], max_draft,
            max_ngram=max_ngram, min_ngram=min_ngram,
        )
        k = len(draft)
        proposed += k

        chunk = torch.tensor([[generated[-1], *draft]], dtype=src.dtype, device=src.device)
        hidden, past_kvs = model.decode(
            chunk, memory, src_padding_mask=src_padding_mask,
            past_kvs=past_kvs, use_cache=True, offset=past_len,
        )
        passes += 1

        # target_preds[0, j] is target's prediction after seeing chunk[0, j].
        target_preds = _greedy_next_ids(model, hidden)[0].tolist()

        mismatch_idx: int | None = None
        for j in range(k):
            if target_preds[j] != draft[j]:
                mismatch_idx = j
                break

        if mismatch_idx is not None:
            # Accept draft[:mismatch_idx] plus target's correction token.
            accepted += mismatch_idx
            generated.extend(draft[:mismatch_idx])
            correction = target_preds[mismatch_idx]
            if correction == EOS_ID:
                break
            generated.append(correction)
            # Rollback KV cache to keep generated[:-1] (length = past_len + 1 + mismatch_idx).
            past_kvs = truncate_past_kvs(past_kvs, past_len + 1 + mismatch_idx)
        else:
            # All k draft tokens matched! Also take the bonus token from position k.
            accepted += k
            generated.extend(draft)
            bonus = target_preds[k]
            if bonus == EOS_ID:
                break
            generated.append(bonus)
            # past_kvs already has length past_len + k + 1 == len(generated) - 1.

    content_ids = generated[1:max_len + 1]
    _sync_device(src.device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    stats = DecodeStats(
        tokens_generated=len(content_ids),
        target_passes=passes,
        draft_tokens_proposed=proposed,
        draft_tokens_accepted=accepted,
        elapsed_ms=elapsed_ms,
    )
    return content_ids, stats


if __name__ == "__main__":
    import sys
    from pathlib import Path

    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    from src.models.transformer.config import TrainConfig
    from src.models.transformer.train import greedy_decode

    torch.manual_seed(0)
    for use_rope in (False, True):
        cfg = TrainConfig(
            vocab_size=512, d_model=128, num_heads=4, d_ff=512, num_layers=2,
            max_len=128, dropout=0.0, use_rope=use_rope,
        )
        model = Text2KGTransformer(cfg, cfg.vocab_size)
        model.eval()

        # Test 1: Full-sequence decode vs. incremental KV-cache decode (exact logits match).
        src_batch = torch.tensor([[BOS_ID, 10, 20, 30, 40, 50, EOS_ID]])
        src_mask = src_batch.eq(PAD_ID)
        tgt_full = torch.tensor([[BOS_ID, 15, 25, 35, 45, 55]])
        memory = model.encode(src_batch, src_mask)
        full_hidden = model.decode(tgt_full, memory, src_padding_mask=src_mask)

        # Decode in chunks of sizes 1, 2, 3 (simulating speculative verification bursts).
        past_kvs = None
        chunks = []
        offset = 0
        for size in (1, 2, 3):
            part = tgt_full[:, offset : offset + size]
            h, past_kvs = model.decode(
                part, memory, src_padding_mask=src_mask,
                past_kvs=past_kvs, use_cache=True, offset=offset,
            )
            chunks.append(h)
            offset += size
        cached_hidden = torch.cat(chunks, dim=1)
        torch.testing.assert_close(cached_hidden, full_hidden, atol=1e-5, rtol=1e-5)

        # Test 2: Exact bit-for-bit token match across all three decoding methods.
        src = torch.tensor([BOS_ID, 12, 34, 56, 78, 90, 12, 34, 56, 78, EOS_ID])
        gen_len = 64

        t0 = time.perf_counter()
        baseline_ids = greedy_decode(model, src, max_len=gen_len)
        baseline_ms = (time.perf_counter() - t0) * 1000.0

        cached_ids, cached_stats = greedy_decode_cached(model, src, max_len=gen_len)
        pld_ids, pld_stats = speculative_decode_pld(model, src, max_len=gen_len, gamma=4)

        assert cached_ids == baseline_ids, f"KV-cache mismatch (use_rope={use_rope})"
        assert pld_ids == baseline_ids, f"PLD speculative mismatch (use_rope={use_rope})"

        label = "RoPE" if use_rope else "Sinusoidal"
        speedup = baseline_ms / max(cached_stats.elapsed_ms, 1e-6)
        print(
            f"[{label}] Exact match PASSED ({len(baseline_ids)} tokens) | "
            f"No-cache: {baseline_ms:.1f} ms | "
            f"KV-cache: {cached_stats.elapsed_ms:.1f} ms ({speedup:.2f}x faster) | "
            f"PLD: {pld_stats.elapsed_ms:.1f} ms "
            f"(passes={pld_stats.target_passes}, proposed={pld_stats.draft_tokens_proposed}, "
            f"accepted={pld_stats.draft_tokens_accepted})"
        )

