"""Fast decoding utilities: KV-cached greedy decoding and Prompt Lookup Speculative Decoding."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import time

import torch
from torch import Tensor

from src.models.transformer.config import BOS_ID, EOS_ID, PAD_ID
from src.models.transformer.model import Text2KGTransformer

PastKVs = list[tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]]
NgramStore = dict[tuple[int, ...], list[int]]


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


def _greedy_next_ids(
    model: Text2KGTransformer,
    hidden: Tensor,
    *,
    memory: Tensor | None = None,
    src: Tensor | None = None,
) -> Tensor:
    logits = model.project(hidden, memory=memory, src=src)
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
        next_id = _greedy_next_ids(model, hidden[:, -1:], memory=memory, src=src_batch)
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
        next_id = _greedy_next_ids(model, hidden[:, -1:], memory=memory, src=src_batch)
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


def build_ngram_datastore(
    token_sequences: list[list[int]],
    *,
    max_n: int = 3,
    continuation_len: int = 4,
) -> NgramStore:
    """Build a training-free REST-style n-gram lookup table from training target sequences.

    Maps each n-gram prefix tuple to its most frequent valid continuation (up to continuation_len).
    """
    special = {PAD_ID, BOS_ID, EOS_ID}
    counts: dict[tuple[int, ...], Counter[tuple[int, ...]]] = defaultdict(Counter)

    for seq in token_sequences:
        clean = [tok for tok in seq if tok not in special]
        seq_len = len(clean)
        for n in range(1, max_n + 1):
            limit = seq_len - n
            for i in range(limit):
                prefix = tuple(clean[i : i + n])
                cont = tuple(clean[i + n : i + n + continuation_len])
                if cont:
                    counts[prefix][cont] += 1

    return {
        prefix: list(counter.most_common(1)[0][0])
        for prefix, counter in counts.items()
    }


def prompt_lookup_draft(
    source_ids: list[int],
    generated_ids: list[int],
    gamma: int,
    *,
    max_ngram: int = 4,
    min_ngram: int = 1,
    extra_source_ids: list[int] | None = None,
    ngram_store: NgramStore | None = None,
    adaptive_gamma: bool = False,
) -> list[int]:
    """Training-free Prompt Lookup Decoding (PLD) drafter with optional WebNLG enhancements.

    Matches the longest recent suffix of generated_ids inside context pools (repeated generated
    triples, optional underscore-normalized source, raw source), with optional REST-style
    n-gram datastore fallback and adaptive draft length.
    """
    if gamma <= 0 or len(generated_ids) < min_ngram:
        return []

    extra_pools = (extra_source_ids,) if extra_source_ids else ()
    if extra_pools or adaptive_gamma or ngram_store is not None:
        search_pools = (generated_ids[:-1], *extra_pools, source_ids)
    else:
        search_pools = (source_ids, generated_ids[:-1])

    upper_n = min(max_ngram, len(generated_ids))

    for n in range(upper_n, min_ngram - 1, -1):
        suffix = generated_ids[-n:]
        step_gamma = min(gamma, 1 if (adaptive_gamma and n == 1) else gamma)
        for pool in search_pools:
            limit = len(pool) - n
            if limit <= 0:
                continue
            for i in range(limit - 1, -1, -1):
                if pool[i : i + n] == suffix:
                    cand = pool[i + n : i + n + step_gamma]
                    cand = [tok for tok in cand if tok not in (PAD_ID, BOS_ID, EOS_ID)]
                    if cand:
                        return cand

    if ngram_store is not None:
        for n in range(upper_n, min_ngram - 1, -1):
            key = tuple(generated_ids[-n:])
            cont = ngram_store.get(key)
            if cont:
                step_gamma = min(gamma, 1 if (adaptive_gamma and n == 1) else gamma)
                return cont[:step_gamma]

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
    extra_source_ids: list[int] | None = None,
    ngram_store: NgramStore | None = None,
    adaptive_gamma: bool = False,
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
        # generated[-1] is the last confirmed token not yet fed into the decoder.
        past_len = len(generated) - 1
        remaining_slots = max_len - past_len  # >= 1
        max_draft = min(gamma, remaining_slots - 1)

        draft = prompt_lookup_draft(
            source_content, generated[1:], max_draft,
            max_ngram=max_ngram, min_ngram=min_ngram,
            extra_source_ids=extra_source_ids,
            ngram_store=ngram_store,
            adaptive_gamma=adaptive_gamma,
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
        target_preds = _greedy_next_ids(model, hidden, memory=memory, src=src_batch)[0].tolist()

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


@torch.inference_mode()
def speculative_decode_draft_model(
    target_model: Text2KGTransformer,
    draft_model: Text2KGTransformer,
    src: Tensor,
    max_len: int,
    *,
    gamma: int = 4,
) -> tuple[list[int], DecodeStats]:
    """Lossless greedy Speculative Decoding using a small draft model + large target verifier.

    Both models must share the exact same tokenizer/vocabulary.
    """
    target_model.eval()
    draft_model.eval()
    _sync_device(src.device)
    start = time.perf_counter()

    src_batch = src.unsqueeze(0)
    src_padding_mask = src_batch.eq(PAD_ID)
    target_memory = target_model.encode(src_batch, src_padding_mask)
    draft_memory = draft_model.encode(src_batch, src_padding_mask)

    generated: list[int] = [BOS_ID]
    target_kvs: PastKVs | None = None
    draft_kvs: PastKVs | None = None

    passes = 0
    proposed = 0
    accepted = 0

    while len(generated) - 1 < max_len:
        # Invariant: both target_kvs and draft_kvs hold keys/values for generated[:-1] (past_len).
        past_len = len(generated) - 1
        remaining_slots = max_len - past_len
        max_draft = min(gamma, remaining_slots - 1)

        # Phase 1: Draft model proposes up to max_draft tokens autoregressively.
        draft: list[int] = []
        draft_token = torch.tensor([[generated[-1]]], dtype=src.dtype, device=src.device)
        for step in range(max_draft):
            draft_hidden, draft_kvs = draft_model.decode(
                draft_token, draft_memory, src_padding_mask=src_padding_mask,
                past_kvs=draft_kvs, use_cache=True, offset=past_len + step,
            )
            next_draft = _greedy_next_ids(draft_model, draft_hidden[:, -1:], memory=draft_memory, src=src_batch)
            tok = next_draft.item()
            if tok == EOS_ID:
                break
            draft.append(tok)
            draft_token = next_draft

        k = len(draft)
        proposed += k

        # Phase 2: Target model verifies [generated[-1], *draft] in one parallel forward pass.
        chunk = torch.tensor([[generated[-1], *draft]], dtype=src.dtype, device=src.device)
        target_hidden, target_kvs = target_model.decode(
            chunk, target_memory, src_padding_mask=src_padding_mask,
            past_kvs=target_kvs, use_cache=True, offset=past_len,
        )
        passes += 1
        target_preds = _greedy_next_ids(target_model, target_hidden, memory=target_memory, src=src_batch)[0].tolist()

        mismatch_idx: int | None = None
        for j in range(k):
            if target_preds[j] != draft[j]:
                mismatch_idx = j
                break

        if mismatch_idx is not None:
            accepted += mismatch_idx
            generated.extend(draft[:mismatch_idx])
            correction = target_preds[mismatch_idx]
            if correction == EOS_ID:
                break
            generated.append(correction)
            valid_len = past_len + 1 + mismatch_idx
            target_kvs = truncate_past_kvs(target_kvs, valid_len)
            if draft_kvs is not None and draft_kvs[0][0][0].size(2) > valid_len:
                draft_kvs = truncate_past_kvs(draft_kvs, valid_len)
        else:
            accepted += k
            generated.extend(draft)
            bonus = target_preds[k]
            if bonus == EOS_ID:
                break
            generated.append(bonus)
            valid_len = past_len + k + 1
            # Keep draft_kvs synchronized with target_kvs (length = valid_len).
            draft_len = 0 if draft_kvs is None else draft_kvs[0][0][0].size(2)
            if draft_len > valid_len:
                draft_kvs = truncate_past_kvs(draft_kvs, valid_len)
            elif draft_len < valid_len:
                # Feed missing confirmed token(s) (typically just generated[-2]) into draft_kvs.
                missing = torch.tensor(
                    [generated[draft_len:valid_len]], dtype=src.dtype, device=src.device,
                )
                _, draft_kvs = draft_model.decode(
                    missing, draft_memory, src_padding_mask=src_padding_mask,
                    past_kvs=draft_kvs, use_cache=True, offset=draft_len,
                )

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
    configs = [
        ("Sinusoidal", False, False),
        ("RoPE", True, False),
        ("RoPE+Copy", True, True),
    ]
    for label, use_rope, use_copy in configs:
        cfg = TrainConfig(
            vocab_size=512, d_model=128, num_heads=4, d_ff=512, num_layers=2,
            max_len=128, dropout=0.0, use_rope=use_rope, pre_norm=use_copy,
            tie_weights=use_copy, use_copy=use_copy,
        )
        model = Text2KGTransformer(cfg, cfg.vocab_size)
        if use_copy:
            # Verify gradient flow through copy_pointer and cross_attention during training.
            model.train()
            src_tr = torch.tensor([[BOS_ID, 10, 20, 30, EOS_ID]])
            tgt_tr = torch.tensor([[BOS_ID, 10, 20]])
            lbl_tr = torch.tensor([[10, 20, EOS_ID]])
            log_p = model(
                src_tr, tgt_tr, src_tr.eq(PAD_ID), tgt_tr.eq(PAD_ID),
                torch.ones(3, 3, dtype=torch.bool).triu(1),
            )
            loss = torch.nn.functional.nll_loss(log_p.flatten(0, 1), lbl_tr.flatten(), ignore_index=PAD_ID)
            loss.backward()
            assert model.copy_pointer is not None
            assert model.copy_pointer.gate.weight.grad is not None
            assert model.copy_pointer.head_logits.grad is not None
            model.zero_grad(set_to_none=True)
        model.eval()

        # Test 1: Full-sequence decode vs. incremental KV-cache decode (exact logits/log-probs match).
        src_batch = torch.tensor([[BOS_ID, 10, 20, 30, 40, 50, EOS_ID]])
        src_mask = src_batch.eq(PAD_ID)
        tgt_full = torch.tensor([[BOS_ID, 15, 25, 35, 45, 55]])
        memory = model.encode(src_batch, src_mask)
        full_hidden = model.decode(tgt_full, memory, src_padding_mask=src_mask)
        full_proj = model.project(full_hidden, memory=memory, src=src_batch)

        # Decode in chunks of sizes 1, 2, 3 (simulating speculative verification bursts).
        past_kvs = None
        chunks = []
        proj_chunks = []
        offset = 0
        for size in (1, 2, 3):
            part = tgt_full[:, offset : offset + size]
            h, past_kvs = model.decode(
                part, memory, src_padding_mask=src_mask,
                past_kvs=past_kvs, use_cache=True, offset=offset,
            )
            chunks.append(h)
            proj_chunks.append(model.project(h, memory=memory, src=src_batch))
            offset += size
        cached_hidden = torch.cat(chunks, dim=1)
        cached_proj = torch.cat(proj_chunks, dim=1)
        torch.testing.assert_close(cached_hidden, full_hidden, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cached_proj, full_proj, atol=1e-5, rtol=1e-5)

        # Test 2: Exact bit-for-bit token match across all decoding methods.
        src = torch.tensor([BOS_ID, 12, 34, 56, 78, 90, 12, 34, 56, 78, EOS_ID])
        gen_len = 64

        t0 = time.perf_counter()
        baseline_ids = greedy_decode(model, src, max_len=gen_len)
        baseline_ms = (time.perf_counter() - t0) * 1000.0

        cached_ids, cached_stats = greedy_decode_cached(model, src, max_len=gen_len)
        pld_ids, pld_stats = speculative_decode_pld(model, src, max_len=gen_len, gamma=4)
        ngram_store = build_ngram_datastore([baseline_ids], max_n=3, continuation_len=4)
        pld_v2_ids, pld_v2_stats = speculative_decode_pld(
            model, src, max_len=gen_len, gamma=4,
            extra_source_ids=[12, 34, 56, 78, 90],
            ngram_store=ngram_store,
            adaptive_gamma=True,
        )

        # Test 3: Small draft model + self-draft (100% acceptance check).
        draft_cfg = TrainConfig(
            vocab_size=512, d_model=64, num_heads=2, d_ff=128, num_layers=1,
            max_len=128, dropout=0.0, use_rope=use_rope, use_copy=use_copy,
        )
        draft_model = Text2KGTransformer(draft_cfg, draft_cfg.vocab_size)
        draft_model.eval()
        sd_ids, sd_stats = speculative_decode_draft_model(model, draft_model, src, max_len=gen_len, gamma=4)
        self_ids, self_stats = speculative_decode_draft_model(model, model, src, max_len=gen_len, gamma=4)

        assert cached_ids == baseline_ids, f"KV-cache mismatch ({label})"
        assert pld_ids == baseline_ids, f"PLD mismatch ({label})"
        assert pld_v2_ids == baseline_ids, f"PLD-v2 mismatch ({label})"
        assert sd_ids == baseline_ids, f"Draft-model SD mismatch ({label})"
        assert self_ids == baseline_ids, f"Self-draft SD mismatch ({label})"
        assert self_stats.acceptance_rate == 1.0, f"Expected 1.0 self-draft alpha, got {self_stats.acceptance_rate}"

        speedup = baseline_ms / max(cached_stats.elapsed_ms, 1e-6)
        print(
            f"[{label}] ALL 5 modes Exact Match PASSED ({len(baseline_ids)} tokens) | "
            f"No-cache: {baseline_ms:.1f} ms | KV-cache: {cached_stats.elapsed_ms:.1f} ms ({speedup:.2f}x) | "
            f"PLD: {pld_stats.elapsed_ms:.1f} ms (passes={pld_stats.target_passes}) | "
            f"PLD-v2: {pld_v2_stats.elapsed_ms:.1f} ms (passes={pld_v2_stats.target_passes}, alpha={pld_v2_stats.acceptance_rate:.2f}) | "
            f"Self-SD: passes={self_stats.target_passes} (alpha={self_stats.acceptance_rate:.2f})"
        )

