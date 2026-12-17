import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__:
    from .embeddings import RotaryEmbedding
else:
    from embeddings import RotaryEmbedding


class MultiHeadAttention(nn.Module):
    """Batch-first Multi-Head / Grouped-Query Attention (MHA / GQA) with cross-attention, RoPE, and KV cache.

    When `num_kv_heads` is None or equals `num_heads`, this is standard Multi-Head Attention (MHA).
    When `1 <= num_kv_heads < num_heads` (with `num_heads % num_kv_heads == 0`), this becomes
    Grouped-Query Attention (GQA; Ainslie et al., 2023) — or Multi-Query Attention (MQA) when
    `num_kv_heads == 1`:
      - Queries still have `num_heads` heads (full expressive capacity).
      - Keys and Values only have `num_kv_heads` heads, shared across groups of
        `num_kv_groups = num_heads // num_kv_heads` query heads.
      - KV-Cache stores the COMPACT `(B, num_kv_heads, seq_len, head_dim)` tensors, reducing
        KV-cache memory by `num_kv_groups`x (e.g., 4x smaller when 8 Q-heads share 2 KV-heads).
    """

    def __init__(
        self, d_model: int, num_heads: int, dropout: float = 0.0, *,
        freeze: bool = False, use_rope: bool = False, max_len: int = 512,
        num_kv_heads: int | None = None,
    ):
        super().__init__()
        if d_model < 1 or num_heads < 1:
            raise ValueError("d_model and num_heads must be positive")
        if d_model % num_heads:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be between 0 and 1")

        # Default to standard MHA when num_kv_heads is omitted (100% backward-compatible with old checkpoints).
        effective_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if effective_kv_heads < 1 or effective_kv_heads > num_heads or num_heads % effective_kv_heads != 0:
            raise ValueError(
                f"num_kv_heads ({effective_kv_heads}) must be in [1, {num_heads}] "
                f"and divide num_heads ({num_heads}) evenly"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = effective_kv_heads
        self.num_kv_groups = num_heads // effective_kv_heads  # Number of query heads sharing each KV head
        self.head_dim = d_model // num_heads
        self.kv_dim = self.num_kv_heads * self.head_dim  # Total projected dim for K (and for V)
        self.dropout = dropout
        self.rope = RotaryEmbedding(self.head_dim, max_len=max_len) if use_rope else None

        # Fused projection [W_Q; W_K; W_V]: output dim is d_model + 2 * kv_dim.
        # For MHA (kv_dim == d_model), this is 3 * d_model (identical parameter shape to legacy checkpoints).
        # For GQA (kv_dim < d_model), K and V projections are shrunk by `num_kv_groups`x.
        self.qkv_proj = nn.Linear(d_model, d_model + 2 * self.kv_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.save_attn_weights = False
        self.last_attn_weights: Tensor | None = None
        self.set_frozen(freeze)

    def set_frozen(self, freeze: bool) -> None:
        """Toggle gradients for the attention parameters while preserving gradients to the input."""
        self.requires_grad_(not freeze)
        if freeze:
            self.zero_grad(set_to_none=True)

    def forward(
        self, x: Tensor, key_padding_mask: Tensor | None = None, *,
        context: Tensor | None = None, attn_mask: Tensor | None = None,
        past_kv: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
        position_ids: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        """Use x for queries and context (default x) for keys and values.

        True in key_padding_mask (batch, key_len) skips a key for the whole example.
        True in attn_mask (query_len, key_len) skips a key for a specific query.
        When use_cache=True, returns (output, (key, value)) for incremental/speculative decoding.
        """
        if x.ndim != 3 or x.size(-1) != self.d_model:
            raise ValueError(f"x must have shape (batch, query_len, {self.d_model})")
        batch_size, query_len, _ = x.shape

        if context is None:
            # Self-Attention: split fused projection into Q (d_model), K (kv_dim), V (kv_dim).
            query, key, value = self.qkv_proj(x).split((self.d_model, self.kv_dim, self.kv_dim), dim=-1)
            query = query.reshape(batch_size, query_len, self.num_heads, self.head_dim).transpose(1, 2)
            # K, V have shape (B, num_kv_heads, query_len, head_dim) — compact for GQA!
            key = key.reshape(batch_size, query_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            value = value.reshape(batch_size, query_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

            if self.rope is not None:
                # RoPE broadcasts over the head dimension, so it rotates both num_heads (Q) and num_kv_heads (K).
                past_len = 0 if past_kv is None else past_kv[0].size(2)
                if position_ids is None:
                    position_ids = torch.arange(past_len, past_len + query_len, device=x.device)
                query = self.rope.apply(query, position_ids)
                key = self.rope.apply(key, position_ids)

            if past_kv is not None:
                # Append new compact KV slices onto the compact KV cache along sequence dim=2.
                past_k, past_v = past_kv
                key = torch.cat((past_k, key), dim=2)
                value = torch.cat((past_v, value), dim=2)
        else:
            if context.ndim != 3 or context.size(0) != batch_size or context.size(-1) != self.d_model:
                raise ValueError(f"context must have shape ({batch_size}, key_len, {self.d_model})")
            weight, bias = self.qkv_proj.weight, self.qkv_proj.bias
            # Cross-Attention: project Q from decoder hidden state x (full num_heads).
            query = F.linear(x, weight[:self.d_model], bias[:self.d_model])
            query = query.reshape(batch_size, query_len, self.num_heads, self.head_dim).transpose(1, 2)
            if past_kv is not None:
                # Reuse cached compact encoder KV (B, num_kv_heads, src_len, head_dim).
                key, value = past_kv
            else:
                # Project K and V from encoder memory into compact (2 * kv_dim) space.
                key_value = F.linear(context, weight[self.d_model:], bias[self.d_model:])
                key, value = key_value.chunk(2, dim=-1)
                ctx_len = context.size(1)
                key = key.reshape(batch_size, ctx_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                value = value.reshape(batch_size, ctx_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        key_len = key.size(2)

        if key_padding_mask is not None:
            if key_padding_mask.dtype != torch.bool or key_padding_mask.shape != (batch_size, key_len):
                raise ValueError("key_padding_mask must be a boolean tensor of shape (batch, key_len)")
        if attn_mask is not None:
            if attn_mask.dtype != torch.bool or attn_mask.shape[-2:] != (query_len, key_len):
                raise ValueError("attn_mask must be a boolean tensor ending with shape (query_len, key_len)")

        blocked = attn_mask
        if key_padding_mask is not None:
            padding = key_padding_mask[:, None, None, :]
            blocked = padding if blocked is None else padding | blocked

        # For GQA (num_kv_groups > 1), expand K and V along the head dimension right before dot-product
        # attention so each KV head is shared by `num_kv_groups` query heads.
        # Crucially, we keep the unexpanded `(key, value)` for returning as the compact KV cache!
        if self.num_kv_groups > 1:
            key_attn = key.repeat_interleave(self.num_kv_groups, dim=1)
            value_attn = value.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            key_attn, value_attn = key, value

        compute_dtype = torch.promote_types(query.dtype, torch.float32)
        with torch.autocast(device_type=x.device.type, enabled=False):
            # Each query head computes a (query_len, key_len) matrix of scores.
            scores = query.to(compute_dtype) @ key_attn.to(compute_dtype).transpose(-2, -1)
            scores = scores / math.sqrt(self.head_dim)

            if blocked is not None:
                scores = scores.masked_fill(blocked, torch.finfo(scores.dtype).min)

            weights = torch.softmax(scores, dim=-1)
            if blocked is not None:
                # Queries with no visible keys receive zero attention weight.
                weights = weights.masked_fill(blocked, 0.0)
            if self.save_attn_weights:
                # Save pre-dropout attention weights (B, num_heads, query_len, key_len) for Copy Mechanism.
                self.last_attn_weights = weights
            weights = F.dropout(weights, p=self.dropout, training=self.training)
            heads = (weights @ value_attn.to(compute_dtype)).to(value.dtype)

        merged = heads.transpose(1, 2).reshape(batch_size, query_len, self.d_model)
        output = self.out_proj(merged)
        if use_cache:
            # Return the COMPACT (B, num_kv_heads, key_len, head_dim) KV cache.
            return output, (key, value)
        return output



## --------- TEST --------- ##
if __name__ == "__main__":
    if not __package__:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
        __package__ = "src.models.transformer.modules"

    from .embeddings import TransformerEmbedding

    torch.manual_seed(0)

    pad_id = 0
    token_ids = torch.tensor([
        [4, 7, 0],
        [2, 5, 9]
    ])
    embedding = TransformerEmbedding(vocab_size=10, d_model=4, padding_idx=pad_id)
    attention = MultiHeadAttention(d_model=4, num_heads=2)

    vectors = embedding(token_ids)
    output = attention(vectors, key_padding_mask=token_ids.eq(pad_id))
    assert output.shape == (2, 3, 4)

    # Compare three queries over five context tokens with PyTorch's attention.
    context = torch.randn(2, 5, 4)
    context_mask = torch.tensor([[False, False, False, True, True], [True, False, False, False, False]])
    reference = nn.MultiheadAttention(4, 2, batch_first=True)
    with torch.no_grad():
        reference.in_proj_weight.copy_(attention.qkv_proj.weight)
        reference.in_proj_bias.copy_(attention.qkv_proj.bias)
        reference.out_proj.load_state_dict(attention.out_proj.state_dict())
        expected, _ = reference(vectors, context, context, key_padding_mask=context_mask)
        actual = attention(vectors, context=context, key_padding_mask=context_mask)
    assert actual.shape == (2, 3, 4)
    torch.testing.assert_close(actual, expected)

    print("Before training, embedding.weight.grad:", embedding.token_embedding.embedding.weight.grad)
    print("Before training, attention.out_proj.weight.grad:", attention.out_proj.weight.grad)

    # Compare the real tokens with the same sequence run without padding.
    with torch.no_grad():
        unpadded = attention(embedding(torch.tensor([[4, 7]])))
    torch.testing.assert_close(output[0, :2], unpadded[0])

    # A loss on token 4 reaches token 7 through self-attention.
    output[0, 0].square().sum().backward()
    grad = embedding.token_embedding.embedding.weight.grad
    assert grad is not None and grad[7].abs().sum().item() > 0
    torch.testing.assert_close(grad[pad_id], torch.zeros_like(grad[pad_id]))

    print("After training, embedding.weight.grad:", grad)
    print("After training, attention.qkv_proj.weight.grad:", attention.qkv_proj.weight.grad)
    print("After training, attention.out_proj.weight.grad:", attention.out_proj.weight.grad)

    optimizer = torch.optim.SGD([*embedding.parameters(), *attention.parameters()], lr=0.01)
    for freeze in (True, False):
        attention.set_frozen(freeze)
        if freeze:
            assert all(p.grad is None for p in attention.parameters())
        optimizer.zero_grad(set_to_none=True)
        before = {name: p.detach().clone() for name, p in attention.named_parameters()}
        output = attention(embedding(token_ids), key_padding_mask=token_ids.eq(pad_id))
        output[0, 0].square().sum().backward()
        assert embedding.token_embedding.embedding.weight.grad[7].abs().sum() > 0
        assert all((p.grad is None) == freeze for p in attention.parameters())
        optimizer.step()
        if freeze:
            for name, p in attention.named_parameters():
                assert torch.equal(p, before[name])
        else:
            assert not torch.equal(attention.qkv_proj.weight, before["qkv_proj.weight"])
            assert not torch.equal(attention.out_proj.weight, before["out_proj.weight"])
        print(f"freeze={freeze}, attention gradients and optimizer update checked.")
    print("Embedding + multi-head attention test passed.")
