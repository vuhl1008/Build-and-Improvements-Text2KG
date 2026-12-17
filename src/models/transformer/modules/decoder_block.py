import sys
from pathlib import Path

import torch
from torch import Tensor, nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    __package__ = "src.models.transformer.modules"

from .attention import MultiHeadAttention
from .layers import FeedForward, ResidualConnection


class DecoderBlock(nn.Module):
    """Decode target embeddings with causal self-attention and encoder cross-attention."""

    def __init__(
        self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.0, *,
        freeze: bool = False, use_rope: bool = False, max_len: int = 512, pre_norm: bool = False,
        num_kv_heads: int | None = None, use_rmsnorm: bool = False,
    ):
        super().__init__()
        self.pre_norm = pre_norm
        # RoPE is applied only to self-attention, never cross-attention.
        # GQA (num_kv_heads < num_heads) shrinks both Self-Attn and Cross-Attn KV caches by (num_heads // num_kv_heads)x.
        self.self_attention = MultiHeadAttention(
            d_model, num_heads, dropout=dropout, freeze=freeze, use_rope=use_rope,
            max_len=max_len, num_kv_heads=num_kv_heads,
        )
        self.residual1 = ResidualConnection(d_model, dropout=dropout, freeze=freeze, use_rmsnorm=use_rmsnorm)
        self.cross_attention = MultiHeadAttention(
            d_model, num_heads, dropout=dropout, freeze=freeze, num_kv_heads=num_kv_heads,
        )
        self.residual2 = ResidualConnection(d_model, dropout=dropout, freeze=freeze, use_rmsnorm=use_rmsnorm)
        self.feed_forward = FeedForward(d_model, d_ff, dropout=dropout, freeze=freeze)
        self.residual3 = ResidualConnection(d_model, dropout=dropout, freeze=freeze, use_rmsnorm=use_rmsnorm)

    def forward(
        self, x: Tensor, memory: Tensor, *, tgt_padding_mask: Tensor | None = None,
        src_padding_mask: Tensor | None = None, causal_mask: Tensor | None = None,
        past_self_kv: tuple[Tensor, Tensor] | None = None,
        past_cross_kv: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
        position_ids: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]]:
        """Return (batch, target_len, d_model), plus (self_kv, cross_kv) when use_cache=True."""
        past_len = 0 if past_self_kv is None else past_self_kv[0].size(2)
        q_len = x.size(1)
        if causal_mask is None:
            if q_len > 1:
                k_len = past_len + q_len
                causal_mask = torch.ones(
                    q_len, k_len, dtype=torch.bool, device=x.device,
                ).triu(diagonal=past_len + 1)

        self_in = self.residual1.layer_norm(x) if self.pre_norm else x
        if use_cache:
            attended, present_self_kv = self.self_attention(
                self_in, tgt_padding_mask, attn_mask=causal_mask,
                past_kv=past_self_kv, use_cache=True, position_ids=position_ids,
            )
        else:
            attended = self.self_attention(
                self_in, tgt_padding_mask, attn_mask=causal_mask,
                past_kv=past_self_kv, position_ids=position_ids,
            )
        x = (x + self.residual1.dropout(attended)) if self.pre_norm else self.residual1(x, attended)

        cross_in = self.residual2.layer_norm(x) if self.pre_norm else x
        if use_cache:
            context, present_cross_kv = self.cross_attention(
                cross_in, src_padding_mask, context=memory, past_kv=past_cross_kv, use_cache=True,
            )
        else:
            context = self.cross_attention(
                cross_in, src_padding_mask, context=memory, past_kv=past_cross_kv,
            )
        x = (x + self.residual2.dropout(context)) if self.pre_norm else self.residual2(x, context)

        ff_in = self.residual3.layer_norm(x) if self.pre_norm else x
        ff_out = self.feed_forward(ff_in)
        output = (x + self.residual3.dropout(ff_out)) if self.pre_norm else self.residual3(x, ff_out)
        if use_cache:
            return output, (present_self_kv, present_cross_kv)
        return output
