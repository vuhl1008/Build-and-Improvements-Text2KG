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

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.0, *, freeze: bool = False):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout=dropout, freeze=freeze)
        self.residual1 = ResidualConnection(d_model, freeze=freeze)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout=dropout, freeze=freeze)
        self.residual2 = ResidualConnection(d_model, freeze=freeze)
        self.feed_forward = FeedForward(d_model, d_ff, dropout=dropout, freeze=freeze)
        self.residual3 = ResidualConnection(d_model, freeze=freeze)

    def forward(
        self, x: Tensor, memory: Tensor, *, tgt_padding_mask: Tensor | None = None,
        src_padding_mask: Tensor | None = None, causal_mask: Tensor | None = None,
    ) -> Tensor:
        """Return (batch, target_len, d_model). True in any mask blocks attention."""
        if causal_mask is None:
            length = x.size(1)
            causal_mask = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        attended = self.self_attention(x, tgt_padding_mask, attn_mask=causal_mask)
        x = self.residual1(x, attended)
        context = self.cross_attention(x, src_padding_mask, context=memory)
        x = self.residual2(x, context)
        return self.residual3(x, self.feed_forward(x))
