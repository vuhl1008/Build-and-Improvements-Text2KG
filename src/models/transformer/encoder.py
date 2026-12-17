import sys
from pathlib import Path

from torch import Tensor, nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.models.transformer.modules.encoder_block import EncoderBlock
from src.models.transformer.modules.layers import LayerNorm, RMSNorm


class Encoder(nn.Module):
    """Stack encoder blocks over embedded source tokens."""

    def __init__(
        self, d_model: int, num_heads: int, d_ff: int, num_layers: int,
        dropout: float = 0.0, *, freeze: bool = False, use_rope: bool = False,
        max_len: int = 512, pre_norm: bool = False, num_kv_heads: int | None = None,
        use_rmsnorm: bool = False,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        self.layers = nn.ModuleList(
            EncoderBlock(
                d_model, num_heads, d_ff, dropout, freeze=freeze,
                use_rope=use_rope, max_len=max_len, pre_norm=pre_norm,
                num_kv_heads=num_kv_heads, use_rmsnorm=use_rmsnorm,
            )
            for _ in range(num_layers)
        )
        # Pre-Norm stacks require a final normalization layer before leaving the encoder.
        norm_cls = RMSNorm if use_rmsnorm else LayerNorm
        self.final_norm = norm_cls(d_model, freeze=freeze) if pre_norm else None

    def forward(self, x: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        """Encode (batch, seq_len, d_model), ignoring keys marked True in the mask."""
        for layer in self.layers:
            x = layer(x, key_padding_mask)
        if self.final_norm is not None:
            x = self.final_norm(x)
        return x
