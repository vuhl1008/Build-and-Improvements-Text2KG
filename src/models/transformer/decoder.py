import sys
from pathlib import Path

from torch import Tensor, nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.models.transformer.modules.decoder_block import DecoderBlock


class Decoder(nn.Module):
    """Stack decoder blocks over embedded target tokens and shared encoder memory."""

    def __init__(
        self, d_model: int, num_heads: int, d_ff: int, num_layers: int,
        dropout: float = 0.0, *, freeze: bool = False,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        self.layers = nn.ModuleList(
            DecoderBlock(d_model, num_heads, d_ff, dropout, freeze=freeze)
            for _ in range(num_layers)
        )

    def forward(
        self, x: Tensor, memory: Tensor, *, tgt_padding_mask: Tensor | None = None,
        src_padding_mask: Tensor | None = None, causal_mask: Tensor | None = None,
    ) -> Tensor:
        for layer in self.layers:
            x = layer(
                x, memory, tgt_padding_mask=tgt_padding_mask,
                src_padding_mask=src_padding_mask, causal_mask=causal_mask,
            )
        return x
