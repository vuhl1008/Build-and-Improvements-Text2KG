import sys
from pathlib import Path

from torch import Tensor, nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.models.transformer.modules.decoder_block import DecoderBlock
from src.models.transformer.modules.layers import LayerNorm, RMSNorm


class Decoder(nn.Module):
    """Stack decoder blocks over embedded target tokens and shared encoder memory."""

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
            DecoderBlock(
                d_model, num_heads, d_ff, dropout, freeze=freeze,
                use_rope=use_rope, max_len=max_len, pre_norm=pre_norm,
                num_kv_heads=num_kv_heads, use_rmsnorm=use_rmsnorm,
            )
            for _ in range(num_layers)
        )
        # Pre-Norm stacks require a final normalization layer before the output projection.
        norm_cls = RMSNorm if use_rmsnorm else LayerNorm
        self.final_norm = norm_cls(d_model, freeze=freeze) if pre_norm else None

    def forward(
        self, x: Tensor, memory: Tensor, *, tgt_padding_mask: Tensor | None = None,
        src_padding_mask: Tensor | None = None, causal_mask: Tensor | None = None,
        past_kvs: list[tuple[tuple[Tensor, Tensor] | None, tuple[Tensor, Tensor] | None]] | None = None,
        use_cache: bool = False,
        position_ids: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, list[tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]]]:
        present_kvs: list[tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]] = []
        for idx, layer in enumerate(self.layers):
            past_self_kv, past_cross_kv = (None, None) if past_kvs is None else past_kvs[idx]
            if use_cache:
                x, layer_kv = layer(
                    x, memory, tgt_padding_mask=tgt_padding_mask,
                    src_padding_mask=src_padding_mask, causal_mask=causal_mask,
                    past_self_kv=past_self_kv, past_cross_kv=past_cross_kv,
                    use_cache=True, position_ids=position_ids,
                )
                present_kvs.append(layer_kv)
            else:
                x = layer(
                    x, memory, tgt_padding_mask=tgt_padding_mask,
                    src_padding_mask=src_padding_mask, causal_mask=causal_mask,
                    past_self_kv=past_self_kv, past_cross_kv=past_cross_kv,
                    position_ids=position_ids,
                )
        if self.final_norm is not None:
            x = self.final_norm(x)
        if use_cache:
            return x, present_kvs
        return x
