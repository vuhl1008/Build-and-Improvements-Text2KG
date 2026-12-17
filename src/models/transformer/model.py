import sys
from pathlib import Path

from torch import Tensor, nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.models.transformer.config import BOS_ID, EOS_ID, PAD_ID, TrainConfig
from src.models.transformer.decoder import Decoder
from src.models.transformer.encoder import Encoder
from src.models.transformer.modules.embeddings import TransformerEmbedding
from src.models.transformer.modules.layers import CopyPointerLayer, ProjectionLayer


class Text2KGTransformer(nn.Module):
    """Encode text and predict KG tokens using a shared tokenizer and embedding."""

    def __init__(self, config: TrainConfig, vocab_size: int):
        super().__init__()
        self.use_rope = config.use_rope
        self.pre_norm = config.pre_norm
        self.use_rmsnorm = config.use_rmsnorm
        self.tie_weights = config.tie_weights
        self.use_copy = config.use_copy
        self.num_kv_heads = config.num_kv_heads or config.num_heads
        self.max_len = config.max_len
        self.embedding = TransformerEmbedding(
            vocab_size, config.d_model, padding_idx=PAD_ID,
            max_len=config.max_len, use_rope=config.use_rope,
        )
        self.emb_dropout = nn.Dropout(config.dropout)
        self.encoder = Encoder(
            config.d_model, config.num_heads, config.d_ff, config.num_layers, config.dropout,
            use_rope=config.use_rope, max_len=config.max_len, pre_norm=config.pre_norm,
            num_kv_heads=config.num_kv_heads, use_rmsnorm=config.use_rmsnorm,
        )
        self.decoder = Decoder(
            config.d_model, config.num_heads, config.d_ff, config.num_layers, config.dropout,
            use_rope=config.use_rope, max_len=config.max_len, pre_norm=config.pre_norm,
            num_kv_heads=config.num_kv_heads, use_rmsnorm=config.use_rmsnorm,
        )
        for module in (self.encoder, self.decoder):
            for parameter in module.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
        self.projection = ProjectionLayer(config.d_model, vocab_size)
        if config.tie_weights:
            self.projection.proj.weight = self.embedding.token_embedding.embedding.weight
        self.copy_pointer: CopyPointerLayer | None = None
        if config.use_copy:
            self.decoder.layers[-1].cross_attention.save_attn_weights = True
            self.copy_pointer = CopyPointerLayer(
                config.d_model, config.num_heads, special_ids=(PAD_ID, BOS_ID, EOS_ID),
            )

    def encode(
            self,
            src: Tensor, 
            src_padding_mask: Tensor
        ) -> Tensor:
        return self.encoder(
            self.emb_dropout(self.embedding(src)),
            src_padding_mask
        )

    def decode(
            self,
            tgt: Tensor,
            memory: Tensor,
            src_padding_mask: Tensor | None = None,
            tgt_padding_mask: Tensor | None = None,
            causal_mask: Tensor | None = None,
            *,
            past_kvs: list[tuple[tuple[Tensor, Tensor] | None, tuple[Tensor, Tensor] | None]] | None = None,
            use_cache: bool = False,
            offset: int = 0,
            position_ids: Tensor | None = None,
        ) -> Tensor | tuple[Tensor, list[tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]]]:
        """Attend to visible target tokens and non-padding source positions."""
        if past_kvs is not None and offset == 0 and position_ids is None and past_kvs[0][0] is not None:
            offset = past_kvs[0][0][0].size(2)
        return self.decoder(
            self.emb_dropout(self.embedding(tgt, offset=offset, position_ids=position_ids)),
            memory,
            causal_mask=causal_mask,
            tgt_padding_mask=tgt_padding_mask,
            src_padding_mask=src_padding_mask,
            past_kvs=past_kvs,
            use_cache=use_cache,
            position_ids=position_ids,
        )

    def project(
        self,
        hidden: Tensor,
        *,
        memory: Tensor | None = None,
        src: Tensor | None = None,
    ) -> Tensor:
        """Return vocabulary logits (use_copy=False) or log-probabilities (use_copy=True)."""
        vocab_logits = self.projection(hidden)
        if self.copy_pointer is None:
            return vocab_logits
        if memory is None or src is None:
            raise ValueError("memory and src must be provided to project() when use_copy=True")
        cross_attn = self.decoder.layers[-1].cross_attention.last_attn_weights
        if cross_attn is None:
            raise RuntimeError("decode() must be called before project() when use_copy=True")
        return self.copy_pointer(hidden, vocab_logits, cross_attn, memory, src)

    def forward(
        self,
        src: Tensor,
        tgt: Tensor,
        src_padding_mask: Tensor,
        tgt_padding_mask: Tensor,
        causal_mask: Tensor,
    ) -> Tensor:
        memory = self.encode(src, src_padding_mask)
        hidden = self.decode(tgt, memory, src_padding_mask, tgt_padding_mask, causal_mask)
        return self.project(hidden, memory=memory, src=src)


if __name__ == "__main__":
    config = TrainConfig()
    model = Text2KGTransformer(config, config.vocab_size)
    print(f"{'Layer':<64} {'Parameters':>12}")
    for name, layer in model.named_modules():
        # Count local weights and biases. Child layers have their own rows.
        count = sum(p.numel() for p in layer.parameters(recurse=False))
        if count or not list(layer.children()):
            print(f"{name:<64} {count:>12,}")
    total = sum(p.numel() for p in model.parameters())
    print(f"{'Total':<64} {total:>12,}")
