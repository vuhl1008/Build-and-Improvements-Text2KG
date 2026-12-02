import sys
from pathlib import Path

from torch import Tensor, nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.models.transformer.config import PAD_ID, TrainConfig
from src.models.transformer.decoder import Decoder
from src.models.transformer.encoder import Encoder
from src.models.transformer.modules.embeddings import TransformerEmbedding
from src.models.transformer.modules.layers import ProjectionLayer


class Text2KGTransformer(nn.Module):
    """Encode text and predict KG tokens using a shared tokenizer and embedding."""

    def __init__(self, config: TrainConfig, vocab_size: int):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size, config.d_model, padding_idx=PAD_ID)
        self.encoder = Encoder(
            config.d_model, config.num_heads, config.d_ff, config.num_layers, config.dropout
        )
        self.decoder = Decoder(
            config.d_model, config.num_heads, config.d_ff, config.num_layers, config.dropout
        )
        for parameter in self.decoder.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
        self.projection = ProjectionLayer(config.d_model, vocab_size)

    def encode(
            self,
            src: Tensor, 
            src_padding_mask: Tensor
        ) -> Tensor:
        return self.encoder(
            self.embedding(src), 
            src_padding_mask
        )

    def decode(
            self,
            tgt: Tensor,
            memory: Tensor,
            src_padding_mask: Tensor,
            tgt_padding_mask: Tensor,
            causal_mask: Tensor,
        ) -> Tensor:
        """Attend to visible target tokens and non-padding source positions."""
        return self.decoder(
            self.embedding(tgt),
            memory,
            causal_mask=causal_mask,
            tgt_padding_mask=tgt_padding_mask,
            src_padding_mask=src_padding_mask,
        )

    def project(self, hidden: Tensor) -> Tensor:
        return self.projection(hidden)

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
        return self.project(hidden)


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
