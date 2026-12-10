"""Vanilla encoder-decoder Transformer for text-to-triple generation."""

from torch import nn

from src.models.transformer.config import PAD_ID
from src.models.transformer.decoder import Decoder
from src.models.transformer.encoder import Encoder
from src.models.transformer.modules.embeddings import TransformerEmbedding
from src.models.transformer.modules.layers import FeedForward, ResidualConnection


class TransformerBase(nn.Module):
    def __init__(self, vocab_size, max_len=512, dropout=0.1):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size, 512, padding_idx=PAD_ID, max_len=max_len)
        self.dropout = nn.Dropout(dropout)
        self.encoder = Encoder(512, 8, 2048, 6, dropout, max_len=max_len)
        self.decoder = Decoder(512, 8, 2048, 6, dropout, max_len=max_len)
        for module in self.modules():
            if isinstance(module, FeedForward):
                module.activation = nn.ReLU()
            elif isinstance(module, ResidualConnection):
                module.dropout.p = dropout
        self.project = nn.Linear(512, vocab_size, bias=False)
        self.project.weight = self.embedding.token_embedding.embedding.weight
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
        nn.init.normal_(self.project.weight, std=512 ** -0.5)

    def encode(self, src, src_padding_mask):
        return self.encoder(self.dropout(self.embedding(src)), src_padding_mask)

    def decode(self, tgt, memory, src_padding_mask, tgt_padding_mask=None, causal_mask=None,
               *, past_kvs=None, use_cache=False, offset=0):
        return self.decoder(
            self.dropout(self.embedding(tgt, offset=offset)), memory,
            causal_mask=causal_mask, tgt_padding_mask=tgt_padding_mask,
            src_padding_mask=src_padding_mask, past_kvs=past_kvs, use_cache=use_cache,
        )

    def forward(self, src, tgt, src_padding_mask, tgt_padding_mask, causal_mask):
        memory = self.encode(src, src_padding_mask)
        return self.project(self.decode(tgt, memory, src_padding_mask, tgt_padding_mask, causal_mask))
