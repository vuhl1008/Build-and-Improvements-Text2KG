import math
from typing import Optional

import torch
from torch import Tensor, nn


class TokenEmbedding(nn.Module):
    """Map token IDs to learned vectors scaled by sqrt(d_model)."""

    def __init__(
        self, vocab_size: int, d_model: int, padding_idx: Optional[int] = None,
        *, freeze: bool = False,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        # Scale init by 1/sqrt(d_model) so output after * sqrt(d_model) has unit std.
        nn.init.normal_(self.embedding.weight, mean=0.0, std=d_model ** -0.5)
        if padding_idx is not None:
            with torch.no_grad():
                self.embedding.weight[padding_idx].zero_()
        self.scale = math.sqrt(d_model)
        self.set_frozen(freeze)

    def set_frozen(self, freeze: bool) -> None:
        """Toggle training and discard any pending gradient when freezing."""
        weight = self.embedding.weight
        weight.requires_grad_(not freeze)
        if freeze:
            weight.grad = None

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.embedding(token_ids) * self.scale


class PositionalEmbedding(nn.Module):
    """Return fixed sinusoidal vectors for token IDs shaped (..., seq_len)."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        if d_model < 1 or max_len < 1:
            raise ValueError("d_model and max_len must be positive")

        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        even_dims = torch.arange(0, d_model, 2, dtype=torch.float32)

        factors = torch.exp(-math.log(10000.0) * even_dims / d_model)
        angles = positions @ factors.unsqueeze(0)  # (3, 1) @ (1, 2) → (3, 2)

        encoding = torch.empty(max_len, d_model, dtype=angles.dtype)
        encoding[:, 0::2] = angles.sin()
        encoding[:, 1::2] = angles[:, : d_model // 2].cos()
        self.register_buffer("encoding", encoding, persistent=False)

    def forward(
        self, token_ids: Tensor, *, offset: int = 0, position_ids: Tensor | None = None,
    ) -> Tensor:
        if position_ids is not None:
            if position_ids.numel() > 0:
                if position_ids.min().item() < 0 or position_ids.max().item() >= self.encoding.size(0):
                    raise ValueError(f"position_ids must be in [0, {self.encoding.size(0)})")
            return self.encoding[position_ids]
        seq_len = token_ids.size(-1)
        if offset < 0 or offset + seq_len > self.encoding.size(0):
            raise ValueError(
                f"Positions [{offset}, {offset + seq_len}) exceed max_len {self.encoding.size(0)}"
            )
        return self.encoding[offset : offset + seq_len].expand(*token_ids.shape, -1)


class RotaryEmbedding(nn.Module):
    """Apply Rotary Position Embedding (RoPE) to (batch, heads, seq_len, head_dim) tensors."""

    def __init__(self, head_dim: int, max_len: int = 512, base: float = 10000.0):
        super().__init__()
        if head_dim < 2 or head_dim % 2 != 0:
            raise ValueError(f"RoPE requires a positive even head_dim, got {head_dim}")
        if max_len < 1:
            raise ValueError("max_len must be positive")

        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def apply(self, x: Tensor, position_ids: Tensor) -> Tensor:
        if position_ids.numel() > 0:
            if position_ids.min().item() < 0 or position_ids.max().item() >= self.cos.size(0):
                raise ValueError(f"position_ids must be in [0, {self.cos.size(0)})")
        cos = self.cos[position_ids]
        sin = self.sin[position_ids]
        if position_ids.ndim == 1:
            cos = cos[None, None, :, :]
            sin = sin[None, None, :, :]
        elif position_ids.ndim == 2:
            cos = cos[:, None, :, :]
            sin = sin[:, None, :, :]
        else:
            raise ValueError("position_ids must have shape (seq_len,) or (batch, seq_len)")

        compute_dtype = torch.promote_types(x.dtype, torch.float32)
        x_float = x.to(compute_dtype)
        x1, x2 = x_float.chunk(2, dim=-1)
        rotated = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return rotated.to(x.dtype)


class TransformerEmbedding(nn.Module):
    def __init__(
        self, vocab_size: int, d_model: int, padding_idx: Optional[int] = None,
        *, max_len: int = 512, use_rope: bool = False, freeze: bool = False,
    ):
        super().__init__()
        self.use_rope = use_rope
        self.token_embedding = TokenEmbedding(vocab_size, d_model, padding_idx, freeze=freeze)
        self.positional_embedding = None if use_rope else PositionalEmbedding(d_model, max_len=max_len)

    def forward(
        self, token_ids: Tensor, *, offset: int = 0, position_ids: Tensor | None = None,
    ) -> Tensor:
        tokens = self.token_embedding(token_ids)
        if self.positional_embedding is None:
            return tokens
        return tokens + self.positional_embedding(token_ids, offset=offset, position_ids=position_ids)


## --------- TEST --------- ##
if __name__ == "__main__":
    torch.manual_seed(0)
    token_ids = torch.tensor([
        [4, 7, 9],
        [7, 4, 0]
    ])
    model = TransformerEmbedding(vocab_size=10, d_model=4, padding_idx=0)

    with torch.no_grad():
        tokens = model.token_embedding(token_ids)
        positions = model.positional_embedding(token_ids)
        output = model(token_ids)

    assert tokens.shape == positions.shape == output.shape == (2, 3, 4)
    torch.testing.assert_close(tokens[0, 0], tokens[1, 1])  # Same token ID (4)
    torch.testing.assert_close(tokens[1, 2], torch.zeros(4))  # Padding token
    torch.testing.assert_close(positions[0], positions[1])
    torch.testing.assert_close(positions[0, 0], torch.tensor([0., 1., 0., 1.]))
    assert not torch.equal(positions[0, 0], positions[1, 1])
    torch.testing.assert_close(output, tokens + positions)

    print("token_ids:", token_ids.tolist())
    print("output.shape:", tuple(output.shape))
    print("token 4 + position 0:", output[0, 0].tolist())
    print("token 4 + position 1:", output[1, 1].tolist())

    # A trainable output layer keeps backward valid even with a frozen embedding.
    head = nn.Linear(4, 1, bias=False)
    optimizer = torch.optim.SGD([*model.parameters(), *head.parameters()], lr=0.1)
    print("Before training, head.weight.grad:", head.weight.grad)
    weight = model.token_embedding.embedding.weight
    print("Before training, embedding.weight.grad:", weight.grad)
    for freeze in (False, True, False):
        model.token_embedding.set_frozen(freeze)
        optimizer.zero_grad(set_to_none=True)
        before = weight.detach().clone()
        loss = head(model(token_ids)).mean()
        loss.backward()

        assert head.weight.grad is not None
        if freeze:
            assert weight.grad is None
        else:
            assert weight.grad is not None and weight.grad[4].abs().sum() > 0
            torch.testing.assert_close(weight.grad[0], torch.zeros_like(weight[0]))
            print(f"freeze={freeze}, token 4 grad={weight.grad[4].tolist()}")

        optimizer.step()
        if freeze:
            assert torch.equal(weight, before)
        else:
            assert not torch.equal(weight[4], before[4])
            assert torch.equal(weight[0], before[0])
        print(f"freeze={freeze}, token 4 updated={not torch.equal(weight[4], before[4])}")

    print("All embedding checks passed.")
