import torch
from torch import Tensor, nn

class LayerNorm(nn.Module):
    """Layer normalization module with optional freezing of parameters."""
    def __init__(self, d_model: int, eps: float = 1e-5, freeze: bool = False) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model, eps=eps)
        self.set_frozen(freeze)

    def set_frozen(self, freeze: bool) -> None:
        """Toggle gradients for the layer norm parameters while preserving gradients to the input."""
        self.requires_grad_(not freeze)
        if freeze:
            self.zero_grad(set_to_none=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.layer_norm(x)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, NeurIPS 2019).

    Used in modern LLM architectures (LLaMA, Qwen, Gemma). Unlike standard LayerNorm,
    RMSNorm omits mean-centering (no mu subtraction) and drops the bias beta:
        RMSNorm(x) = weight * x / sqrt(mean(x^2, dim=-1, keepdim=True) + eps)
    Computes the mean-square norm in float32 for numerical stability under mixed precision.
    """

    def __init__(self, d_model: int, eps: float = 1e-6, freeze: bool = False) -> None:
        super().__init__()
        self.eps = eps
        # Learnable per-channel gain gamma initialized to 1 (no bias term beta).
        self.weight = nn.Parameter(torch.ones(d_model))
        self.set_frozen(freeze)

    def set_frozen(self, freeze: bool) -> None:
        """Toggle gradients for the RMSNorm scale parameter while preserving gradients to the input."""
        self.requires_grad_(not freeze)
        if freeze:
            self.zero_grad(set_to_none=True)

    def forward(self, x: Tensor) -> Tensor:
        # Compute RMS in float32 to avoid fp16/bf16 overflow when squaring large activations.
        x_float = x.float()
        inv_rms = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_float * inv_rms).to(x.dtype) * self.weight

class FeedForward(nn.Module):
    """Feed-forward network for a Transformer encoder layer."""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0, *, freeze: bool = False):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.set_frozen(freeze)

    def set_frozen(self, freeze: bool) -> None:
        """Toggle gradients for the feed-forward parameters while preserving gradients to the input."""
        self.requires_grad_(not freeze)
        if freeze:
            self.zero_grad(set_to_none=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))

class ProjectionLayer(nn.Module):
    """Map each decoder hidden state to logits over the target vocabulary."""

    def __init__(self, d_model: int, vocab_size: int, *, freeze: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)
        self.requires_grad_(not freeze)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


class CopyPointerLayer(nn.Module):
    """Pointer-Generator Copy Mechanism mixing vocabulary and source cross-attention distributions.

    Computes:
        P_final(w) = p_gen * P_vocab(w) + (1 - p_gen) * sum_{i: src_i = w} a_i
    and returns log(P_final) in float32 for numerical stability.
    """

    def __init__(self, d_model: int, num_heads: int, *, special_ids: tuple[int, ...] = (0, 1, 2)) -> None:
        super().__init__()
        # Learned head mixture lets the model specialize specific cross-attention heads for copying.
        self.head_logits = nn.Parameter(torch.zeros(num_heads))
        self.gate = nn.Linear(2 * d_model, 1)
        self.special_ids = special_ids

    def forward(
        self,
        hidden: Tensor,
        vocab_logits: Tensor,
        cross_attn_weights: Tensor,
        memory: Tensor,
        src: Tensor,
    ) -> Tensor:
        """Return log-probabilities of shape (batch, tgt_len, vocab_size)."""
        # cross_attn_weights: (B, H, T, S), memory: (B, S, D), src: (B, S)
        tgt_len = hidden.size(1)
        attn = cross_attn_weights[:, :, -tgt_len:, :].float()

        head_w = torch.softmax(self.head_logits.float(), dim=0)
        copy_attn = (attn * head_w[None, :, None, None]).sum(dim=1)  # (B, T, S)

        # Prevent copying special tokens (PAD, BOS, EOS) while preserving valid probability mass.
        special_mask = torch.zeros_like(src, dtype=torch.bool)
        for sid in self.special_ids:
            special_mask = special_mask | src.eq(sid)
        valid_copy = copy_attn.masked_fill(special_mask.unsqueeze(1), 0.0)
        copy_mass = valid_copy.sum(dim=-1, keepdim=True)
        norm_copy = valid_copy / copy_mass.clamp_min(1e-12)

        # Context vector from memory weighted by the learned copy attention.
        ctx = torch.bmm(copy_attn, memory.float())  # (B, T, D)
        p_gen = torch.sigmoid(self.gate(torch.cat((hidden.float(), ctx), dim=-1)))  # (B, T, 1)
        # If no copyable tokens exist in src, force pure generation (p_gen = 1).
        has_copyable = (copy_mass > 1e-8).float()
        p_gen = p_gen * has_copyable + (1.0 - has_copyable)

        p_vocab = torch.softmax(vocab_logits.float(), dim=-1)
        p_copy = torch.zeros_like(p_vocab)
        src_index = src.unsqueeze(1).expand(-1, tgt_len, -1)
        p_copy.scatter_add_(dim=-1, index=src_index, src=norm_copy)

        p_final = p_gen * p_vocab + (1.0 - p_gen) * p_copy
        return torch.log(p_final.clamp_min(1e-12))


class ResidualConnection(nn.Module):
    """Residual connection with dropout and LayerNorm or RMSNorm."""
    def __init__(
        self, d_model: int, eps: float = 1e-5, dropout: float = 0.0, *,
        freeze: bool = False, use_rmsnorm: bool = False,
    ):
        super().__init__()
        # Keep attribute name `layer_norm` so Pre-Norm blocks work identically for LayerNorm and RMSNorm,
        # and legacy checkpoints (use_rmsnorm=False) load with 100% matching parameter names.
        self.layer_norm = (
            RMSNorm(d_model, eps=eps, freeze=freeze)
            if use_rmsnorm
            else LayerNorm(d_model, eps=eps, freeze=freeze)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, sublayer_output: Tensor) -> Tensor:
        return self.layer_norm(x + self.dropout(sublayer_output))


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 3, 4)
    layer_norm = LayerNorm(d_model=4)
    feed_forward = FeedForward(d_model=4, d_ff=8, dropout=0.1)
    residual = ResidualConnection(d_model=4)

    with torch.no_grad():
        normed_x = layer_norm(x)
        ff_output = feed_forward(normed_x)
        output = residual(x, ff_output)

    assert normed_x.shape == ff_output.shape == output.shape == (2, 3, 4)
    print("LayerNorm output:", normed_x)
    print("FeedForward output:", ff_output)
    print("ResidualConnection output:", output)
