import argparse
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PAD_ID = 0
BOS_ID = SOS_ID = 1
EOS_ID = 2
UNK_ID = 3


@dataclass
class TrainConfig:
    raw_dir: Path = PROJECT_ROOT / "data/raw"
    output_dir: Path = PROJECT_ROOT / "data/transformer/runs"
    tokenizer_path: Path | None = None
    vocab_size: int = 4096
    max_len: int = 512
    d_model: int = 128
    num_heads: int = 4
    # Grouped-Query Attention (GQA): None or equal to num_heads => standard MHA;
    # 1 <= num_kv_heads < num_heads (dividing num_heads) => GQA (or MQA when 1).
    num_kv_heads: int | None = None
    d_ff: int = 512
    num_layers: int = 2
    dropout: float = 0.1
    batch_size: int = 32
    epochs: int = 10
    learning_rate: float = 3e-4
    seed: int = 42
    eval_samples: int = 10
    use_rope: bool = False
    pre_norm: bool = False
    use_rmsnorm: bool = False
    tie_weights: bool = False
    use_copy: bool = False
    warmup_ratio: float = 0.1
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    weight_decay: float = 0.01

    def __post_init__(self) -> None:
        if self.vocab_size < 260:
            raise ValueError("vocab_size must fit 256 bytes and four special tokens")
        if not 3 <= self.max_len <= 512:
            raise ValueError("max_len must be between 3 and 512 for the positional embeddings")
        if self.num_heads < 1 or self.d_model < 1 or self.d_model % self.num_heads:
            raise ValueError("d_model must be positive and divisible by a positive num_heads")
        if self.num_kv_heads is not None:
            if self.num_kv_heads < 1 or self.num_kv_heads > self.num_heads or self.num_heads % self.num_kv_heads:
                raise ValueError(
                    f"num_kv_heads ({self.num_kv_heads}) must be in [1, {self.num_heads}] "
                    f"and divide num_heads ({self.num_heads}) evenly"
                )
        if min(self.d_ff, self.num_layers, self.epochs, self.batch_size) < 1:
            raise ValueError("d_ff, num_layers, epochs and batch_size must be positive")
        if not 0 <= self.dropout < 1 or self.learning_rate <= 0:
            raise ValueError("dropout must be in [0, 1) and learning_rate must be positive")
        if self.eval_samples < 0:
            raise ValueError("eval_samples must be nonnegative")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("warmup_ratio must be in [0, 1)")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        if self.grad_clip < 0.0 or self.weight_decay < 0.0:
            raise ValueError("grad_clip and weight_decay must be nonnegative")


def config_from_args() -> TrainConfig:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train a text-to-KG Transformer on raw WebNLG JSONL.")
    parser.add_argument("--raw-dir", type=Path, default=defaults.raw_dir)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument(
        "--tokenizer-path", type=Path, default=defaults.tokenizer_path,
        help="Optional tokenizer.json or target .pt checkpoint to reuse vocabulary (for draft models).",
    )
    for name in ("vocab_size", "max_len", "d_model", "num_heads", "d_ff", "num_layers",
                 "batch_size", "epochs", "seed", "eval_samples"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    parser.add_argument(
        "--num-kv-heads", type=int, default=defaults.num_kv_heads,
        help="Optional KV head count for Grouped-Query Attention (GQA); must divide --num-heads (default: MHA).",
    )
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--warmup-ratio", type=float, default=defaults.warmup_ratio)
    parser.add_argument("--label-smoothing", type=float, default=defaults.label_smoothing)
    parser.add_argument("--grad-clip", type=float, default=defaults.grad_clip)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--use-rope", action="store_true", default=defaults.use_rope)
    parser.add_argument("--pre-norm", action="store_true", default=defaults.pre_norm)
    parser.add_argument(
        "--use-rmsnorm", action="store_true", default=defaults.use_rmsnorm,
        help="Replace LayerNorm with Root Mean Square Normalization (RMSNorm).",
    )
    parser.add_argument("--tie-weights", action="store_true", default=defaults.tie_weights)
    parser.add_argument("--use-copy", action="store_true", default=defaults.use_copy)
    return TrainConfig(**vars(parser.parse_args()))
