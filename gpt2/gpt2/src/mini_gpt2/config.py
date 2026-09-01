"""Shared model configuration for both phases."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class GPT2Config:
    """Configuration for the small GPT-2 used in this assignment."""

    vocab_size: int = 1024
    context_length: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 512
    dropout: float = 0.1
    layer_norm_epsilon: float = 1e-5
    bias: bool = True

    def __post_init__(self) -> None:
        integer_fields = {
            "vocab_size": self.vocab_size,
            "context_length": self.context_length,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "d_ff": self.d_ff,
        }
        for name, value in integer_fields.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.layer_norm_epsilon <= 0:
            raise ValueError("layer_norm_epsilon must be positive")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def with_updates(self, **changes: object) -> "GPT2Config":
        return replace(self, **changes)


def tiny_test_config(**changes: object) -> GPT2Config:
    """A deterministic, CPU-friendly configuration used by the public tests."""

    base = GPT2Config(
        vocab_size=41,
        context_length=12,
        d_model=24,
        n_heads=4,
        n_layers=2,
        d_ff=48,
        dropout=0.0,
    )
    return base.with_updates(**changes)

