"""Phase 1: assemble GPT-2 from standard PyTorch components.

Work through the TODOs in numerical order. The signatures and attribute names
are part of the public test contract; keep them unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import GPT2Config
from .initialization import initialize_gpt2_parameters


class TorchTokenPositionEmbedding(nn.Module):
    """Add learned token and position embeddings.

    Input:  input_ids [B, T]
    Output: hidden states [B, T, C]
    """

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must have shape [B, T], got {tuple(input_ids.shape)}")
        _, seq_len = input_ids.shape
        if seq_len > self.config.context_length:
            raise ValueError(
                f"sequence length {seq_len} exceeds the model context length "
                f"{self.config.context_length}"
            )

        positions = torch.arange(seq_len, device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        return self.dropout(hidden)


class TorchCausalSelfAttention(nn.Module):
    """GPT-2 causal multi-head self-attention using PyTorch SDPA.

    Input and output: [B, T, C]
    """

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim

        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        batch, seq_len, d_model = x.shape

        # One projection, then three [B, T, C] views of it.
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # [B, T, C] -> [B, T, H, D] -> [B, H, T, D]
        q = q.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        dropout_p = self.config.dropout if self.training else 0.0
        attention = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)

        # [B, H, T, D] -> [B, T, H, D] -> [B, T, C]
        attention = attention.transpose(1, 2).contiguous().view(batch, seq_len, d_model)
        return self.resid_dropout(self.out_proj(attention))


class TorchMLP(nn.Module):
    """GPT-2 feed-forward network: C -> d_ff -> C."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config

        self.fc = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.activation = nn.GELU(approximate="tanh")
        self.proj = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.proj(self.activation(self.fc(x))))


class TorchBlock(nn.Module):
    """A pre-norm GPT-2 transformer block."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config

        self.ln1 = nn.LayerNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.attention = TorchCausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.mlp = TorchMLP(config)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TorchGPT2(nn.Module):
    """A small decoder-only GPT-2 language model."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config

        self.embeddings = TorchTokenPositionEmbedding(config)
        self.blocks = nn.ModuleList([TorchBlock(config) for _ in range(config.n_layers)])
        self.final_layer_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_epsilon)

        initialize_gpt2_parameters(self)

    def forward(self, input_ids: Tensor) -> Tensor:
        hidden = self.embeddings(input_ids)
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.final_layer_norm(hidden)
        # Tied weights: the [V, C] embedding matrix doubles as the output projection.
        return F.linear(hidden, self.embeddings.token_embedding.weight)


class TorchCrossEntropyLoss(nn.Module):
    """Next-token cross-entropy using PyTorch's stable implementation."""

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        vocab_size = logits.shape[-1]
        return F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))
