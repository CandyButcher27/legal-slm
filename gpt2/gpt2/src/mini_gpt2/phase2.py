"""Phase 2: rebuild GPT-2 primitives from simple PyTorch tensor operations.

Keep the public class and attribute names unchanged. You may use nn.Module,
nn.Parameter, nn.ModuleList, autograd, initialization helpers, indexing,
reshape/transpose, reductions, elementary functions, random tensors, and matrix
multiplication.

Do not call high-level implementations of the components you are rebuilding:
nn.Linear, nn.Embedding, nn.LayerNorm, nn.GELU, nn.Dropout,
nn.MultiheadAttention, F.linear, F.embedding, F.layer_norm, F.gelu, F.dropout,
F.softmax, F.log_softmax, F.cross_entropy,
F.scaled_dot_product_attention, torch.softmax, or torch.log_softmax.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .config import GPT2Config
from .initialization import initialize_gpt2_parameters


class ScratchLinear(nn.Module):
    """A trainable affine transformation with weight shape [out, in]."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            bound = 1.0 / math.sqrt(in_features)
            self.bias = nn.Parameter(torch.empty(out_features).uniform_(-bound, bound))
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        output = x @ self.weight.transpose(-2, -1)
        if self.bias is not None:
            output = output + self.bias
        return output


class ScratchEmbedding(nn.Module):
    """A trainable lookup table with weight shape [vocab, embedding_dim]."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        nn.init.normal_(self.weight)

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.weight[token_ids]


class ScratchLayerNorm(nn.Module):
    """Layer normalization over the final tensor dimension."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.d_model = d_model
        self.eps = eps

        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        centered = x - mean
        # Population variance: divide by C, not C - 1.
        variance = (centered * centered).mean(dim=-1, keepdim=True)
        normalized = centered / torch.sqrt(variance + self.eps)
        return normalized * self.weight + self.bias


class ScratchGELU(nn.Module):
    """GPT-2's tanh approximation to GELU."""

    def forward(self, x: Tensor) -> Tensor:
        inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)
        return 0.5 * x * (1.0 + torch.tanh(inner))


class ScratchDropout(nn.Module):
    """Inverted dropout: divide kept values by (1 - p) during training."""

    def __init__(self, p: float = 0.5):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"p must be in [0, 1), got {p}")
        self.p = float(p)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep = (torch.rand_like(x) >= self.p).to(x.dtype)
        return x * keep / (1.0 - self.p)


class ScratchSoftmax(nn.Module):
    """Numerically stable softmax along one dimension."""

    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        maximum = x.max(dim=self.dim, keepdim=True).values
        exponentials = torch.exp(x - maximum)
        return exponentials / exponentials.sum(dim=self.dim, keepdim=True)


class ScratchCrossEntropy(nn.Module):
    """Mean cross-entropy from unnormalized logits, without one-hot targets."""

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        if logits.shape[:-1] != targets.shape:
            raise ValueError(
                f"logits leading shape {tuple(logits.shape[:-1])} must match "
                f"targets shape {tuple(targets.shape)}"
            )

        maximum = logits.max(dim=-1, keepdim=True).values
        # Only the exponentials use shifted logits; adding m back restores log-sum-exp.
        log_z = maximum + torch.log(torch.exp(logits - maximum).sum(dim=-1, keepdim=True))
        target_logits = logits.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        return (log_z.squeeze(-1) - target_logits).mean()


class ScratchTokenPositionEmbedding(nn.Module):
    """Token plus learned position embeddings using scratch primitives."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config

        self.token_embedding = ScratchEmbedding(config.vocab_size, config.d_model)
        self.position_embedding = ScratchEmbedding(config.context_length, config.d_model)
        self.dropout = ScratchDropout(config.dropout)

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


class ScratchCausalSelfAttention(nn.Module):
    """Causal multi-head attention built from matmul, masking, and softmax."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim

        self.qkv = ScratchLinear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.out_proj = ScratchLinear(config.d_model, config.d_model, bias=config.bias)
        self.attn_dropout = ScratchDropout(config.dropout)
        self.resid_dropout = ScratchDropout(config.dropout)
        self.softmax = ScratchSoftmax(dim=-1)

        # True means visible. The buffer follows the module's device but stays
        # untrained; persistent=False keeps it out of the state_dict.
        causal_mask = torch.ones(
            config.context_length, config.context_length, dtype=torch.bool
        ).tril()
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, seq_len, d_model = x.shape

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # [B, T, C] -> [B, T, H, D] -> [B, H, T, D]
        q = q.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # [B, H, T, D] @ [B, H, D, T] -> [B, H, T, T]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        visible = self.causal_mask[:seq_len, :seq_len]
        scores = scores.masked_fill(~visible, float("-inf"))

        weights = self.attn_dropout(self.softmax(scores))
        context = weights @ v  # [B, H, T, D]

        # [B, H, T, D] -> [B, T, H, D] -> [B, T, C]
        context = context.transpose(1, 2).contiguous().view(batch, seq_len, d_model)
        return self.resid_dropout(self.out_proj(context))


class ScratchMLP(nn.Module):
    """GPT-2 MLP using scratch primitives."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config

        self.fc = ScratchLinear(config.d_model, config.d_ff, bias=config.bias)
        self.activation = ScratchGELU()
        self.proj = ScratchLinear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = ScratchDropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.proj(self.activation(self.fc(x))))


class ScratchBlock(nn.Module):
    """Pre-norm transformer block using scratch primitives."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config

        self.ln1 = ScratchLayerNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.attention = ScratchCausalSelfAttention(config)
        self.ln2 = ScratchLayerNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.mlp = ScratchMLP(config)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class ScratchGPT2(nn.Module):
    """Complete GPT-2 using only the scratch primitives above."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config

        self.embeddings = ScratchTokenPositionEmbedding(config)
        self.blocks = nn.ModuleList([ScratchBlock(config) for _ in range(config.n_layers)])
        self.final_layer_norm = ScratchLayerNorm(config.d_model, eps=config.layer_norm_epsilon)

        initialize_gpt2_parameters(self)

    def forward(self, input_ids: Tensor) -> Tensor:
        hidden = self.embeddings(input_ids)
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.final_layer_norm(hidden)
        # Tied weights: [B, T, C] @ [C, V] -> [B, T, V]
        return hidden @ self.embeddings.token_embedding.weight.transpose(-2, -1)
