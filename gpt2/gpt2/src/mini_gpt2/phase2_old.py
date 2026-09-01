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

        # TODO 1A: register weight [out_features, in_features] and optional bias
        # [out_features] as nn.Parameters. Match nn.Linear initialization:
        # kaiming_uniform_(weight, a=sqrt(5)); initialize bias uniformly within
        # +/- 1/sqrt(in_features). Set self.bias = None when bias=False.

    def forward(self, x: Tensor) -> Tensor:
        # TODO 1B: compute x @ weight.T and add bias when present.
        raise NotImplementedError("TODO 1B: implement ScratchLinear")


class ScratchEmbedding(nn.Module):
    """A trainable lookup table with weight shape [vocab, embedding_dim]."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

        # TODO 2A: register weight [num_embeddings, embedding_dim] as an
        # nn.Parameter and initialize it with nn.init.normal_.

    def forward(self, token_ids: Tensor) -> Tensor:
        # TODO 2B: retrieve rows using ordinary tensor indexing.
        raise NotImplementedError("TODO 2B: implement ScratchEmbedding")


class ScratchLayerNorm(nn.Module):
    """Layer normalization over the final tensor dimension."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.d_model = d_model
        self.eps = eps

        # TODO 3A: register learnable weight (ones) and bias (zeros), both [C].

    def forward(self, x: Tensor) -> Tensor:
        # TODO 3B: compute mean and population variance over dim=-1, normalize,
        # then apply the learnable scale and shift. Do not call torch.var.
        raise NotImplementedError("TODO 3B: implement ScratchLayerNorm")


class ScratchGELU(nn.Module):
    """GPT-2's tanh approximation to GELU."""

    def forward(self, x: Tensor) -> Tensor:
        # TODO 4: implement
        # 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))).
        raise NotImplementedError("TODO 4: implement ScratchGELU")


class ScratchDropout(nn.Module):
    """Inverted dropout: divide kept values by (1 - p) during training."""

    def __init__(self, p: float = 0.5):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"p must be in [0, 1), got {p}")
        self.p = float(p)

    def forward(self, x: Tensor) -> Tensor:
        # TODO 5: return x unchanged during evaluation or when p=0. During
        # training, sample a mask with torch.rand_like and apply inverted scaling.
        raise NotImplementedError("TODO 5: implement ScratchDropout")


class ScratchSoftmax(nn.Module):
    """Numerically stable softmax along one dimension."""

    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        # TODO 6: subtract the maximum value before exp/sum normalization.
        raise NotImplementedError("TODO 6: implement ScratchSoftmax")


class ScratchCrossEntropy(nn.Module):
    """Mean cross-entropy from unnormalized logits, without one-hot targets."""

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        # TODO 7:
        # 1. Validate logits.shape[:-1] == targets.shape.
        # 2. Let m = logits.max(dim=-1, keepdim=True).values.
        # 3. Compute log_z = m + log(sum(exp(logits - m), keepdim=True)).
        #    Adding m back is essential: only the exponentials use shifted logits.
        # 4. Gather target logits with targets.unsqueeze(-1), then squeeze(-1).
        # 5. Return mean(log_z.squeeze(-1) - target_logits).
        raise NotImplementedError("TODO 7: implement ScratchCrossEntropy")


class ScratchTokenPositionEmbedding(nn.Module):
    """Token plus learned position embeddings using scratch primitives."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config

        # TODO 8A: create token_embedding, position_embedding, and dropout from
        # the Scratch modules above. Match the Phase 1 attribute names.

    def forward(self, input_ids: Tensor) -> Tensor:
        # TODO 8B: match TorchTokenPositionEmbedding exactly.
        raise NotImplementedError("TODO 8B: implement scratch token/position embeddings")


class ScratchCausalSelfAttention(nn.Module):
    """Causal multi-head attention built from matmul, masking, and softmax."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim

        # TODO 9A: create qkv, out_proj, attention dropout, residual dropout,
        # and softmax from Scratch modules. Register a lower-triangular boolean
        # causal mask as a buffer. A buffer follows the module's device without
        # being trainable; persistent=False keeps it out of the state_dict.

    def forward(self, x: Tensor) -> Tensor:
        # TODO 9B:
        # q, k, v: [B, H, T, D]
        # scores = q @ k.transpose(-2, -1) / sqrt(D): [B, H, T, T]
        # mask future positions, apply ScratchSoftmax and attention dropout,
        # multiply by v, join heads, then apply output projection and dropout.
        raise NotImplementedError("TODO 9B: implement scratch causal self-attention")


class ScratchMLP(nn.Module):
    """GPT-2 MLP using scratch primitives."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        # TODO 10A: create fc, activation, proj, and dropout.

    def forward(self, x: Tensor) -> Tensor:
        # TODO 10B: match TorchMLP exactly.
        raise NotImplementedError("TODO 10B: implement ScratchMLP")


class ScratchBlock(nn.Module):
    """Pre-norm transformer block using scratch primitives."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        # TODO 11A: create ln1, attention, ln2, and mlp.

    def forward(self, x: Tensor) -> Tensor:
        # TODO 11B: implement the same two residual updates as Phase 1.
        raise NotImplementedError("TODO 11B: implement ScratchBlock")


class ScratchGPT2(nn.Module):
    """Complete GPT-2 using only the scratch primitives above."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        # TODO 12A: create embeddings, blocks (with nn.ModuleList), and
        # final_layer_norm. Keep the same attribute names and state_dict layout
        # as TorchGPT2. After all modules exist, call the provided
        # initialize_gpt2_parameters(self).

    def forward(self, input_ids: Tensor) -> Tensor:
        # TODO 12B: assemble the model and tie the output projection by directly
        # multiplying by embeddings.token_embedding.weight.T.
        raise NotImplementedError("TODO 12B: implement the complete ScratchGPT2")
