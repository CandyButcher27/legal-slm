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

        # TODO 1A: create token_embedding, position_embedding, and dropout.
        # Use the attribute names written above so later tests can find them.

    def forward(self, input_ids: Tensor) -> Tensor:
        # TODO 1B:
        # 1. Validate that input_ids has shape [B, T] and T <= context_length.
        # 2. Create position ids [0, 1, ..., T-1] on the same device.
        # 3. Look up both embeddings, add them, and apply dropout.
        raise NotImplementedError("TODO 1B: implement token and position embeddings")


class TorchCausalSelfAttention(nn.Module):
    """GPT-2 causal multi-head self-attention using PyTorch SDPA.

    Input and output: [B, T, C]
    """

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim

        # TODO 2A: create these modules:
        # qkv: Linear(C, 3C), out_proj: Linear(C, C), resid_dropout: Dropout.

    def forward(self, x: Tensor) -> Tensor:
        # TODO 2B:
        # 1. Project once, then split into q, k, and v.
        # 2. Reshape each from [B, T, C] to [B, n_heads, T, head_dim].
        # 3. Call F.scaled_dot_product_attention with is_causal=True.
        # 4. During evaluation, pass dropout_p=0.0.
        # 5. Join the heads, apply out_proj, then resid_dropout.
        raise NotImplementedError("TODO 2B: implement PyTorch causal self-attention")


class TorchMLP(nn.Module):
    """GPT-2 feed-forward network: C -> d_ff -> C."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config

        # TODO 3A: create fc, activation, proj, and dropout.
        # Use nn.GELU(approximate="tanh") for GPT-2's GELU approximation.

    def forward(self, x: Tensor) -> Tensor:
        # TODO 3B: apply fc -> activation -> proj -> dropout.
        raise NotImplementedError("TODO 3B: implement the GPT-2 MLP")


class TorchBlock(nn.Module):
    """A pre-norm GPT-2 transformer block."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config

        # TODO 4A: create ln1, attention, ln2, and mlp.

    def forward(self, x: Tensor) -> Tensor:
        # TODO 4B: implement both pre-norm residual updates:
        # x = x + attention(ln1(x))
        # x = x + mlp(ln2(x))
        raise NotImplementedError("TODO 4B: implement the transformer block")


class TorchGPT2(nn.Module):
    """A small decoder-only GPT-2 language model."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config

        # TODO 5A: create embeddings, blocks (an nn.ModuleList), and
        # final_layer_norm. Do not create a separate output weight matrix.
        # After all modules exist, call the provided
        # initialize_gpt2_parameters(self) helper.

    def forward(self, input_ids: Tensor) -> Tensor:
        # TODO 5B:
        # 1. Embed the input.
        # 2. Pass it through every block and the final LayerNorm.
        # 3. Project to vocabulary logits with F.linear. Pass the untransposed
        #    token_embedding weight [V, C]; F.linear transposes it internally.
        raise NotImplementedError("TODO 5B: implement the full GPT-2 forward pass")


class TorchCrossEntropyLoss(nn.Module):
    """Next-token cross-entropy using PyTorch's stable implementation."""

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        # TODO 6: flatten every non-vocabulary dimension and call
        # F.cross_entropy. logits is [..., V]; targets is [...].
        raise NotImplementedError("TODO 6: implement Phase 1 cross-entropy")
