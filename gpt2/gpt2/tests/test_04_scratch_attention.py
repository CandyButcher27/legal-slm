from __future__ import annotations

import pytest
import torch

from mini_gpt2.phase1 import (
    TorchBlock,
    TorchCausalSelfAttention,
    TorchMLP,
    TorchTokenPositionEmbedding,
)
from mini_gpt2.phase2 import (
    ScratchBlock,
    ScratchCausalSelfAttention,
    ScratchMLP,
    ScratchTokenPositionEmbedding,
)


def test_scratch_token_position_embedding_matches_phase1(config) -> None:
    native = TorchTokenPositionEmbedding(config).eval()
    scratch = ScratchTokenPositionEmbedding(config).eval()
    scratch.load_state_dict(native.state_dict(), strict=True)
    input_ids = torch.tensor([[1, 1, 1, 1], [2, 5, 8, 13]])
    torch.testing.assert_close(scratch(input_ids), native(input_ids))


def test_scratch_token_position_embedding_rejects_too_long_sequence(config) -> None:
    layer = ScratchTokenPositionEmbedding(config)
    input_ids = torch.zeros((1, config.context_length + 1), dtype=torch.long)
    with pytest.raises(ValueError, match="(?i)context"):
        layer(input_ids)


def test_scratch_attention_matches_phase1(config) -> None:
    native = TorchCausalSelfAttention(config).eval()
    scratch = ScratchCausalSelfAttention(config).eval()
    scratch.load_state_dict(native.state_dict(), strict=True)
    x = torch.randn(2, 7, config.d_model)
    torch.testing.assert_close(scratch(x), native(x), atol=1e-5, rtol=1e-5)


def test_scratch_attention_gradients_match_phase1(config) -> None:
    native = TorchCausalSelfAttention(config).eval()
    scratch = ScratchCausalSelfAttention(config).eval()
    scratch.load_state_dict(native.state_dict(), strict=True)

    native_input = torch.randn(2, 6, config.d_model, requires_grad=True)
    scratch_input = native_input.detach().clone().requires_grad_(True)
    native(native_input).square().mean().backward()
    scratch(scratch_input).square().mean().backward()

    torch.testing.assert_close(scratch_input.grad, native_input.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        scratch.qkv.weight.grad,
        native.qkv.weight.grad,
        atol=1e-5,
        rtol=1e-5,
    )


def test_scratch_attention_is_causal(config) -> None:
    attention = ScratchCausalSelfAttention(config).eval()
    x = torch.randn(1, 8, config.d_model)
    changed = x.clone()
    changed[:, 5:] -= 100.0
    torch.testing.assert_close(attention(x)[:, :5], attention(changed)[:, :5], atol=1e-5, rtol=1e-5)


def test_scratch_mlp_matches_phase1(config) -> None:
    native = TorchMLP(config).eval()
    scratch = ScratchMLP(config).eval()
    scratch.load_state_dict(native.state_dict(), strict=True)
    x = torch.randn(2, 6, config.d_model)
    torch.testing.assert_close(scratch(x), native(x), atol=1e-5, rtol=1e-5)


def test_scratch_block_matches_phase1(config) -> None:
    native = TorchBlock(config).eval()
    scratch = ScratchBlock(config).eval()
    scratch.load_state_dict(native.state_dict(), strict=True)
    x = torch.randn(2, 6, config.d_model)
    torch.testing.assert_close(scratch(x), native(x), atol=1e-5, rtol=1e-5)
