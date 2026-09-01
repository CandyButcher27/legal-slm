from __future__ import annotations

import torch

from mini_gpt2.data import get_batch, load_split, load_tokenizer
from mini_gpt2.phase1 import (
    TorchCausalSelfAttention,
    TorchMLP,
    TorchTokenPositionEmbedding,
)


def test_provided_tokenizer_round_trips_unicode() -> None:
    tokenizer = load_tokenizer()
    text = "To be, or not to be? A small model can still learn."
    ids = tokenizer.encode(text)
    assert ids
    assert tokenizer.vocab_size == 1024
    assert all(0 <= token_id < tokenizer.vocab_size for token_id in ids)
    assert tokenizer.decode(ids) == text


def test_provided_data_can_form_a_next_token_batch() -> None:
    tokenizer = load_tokenizer()
    token_ids = load_split("train", tokenizer)
    inputs, targets = get_batch(token_ids, batch_size=3, context_length=16)
    assert inputs.shape == targets.shape == (3, 16)
    torch.testing.assert_close(inputs[:, 1:], targets[:, :-1])


def test_embeddings_have_expected_shape_and_position_signal(config) -> None:
    layer = TorchTokenPositionEmbedding(config)
    layer.eval()
    input_ids = torch.tensor([[3, 3, 3, 3], [4, 5, 6, 7]])
    output = layer(input_ids)

    assert output.shape == (2, 4, config.d_model)
    assert layer.token_embedding.weight.shape == (config.vocab_size, config.d_model)
    assert layer.position_embedding.weight.shape == (config.context_length, config.d_model)
    assert not torch.allclose(output[0, 0], output[0, 1]), (
        "the same token at two positions should receive different position embeddings"
    )


def test_embeddings_reject_too_long_sequence(config) -> None:
    layer = TorchTokenPositionEmbedding(config)
    input_ids = torch.zeros((1, config.context_length + 1), dtype=torch.long)
    try:
        layer(input_ids)
    except ValueError as error:
        assert "context" in str(error).lower()
    else:
        raise AssertionError("expected a clear ValueError for an overlong sequence")


def test_attention_shape(config) -> None:
    attention = TorchCausalSelfAttention(config)
    x = torch.randn(2, 7, config.d_model)
    output = attention(x)
    assert output.shape == x.shape


def test_attention_cannot_see_future_tokens(config) -> None:
    attention = TorchCausalSelfAttention(config)
    attention.eval()
    x = torch.randn(1, 7, config.d_model)
    changed_future = x.clone()
    changed_future[:, 4:] += 50.0

    original = attention(x)
    changed = attention(changed_future)
    torch.testing.assert_close(original[:, :4], changed[:, :4], atol=1e-5, rtol=1e-5)


def test_mlp_preserves_outer_shape(config) -> None:
    mlp = TorchMLP(config)
    x = torch.randn(2, 5, config.d_model)
    output = mlp(x)
    assert output.shape == x.shape
    assert mlp.fc.weight.shape == (config.d_ff, config.d_model)
    assert mlp.proj.weight.shape == (config.d_model, config.d_ff)
