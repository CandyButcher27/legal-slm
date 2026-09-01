from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from mini_gpt2.config import GPT2Config
from mini_gpt2.phase1 import TorchBlock, TorchCrossEntropyLoss, TorchGPT2


class _Scale(nn.Module):
    def __init__(self, factor: float):
        super().__init__()
        self.factor = factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.factor * x


def test_zero_sublayers_make_block_an_identity(config) -> None:
    block = TorchBlock(config)
    block.eval()
    with torch.no_grad():
        for parameter in block.attention.parameters():
            parameter.zero_()
        for parameter in block.mlp.parameters():
            parameter.zero_()

    x = torch.randn(2, 6, config.d_model)
    torch.testing.assert_close(block(x), x)


def test_block_uses_two_distinct_pre_norms(config) -> None:
    block = TorchBlock(config)
    assert block.ln1 is not block.ln2, "create two separate LayerNorm modules"

    # Replacing the learned submodules with simple functions makes the expected
    # residual wiring exact: x + 2x = 3x, then 3x + 3(3x) = 12x.
    block.ln1 = _Scale(2.0)
    block.attention = nn.Identity()
    block.ln2 = _Scale(3.0)
    block.mlp = nn.Identity()
    x = torch.randn(2, 6, config.d_model)
    torch.testing.assert_close(
        block(x),
        12.0 * x,
        msg="use x = x + attention(ln1(x)), then x = x + mlp(ln2(x))",
    )


def test_full_model_shape_and_no_separate_output_weight(config) -> None:
    model = TorchGPT2(config)
    input_ids = torch.randint(0, config.vocab_size, (3, 8))
    logits = model(input_ids)
    assert logits.shape == (3, 8, config.vocab_size)
    assert isinstance(model.blocks, nn.ModuleList), (
        "store transformer blocks in nn.ModuleList so PyTorch registers them"
    )
    vocabulary_sized_parameters = [
        name
        for name, parameter in model.named_parameters()
        if config.vocab_size in parameter.shape
    ]
    assert vocabulary_sized_parameters == ["embeddings.token_embedding.weight"], (
        "the token embedding must be the only vocabulary-sized parameter; "
        "reuse it for output logits instead of creating a projection weight or bias"
    )
    embedding_std = float(model.embeddings.token_embedding.weight.detach().std())
    assert 0.015 < embedding_std < 0.025, (
        "call the provided initialize_gpt2_parameters(self) after constructing the full model"
    )


def test_full_model_rejects_overlong_context(config) -> None:
    model = TorchGPT2(config)
    input_ids = torch.zeros((1, config.context_length + 1), dtype=torch.long)
    with pytest.raises(ValueError, match="(?i)context"):
        model(input_ids)


def test_phase1_loss_matches_pytorch() -> None:
    logits = torch.randn(2, 4, 11, requires_grad=True)
    targets = torch.randint(0, 11, (2, 4))
    expected = F.cross_entropy(logits.reshape(-1, 11), targets.reshape(-1))
    actual = TorchCrossEntropyLoss()(logits, targets)
    torch.testing.assert_close(actual, expected)


@pytest.mark.slow
def test_phase1_can_overfit_one_fixed_batch() -> None:
    config = GPT2Config(
        vocab_size=13,
        context_length=6,
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_ff=32,
        dropout=0.0,
    )
    model = TorchGPT2(config)
    loss_fn = TorchCrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0.0)
    inputs = torch.tensor([[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]])
    targets = (inputs + 1) % config.vocab_size

    with torch.no_grad():
        initial = float(loss_fn(model(inputs), targets))
    for _ in range(60):
        loss = loss_fn(model(inputs), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    final = float(loss_fn(model(inputs), targets).detach())
    assert final < 0.55 * initial, f"expected clear learning, but loss changed {initial:.3f} -> {final:.3f}"
