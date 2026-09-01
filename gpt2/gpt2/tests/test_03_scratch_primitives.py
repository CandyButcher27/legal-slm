from __future__ import annotations

import ast
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from mini_gpt2.phase2 import (
    ScratchCrossEntropy,
    ScratchDropout,
    ScratchEmbedding,
    ScratchGELU,
    ScratchLayerNorm,
    ScratchLinear,
    ScratchSoftmax,
)


def _assert_registered_parameters(module: nn.Module, expected_names: set[str]) -> None:
    registered = dict(module.named_parameters())
    assert set(registered) == expected_names, (
        f"expected registered parameters {sorted(expected_names)}, "
        f"found {sorted(registered)}; trainable tensors must be nn.Parameter objects"
    )
    for name in expected_names:
        assert isinstance(getattr(module, name), nn.Parameter)


def test_scratch_linear_matches_pytorch_output_and_gradients() -> None:
    layer = ScratchLinear(5, 3, bias=True)
    _assert_registered_parameters(layer, {"weight", "bias"})
    layer_without_bias = ScratchLinear(5, 3, bias=False)
    assert layer_without_bias.bias is None, "bias=False must set self.bias to None"
    _assert_registered_parameters(layer_without_bias, {"weight"})

    weight = torch.randn(3, 5)
    bias = torch.randn(3)
    with torch.no_grad():
        layer.weight.copy_(weight)
        layer.bias.copy_(bias)

    actual_input = torch.randn(2, 4, 5, requires_grad=True)
    expected_input = actual_input.detach().clone().requires_grad_(True)
    actual = layer(actual_input)
    expected = F.linear(expected_input, weight, bias)
    torch.testing.assert_close(actual, expected)

    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(actual_input.grad, expected_input.grad)


def test_scratch_embedding_matches_indexing() -> None:
    layer = ScratchEmbedding(9, 4)
    _assert_registered_parameters(layer, {"weight"})
    weight = torch.randn(9, 4)
    with torch.no_grad():
        layer.weight.copy_(weight)
    ids = torch.tensor([[0, 8, 3], [4, 4, 1]])
    torch.testing.assert_close(layer(ids), weight[ids])


def test_scratch_layer_norm_matches_pytorch_and_gradients() -> None:
    layer = ScratchLayerNorm(6, eps=1e-5)
    _assert_registered_parameters(layer, {"weight", "bias"})
    weight = torch.randn(6)
    bias = torch.randn(6)
    with torch.no_grad():
        layer.weight.copy_(weight)
        layer.bias.copy_(bias)

    actual_input = torch.randn(2, 5, 6, requires_grad=True)
    expected_input = actual_input.detach().clone().requires_grad_(True)
    actual = layer(actual_input)
    expected = F.layer_norm(expected_input, (6,), weight, bias, 1e-5)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(actual_input.grad, expected_input.grad, atol=1e-5, rtol=1e-5)


def test_scratch_gelu_matches_tanh_approximation() -> None:
    x = torch.linspace(-5, 5, 101)
    expected = F.gelu(x, approximate="tanh")
    torch.testing.assert_close(ScratchGELU()(x), expected, atol=1e-6, rtol=1e-6)


def test_scratch_dropout_training_and_evaluation_behavior() -> None:
    dropout = ScratchDropout(0.25)
    x = torch.ones(20_000)
    dropout.eval()
    torch.testing.assert_close(dropout(x), x)

    dropout.train()
    output = dropout(x)
    kept_value = torch.tensor(1.0 / 0.75, dtype=output.dtype)
    assert torch.all((output == 0.0) | torch.isclose(output, kept_value))
    assert abs(float(output.mean()) - 1.0) < 0.03


def test_scratch_softmax_is_stable() -> None:
    x = torch.tensor([[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -1001.0]])
    actual = ScratchSoftmax(dim=-1)(x)
    expected = torch.softmax(x, dim=-1)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(dim=-1), torch.ones(2))
    assert torch.isfinite(actual).all()


def test_scratch_cross_entropy_matches_pytorch_and_gradients() -> None:
    actual_logits = (1000.0 * torch.randn(2, 3, 7)).requires_grad_(True)
    expected_logits = actual_logits.detach().clone().requires_grad_(True)
    targets = torch.randint(0, 7, (2, 3))

    actual = ScratchCrossEntropy()(actual_logits, targets)
    expected = F.cross_entropy(expected_logits.reshape(-1, 7), targets.reshape(-1))
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-5)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(actual_logits.grad, expected_logits.grad, atol=1e-5, rtol=1e-5)


def _call_name(node: ast.Call) -> str | None:
    parts: list[str] = []
    current: ast.expr = node.func
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
        return ".".join(reversed(parts))
    return None


def test_phase2_does_not_call_replaced_high_level_operations() -> None:
    phase2_path = Path(__file__).resolve().parents[1] / "src" / "mini_gpt2" / "phase2.py"
    tree = ast.parse(phase2_path.read_text(encoding="utf-8"))
    banned = {
        "nn.Linear",
        "nn.Embedding",
        "nn.LayerNorm",
        "nn.GELU",
        "nn.Dropout",
        "nn.MultiheadAttention",
        "F.linear",
        "F.embedding",
        "F.layer_norm",
        "F.gelu",
        "F.dropout",
        "F.softmax",
        "F.log_softmax",
        "F.cross_entropy",
        "F.scaled_dot_product_attention",
        "torch.softmax",
        "torch.log_softmax",
    }
    found = sorted(
        name
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        if (name := _call_name(node)) in banned
    )
    assert not found, f"Phase 2 still calls replaced operations: {found}"
