from __future__ import annotations

import pytest
import torch

from mini_gpt2.config import GPT2Config
from mini_gpt2.phase1 import TorchCrossEntropyLoss, TorchGPT2
from mini_gpt2.phase2 import ScratchCrossEntropy, ScratchGPT2


def test_full_scratch_model_matches_phase1(config) -> None:
    native = TorchGPT2(config).eval()
    scratch = ScratchGPT2(config).eval()
    scratch.load_state_dict(native.state_dict(), strict=True)
    input_ids = torch.randint(0, config.vocab_size, (2, 9))
    torch.testing.assert_close(scratch(input_ids), native(input_ids), atol=1e-4, rtol=1e-4)


def test_full_loss_and_parameter_gradients_match(config) -> None:
    native = TorchGPT2(config).eval()
    scratch = ScratchGPT2(config).eval()
    scratch.load_state_dict(native.state_dict(), strict=True)
    input_ids = torch.randint(0, config.vocab_size, (2, 8))
    targets = torch.randint(0, config.vocab_size, (2, 8))

    native_loss = TorchCrossEntropyLoss()(native(input_ids), targets)
    scratch_loss = ScratchCrossEntropy()(scratch(input_ids), targets)
    torch.testing.assert_close(scratch_loss, native_loss, atol=1e-5, rtol=1e-5)
    native_loss.backward()
    scratch_loss.backward()

    native_parameters = dict(native.named_parameters())
    scratch_parameters = dict(scratch.named_parameters())
    assert native_parameters.keys() == scratch_parameters.keys()
    for name in native_parameters:
        torch.testing.assert_close(
            scratch_parameters[name].grad,
            native_parameters[name].grad,
            atol=2e-4,
            rtol=2e-4,
            msg=lambda message, name=name: f"gradient mismatch for {name}: {message}",
        )


def test_scratch_model_rejects_overlong_context(config) -> None:
    model = ScratchGPT2(config)
    input_ids = torch.zeros((1, config.context_length + 1), dtype=torch.long)
    with pytest.raises(ValueError, match="(?i)context"):
        model(input_ids)


@pytest.mark.slow
def test_scratch_model_can_overfit_one_fixed_batch() -> None:
    config = GPT2Config(
        vocab_size=13,
        context_length=6,
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_ff=32,
        dropout=0.0,
    )
    model = ScratchGPT2(config)
    loss_fn = ScratchCrossEntropy()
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

