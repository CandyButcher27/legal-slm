#!/usr/bin/env python3
"""Run a short, deliberately small next-token training demonstration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_gpt2.config import GPT2Config  # noqa: E402
from mini_gpt2.data import get_batch, load_split, load_tokenizer  # noqa: E402
from mini_gpt2.generation import greedy_generate  # noqa: E402
from mini_gpt2.phase1 import TorchCrossEntropyLoss, TorchGPT2  # noqa: E402
from mini_gpt2.phase2 import ScratchCrossEntropy, ScratchGPT2  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, choices=(1, 2), default=1)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--prompt", default="To be")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps <= 0:
        raise ValueError("--steps must be positive")

    torch.manual_seed(7)
    device = torch.device(args.device)
    tokenizer = load_tokenizer()
    tokens = load_split("train", tokenizer)
    config = GPT2Config(vocab_size=tokenizer.vocab_size)

    if args.phase == 1:
        model = TorchGPT2(config).to(device)
        loss_fn = TorchCrossEntropyLoss()
    else:
        model = ScratchGPT2(config).to(device)
        loss_fn = ScratchCrossEntropy()

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    generator = torch.Generator().manual_seed(11)
    first_loss: float | None = None

    model.train()
    for step in range(1, args.steps + 1):
        inputs, targets = get_batch(
            tokens,
            batch_size=args.batch_size,
            context_length=config.context_length,
            device=device,
            generator=generator,
        )
        logits = model(inputs)
        loss = loss_fn(logits, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if first_loss is None:
            first_loss = float(loss.detach())
        if step == 1 or step % max(1, args.steps // 5) == 0 or step == args.steps:
            print(f"step {step:4d}/{args.steps}: loss={float(loss.detach()):.4f}")

    final_loss = float(loss.detach())
    print(f"loss change: {first_loss:.4f} -> {final_loss:.4f}")

    prompt_ids = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
    output_ids = greedy_generate(
        model,
        prompt_ids,
        max_new_tokens=40,
        context_length=config.context_length,
    )
    print("\nsample (quality is not graded):")
    print(tokenizer.decode(output_ids[0].tolist()))

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"phase": args.phase, "config": config.__dict__, "model": model.state_dict()},
            args.save,
        )
        print(f"saved checkpoint to {args.save}")


if __name__ == "__main__":
    main()

