#!/usr/bin/env python3
"""Generate greedily from a completed Phase 1 or Phase 2 model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_gpt2.config import GPT2Config  # noqa: E402
from mini_gpt2.data import load_tokenizer  # noqa: E402
from mini_gpt2.generation import greedy_generate  # noqa: E402
from mini_gpt2.phase1 import TorchGPT2  # noqa: E402
from mini_gpt2.phase2 import ScratchGPT2  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, choices=(1, 2), default=1)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--prompt", default="To be")
    parser.add_argument("--tokens", type=int, default=60)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = load_tokenizer()
    config = GPT2Config(vocab_size=tokenizer.vocab_size)
    model = (TorchGPT2(config) if args.phase == 1 else ScratchGPT2(config)).to(args.device)

    if args.checkpoint is not None:
        payload = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
        if int(payload["phase"]) != args.phase:
            raise ValueError("checkpoint phase does not match --phase")
        model.load_state_dict(payload["model"])
    else:
        print("No checkpoint supplied: output comes from random weights.")

    prompt = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=args.device)
    generated = greedy_generate(
        model,
        prompt,
        max_new_tokens=args.tokens,
        context_length=config.context_length,
    )
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()

