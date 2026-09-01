"""Complete offline data helpers supplied with the assignment."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from .tokenizer import ByteBPETokenizer


def assignment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_data_dir() -> Path:
    return assignment_root() / "data"


def load_tokenizer(data_dir: str | Path | None = None) -> ByteBPETokenizer:
    directory = Path(data_dir) if data_dir is not None else default_data_dir()
    return ByteBPETokenizer.from_file(directory / "tokenizer.json")


def load_split(
    split: str,
    tokenizer: ByteBPETokenizer | None = None,
    data_dir: str | Path | None = None,
) -> Tensor:
    if split not in {"train", "valid"}:
        raise ValueError("split must be 'train' or 'valid'")
    directory = Path(data_dir) if data_dir is not None else default_data_dir()
    tokenizer = tokenizer or load_tokenizer(directory)
    text = (directory / f"{split}.txt").read_text(encoding="utf-8")
    return torch.tensor(tokenizer.encode(text, add_eot=True), dtype=torch.long)


def get_batch(
    token_ids: Tensor,
    *,
    batch_size: int,
    context_length: int,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample next-token training examples from a one-dimensional token stream."""

    if token_ids.ndim != 1:
        raise ValueError(f"token_ids must be one-dimensional, got {tuple(token_ids.shape)}")
    if batch_size <= 0 or context_length <= 0:
        raise ValueError("batch_size and context_length must be positive")
    maximum_start = token_ids.numel() - context_length - 1
    if maximum_start < 0:
        raise ValueError(
            f"need at least {context_length + 1} tokens, found {token_ids.numel()}"
        )

    starts = torch.randint(
        0,
        maximum_start + 1,
        (batch_size,),
        generator=generator,
    )
    inputs = torch.stack([token_ids[start : start + context_length] for start in starts.tolist()])
    targets = torch.stack(
        [token_ids[start + 1 : start + context_length + 1] for start in starts.tolist()]
    )
    return inputs.to(device), targets.to(device)

