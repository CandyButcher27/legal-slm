"""Provided GPT-2 parameter initialization shared by both phases."""

from __future__ import annotations

import torch
from torch import nn


@torch.no_grad()
def initialize_gpt2_parameters(model: nn.Module, std: float = 0.02) -> None:
    """Apply GPT-2-style initialization without depending on layer classes.

    Matrix-shaped weights receive N(0, std), normalization scales receive one,
    and all one-dimensional biases receive zero. Students may treat this helper
    as supplied infrastructure; initialization is not a TODO in this assignment.
    """

    for name, parameter in model.named_parameters():
        if name.endswith("weight") and parameter.ndim >= 2:
            parameter.normal_(mean=0.0, std=std)
        elif name.endswith("weight"):
            parameter.fill_(1.0)
        elif name.endswith("bias"):
            parameter.zero_()

