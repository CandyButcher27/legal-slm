from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mini_gpt2.config import tiny_test_config  # noqa: E402


@pytest.fixture(autouse=True)
def deterministic_seed() -> None:
    torch.manual_seed(1234)


@pytest.fixture
def config():
    return tiny_test_config()

