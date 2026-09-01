"""A complete byte-level BPE tokenizer supplied with the assignment.

Students are not expected to edit this file. The implementation deliberately
uses a small, readable merge format instead of an external tokenizer library.
Every UTF-8 byte is in the base vocabulary, so encoding never produces an
unknown token.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


class ByteBPETokenizer:
    """Byte-level BPE with a fixed, pre-trained merge table."""

    def __init__(self, merges: list[tuple[int, int]], eot_token_id: int):
        self.merges = list(merges)
        self.eot_token_id = int(eot_token_id)

        self._merge_ranks: dict[tuple[int, int], int] = {}
        self._merge_ids: dict[tuple[int, int], int] = {}
        self._token_bytes: dict[int, bytes] = {index: bytes([index]) for index in range(256)}

        for rank, pair in enumerate(self.merges):
            new_id = 256 + rank
            left, right = pair
            if left not in self._token_bytes or right not in self._token_bytes:
                raise ValueError(f"merge {pair} references a token that does not exist yet")
            self._merge_ranks[pair] = rank
            self._merge_ids[pair] = new_id
            self._token_bytes[new_id] = self._token_bytes[left] + self._token_bytes[right]

        expected_eot = 256 + len(self.merges)
        if self.eot_token_id != expected_eot:
            raise ValueError(
                f"eot_token_id must be {expected_eot} for this merge table, got {self.eot_token_id}"
            )

    @classmethod
    def from_file(cls, path: str | Path) -> "ByteBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("type") != "byte_bpe" or payload.get("version") != 1:
            raise ValueError("unsupported tokenizer format")
        merges = [tuple(map(int, pair)) for pair in payload["merges"]]
        return cls(merges=merges, eot_token_id=int(payload["eot_token_id"]))

    @property
    def vocab_size(self) -> int:
        return self.eot_token_id + 1

    def encode(self, text: str, *, add_eot: bool = False) -> list[int]:
        token_ids = list(text.encode("utf-8"))

        while len(token_ids) > 1:
            candidates = {
                (token_ids[index], token_ids[index + 1])
                for index in range(len(token_ids) - 1)
                if (token_ids[index], token_ids[index + 1]) in self._merge_ranks
            }
            if not candidates:
                break

            best_pair = min(candidates, key=self._merge_ranks.__getitem__)
            merged_id = self._merge_ids[best_pair]
            merged: list[int] = []
            index = 0
            while index < len(token_ids):
                if (
                    index + 1 < len(token_ids)
                    and token_ids[index] == best_pair[0]
                    and token_ids[index + 1] == best_pair[1]
                ):
                    merged.append(merged_id)
                    index += 2
                else:
                    merged.append(token_ids[index])
                    index += 1
            token_ids = merged

        if add_eot:
            token_ids.append(self.eot_token_id)
        return token_ids

    def decode(self, token_ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        pieces: list[bytes] = []
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id == self.eot_token_id and skip_special_tokens:
                continue
            if token_id == self.eot_token_id:
                pieces.append(b"<|endoftext|>")
            elif token_id in self._token_bytes:
                pieces.append(self._token_bytes[token_id])
            else:
                raise ValueError(f"token id {token_id} is outside the vocabulary")
        return b"".join(pieces).decode("utf-8", errors="replace")

