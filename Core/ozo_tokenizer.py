"""Reversible UTF-8 byte tokenizer used as Ozo's first text-input baseline.

This tokenizer is deliberately vocabulary-free: token IDs are stable across
runs and arbitrary valid Unicode text can be reconstructed without UNK loss.
It is not a semantic or subword tokenizer.
"""
from __future__ import annotations

from collections.abc import Iterable


class OzoTokenizer:
    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3
    BYTE_OFFSET = 4
    VOCAB_SIZE = BYTE_OFFSET + 256

    def encode(self, text: str) -> list[int]:
        """Encode text as stable UTF-8 byte-token IDs without normalization."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return [self.BYTE_OFFSET + value for value in text.encode("utf-8")]

    def decode(self, token_ids: Iterable[int]) -> str:
        """Decode byte-token IDs; reject control IDs and invalid UTF-8."""
        values = list(token_ids)
        decoded = bytearray()
        for token_id in values:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise ValueError("token IDs must be integers")
            if not self.BYTE_OFFSET <= token_id < self.VOCAB_SIZE:
                raise ValueError("token ID is not a UTF-8 byte token")
            decoded.append(token_id - self.BYTE_OFFSET)
        try:
            return decoded.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("token sequence is not valid UTF-8") from error

    @property
    def vocab_size(self) -> int:
        return self.VOCAB_SIZE
