"""Raw byte-level diagnostics for Ozo autoregressive next-token output."""
from __future__ import annotations

import math
from typing import Any

from Core.ozo_core import OzoCore
from Core.ozo_tokenizer import OzoTokenizer


def inspect_next_byte(core: OzoCore, tokenizer: OzoTokenizer,
                      prompt: str, target: str, top_k: int = 5) -> dict[str, Any]:
    """Inspect one target byte without decoding away the selected token ID."""
    if not isinstance(core, OzoCore) or not isinstance(tokenizer, OzoTokenizer):
        raise ValueError("core and tokenizer must be Ozo instances")
    if core.vocab_size != tokenizer.vocab_size:
        raise ValueError("core vocabulary must match tokenizer vocabulary")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt must be a non-empty string")
    target_ids = tokenizer.encode(target)
    if len(target_ids) != 1:
        raise ValueError("target must encode to exactly one UTF-8 byte")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    original_state = core.state[:]
    try:
        probabilities = core.forward(tokenizer.encode(prompt), reset=True)[-1]
        ranked_ids = sorted(
            range(core.vocab_size),
            key=probabilities.__getitem__,
            reverse=True,
        )[:top_k]
        predicted_id = ranked_ids[0]
        target_id = target_ids[0]
        predicted_byte = predicted_id - tokenizer.BYTE_OFFSET
        target_byte = target_id - tokenizer.BYTE_OFFSET
        return {
            "prompt": prompt,
            "target": target,
            "target_token_id": target_id,
            "target_byte_hex": f"0x{target_byte:02X}",
            "target_probability": probabilities[target_id],
            "target_nll": -math.log(max(probabilities[target_id], 1e-12)),
            "predicted_token_id": predicted_id,
            "predicted_byte_hex": f"0x{predicted_byte:02X}",
            "predicted_text": bytes([predicted_byte]).decode(
                "utf-8", errors="replace"
            ),
            "byte_exact_match": predicted_id == target_id,
            "target_rank": next(
                (index + 1 for index, token_id in enumerate(
                    sorted(range(core.vocab_size),
                           key=probabilities.__getitem__, reverse=True)
                ) if token_id == target_id),
                None,
            ),
            "top_k": [
                {
                    "token_id": token_id,
                    "byte_hex": f"0x{token_id - tokenizer.BYTE_OFFSET:02X}",
                    "probability": probabilities[token_id],
                }
                for token_id in ranked_ids
            ],
        }
    finally:
        core.state = original_state
