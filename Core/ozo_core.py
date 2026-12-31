"""Ozo experimental recurrent core.

This is a deliberately small, inspectable research prototype, not a capable
Russian language model. It uses one recurrent latent state and one output
head. Fast adaptation is isolated from the base parameters.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Iterable

from Core.ozo_memory import OzoMemory


class OzoCore:
    CHECKPOINT_VERSION = "0.1"

    def __init__(self, vocab_size: int, hidden_size: int = 16,
                 learning_rate: float = 0.08, seed: int = 7):
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if hidden_size < 2:
            raise ValueError("hidden_size must be at least 2")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        rng = random.Random(seed)
        scale = 1.0 / math.sqrt(hidden_size)
        self.w_x = [[rng.uniform(-scale, scale) for _ in range(vocab_size)]
                    for _ in range(hidden_size)]
        self.w_h = [[rng.uniform(-scale, scale) for _ in range(hidden_size)]
                    for _ in range(hidden_size)]
        self.b_h = [0.0] * hidden_size
        self.w_o = [[rng.uniform(-scale, scale) for _ in range(hidden_size)]
                    for _ in range(vocab_size)]
        self.b_o = [0.0] * vocab_size
        self.fast_bias = [0.0] * vocab_size
        self.state = [0.0] * hidden_size
        self.memory = OzoMemory()

    def reset_state(self) -> None:
        self.state = [0.0] * self.hidden_size

    def reset_fast_state(self) -> None:
        self.fast_bias = [0.0] * self.vocab_size

    def decay_fast_state(self, factor: float = 0.95) -> None:
        if not 0.0 <= factor <= 1.0:
            raise ValueError("factor must be between 0 and 1")
        self.fast_bias = [value * factor for value in self.fast_bias]

    def _validate_tokens(self, token_ids: Iterable[int]) -> list[int]:
        tokens = list(token_ids)
        if not tokens:
            raise ValueError("token sequence cannot be empty")
        if any(not isinstance(token, int) or token < 0 or token >= self.vocab_size
               for token in tokens):
            raise ValueError("token id is outside configured vocabulary")
        return tokens

    def _step(self, token_id: int, previous: list[float]) -> tuple[list[float], list[float]]:
        hidden = []
        for i in range(self.hidden_size):
            value = self.b_h[i] + self.w_x[i][token_id]
            value += sum(self.w_h[i][j] * previous[j] for j in range(self.hidden_size))
            hidden.append(math.tanh(value))
        logits = [
            self.b_o[k] + self.fast_bias[k]
            + sum(self.w_o[k][j] * hidden[j] for j in range(self.hidden_size))
            for k in range(self.vocab_size)
        ]
        max_logit = max(logits)
        exp_values = [math.exp(value - max_logit) for value in logits]
        total = sum(exp_values)
        probabilities = [value / total for value in exp_values]
        return hidden, probabilities

    def forward(self, token_ids: Iterable[int], reset: bool = False) -> list[list[float]]:
        tokens = self._validate_tokens(token_ids)
        if reset:
            self.reset_state()
        outputs = []
        for token in tokens:
            self.state, probabilities = self._step(token, self.state)
            outputs.append(probabilities)
        return outputs

    def adapt_verified(self, token_ids: Iterable[int], target_token: int,
                       rate: float = 0.05, max_abs: float = 1.0) -> None:
        """Apply a bounded fast-state correction; base weights remain unchanged."""
        tokens = self._validate_tokens(token_ids)
        if not 0 <= target_token < self.vocab_size:
            raise ValueError("target token is outside configured vocabulary")
        if rate <= 0 or max_abs <= 0:
            raise ValueError("rate and max_abs must be positive")
        probabilities = self.forward(tokens)[-1]
        for index, probability in enumerate(probabilities):
            gradient = probability - (1.0 if index == target_token else 0.0)
            updated = self.fast_bias[index] - rate * gradient
            self.fast_bias[index] = max(-max_abs, min(max_abs, updated))

    def adapt_from_confirmed_memory(self, record_id: str,
                                    token_ids: Iterable[int], target_token: int,
                                    rate: float = 0.05, max_abs: float = 1.0) -> None:
        """Adapt fast state only when the linked memory record is confirmed."""
        record = self.memory.records.get(record_id)
        if record is None:
            raise KeyError(record_id)
        if record["status"] != "confirmed":
            raise ValueError("only confirmed memory records can drive adaptation")
        self.adapt_verified(token_ids, target_token, rate=rate, max_abs=max_abs)

    def train_sequence(self, sequence: Iterable[int]) -> float:
        """Train base parameters on one next-token sequence using full BPTT."""
        tokens = self._validate_tokens(sequence)
        if len(tokens) < 2:
            raise ValueError("training sequence must contain at least two tokens")
        previous_states = [[0.0] * self.hidden_size]
        hidden_states = []
        probabilities = []
        for token in tokens[:-1]:
            hidden, probs = self._step(token, previous_states[-1])
            hidden_states.append(hidden)
            previous_states.append(hidden)
            probabilities.append(probs)

        steps = len(probabilities)
        loss = 0.0
        output_grads = []
        for time_index, target in enumerate(tokens[1:]):
            probs = probabilities[time_index]
            loss -= math.log(max(probs[target], 1e-12))
            grad = [value / steps for value in probs]
            grad[target] -= 1.0 / steps
            output_grads.append(grad)
        loss /= steps

        grad_w_o = [[0.0] * self.hidden_size for _ in range(self.vocab_size)]
        grad_b_o = [0.0] * self.vocab_size
        grad_w_x = [[0.0] * self.vocab_size for _ in range(self.hidden_size)]
        grad_w_h = [[0.0] * self.hidden_size for _ in range(self.hidden_size)]
        grad_b_h = [0.0] * self.hidden_size
        grad_hidden = [[0.0] * self.hidden_size for _ in range(steps)]

        for t in range(steps):
            for k in range(self.vocab_size):
                g = output_grads[t][k]
                grad_b_o[k] += g
                for j in range(self.hidden_size):
                    grad_w_o[k][j] += g * hidden_states[t][j]
                    grad_hidden[t][j] += self.w_o[k][j] * g

        grad_next_raw = [0.0] * self.hidden_size
        for t in range(steps - 1, -1, -1):
            raw_grad = []
            for i in range(self.hidden_size):
                total_grad = grad_hidden[t][i]
                for j in range(self.hidden_size):
                    total_grad += self.w_h[j][i] * grad_next_raw[j]
                raw = total_grad * (1.0 - hidden_states[t][i] ** 2)
                raw_grad.append(raw)
                grad_b_h[i] += raw
                grad_w_x[i][tokens[t]] += raw
                for j in range(self.hidden_size):
                    grad_w_h[i][j] += raw * previous_states[t][j]
            grad_next_raw = raw_grad

        lr = self.learning_rate
        for k in range(self.vocab_size):
            self.b_o[k] -= lr * grad_b_o[k]
            for j in range(self.hidden_size):
                self.w_o[k][j] -= lr * grad_w_o[k][j]
        for i in range(self.hidden_size):
            self.b_h[i] -= lr * grad_b_h[i]
            for k in range(self.vocab_size):
                self.w_x[i][k] -= lr * grad_w_x[i][k]
            for j in range(self.hidden_size):
                self.w_h[i][j] -= lr * grad_w_h[i][j]
        return loss

    def save_checkpoint(self, path: str | Path) -> None:
        payload = {
            "checkpoint_version": self.CHECKPOINT_VERSION,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "learning_rate": self.learning_rate,
            "w_x": self.w_x, "w_h": self.w_h, "b_h": self.b_h,
            "w_o": self.w_o, "b_o": self.b_o,
            "fast_bias": self.fast_bias, "state": self.state,
            "memory": self.memory.to_dict(),
        }
        Path(path).write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> "OzoCore":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("checkpoint_version") != cls.CHECKPOINT_VERSION:
            raise ValueError("unsupported checkpoint version")
        core = cls(payload["vocab_size"], payload["hidden_size"], payload["learning_rate"])
        for name in ("w_x", "w_h", "b_h", "w_o", "b_o", "fast_bias", "state"):
            setattr(core, name, payload[name])
        if len(core.fast_bias) != core.vocab_size or len(core.state) != core.hidden_size:
            raise ValueError("checkpoint state dimensions do not match configuration")
        if "memory" in payload:
            core.memory = OzoMemory.from_dict(payload["memory"])
        return core
