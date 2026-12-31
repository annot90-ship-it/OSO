"""Small supervised next-byte training loop for the experimental Ozo core.

Training updates base parameters in memory only. Checkpoint persistence is an
explicit caller action after reviewing the returned validation metrics.
"""
from __future__ import annotations

import math
from typing import Any

from Core.ozo_core import OzoCore
from Core.ozo_generation import OzoTextGenerator
from Core.ozo_learning import OzoLearningSet
from Core.ozo_tokenizer import OzoTokenizer


class OzoTrainingSession:
    """Train on the training split and reject runs that worsen held-out loss."""

    BASE_PARAMETERS = ("w_x", "w_h", "b_h", "w_o", "b_o")

    def __init__(self, core: OzoCore, learning_set: OzoLearningSet,
                 tokenizer: OzoTokenizer | None = None):
        if not isinstance(core, OzoCore):
            raise ValueError("core must be an OzoCore instance")
        if not isinstance(learning_set, OzoLearningSet):
            raise ValueError("learning_set must be an OzoLearningSet instance")
        self.core = core
        self.learning_set = learning_set
        self.tokenizer = tokenizer or OzoTokenizer()
        if core.vocab_size != self.tokenizer.vocab_size:
            raise ValueError("core vocabulary must match tokenizer vocabulary")

    @staticmethod
    def _copy_parameters(core: OzoCore) -> dict[str, Any]:
        snapshot = {}
        for name in OzoTrainingSession.BASE_PARAMETERS:
            value = getattr(core, name)
            snapshot[name] = ([row[:] for row in value]
                              if value and isinstance(value[0], list)
                              else value[:])
        return snapshot

    @staticmethod
    def _restore_parameters(core: OzoCore, snapshot: dict[str, Any]) -> None:
        for name, value in snapshot.items():
            setattr(core, name, ([row[:] for row in value]
                                 if value and isinstance(value[0], list)
                                 else value[:]))

    def _validation_loss(self) -> float:
        original_state = self.core.state[:]
        total_loss = 0.0
        total_tokens = 0
        try:
            for item in self.learning_set.exams:
                prompt_ids = self.tokenizer.encode(item["prompt"])
                probabilities = self.core.forward(prompt_ids, reset=True)[-1]
                answer_losses = []
                for answer in item["accepted_answers"]:
                    answer_ids = self.tokenizer.encode(answer)
                    current = probabilities
                    loss = 0.0
                    for index, token_id in enumerate(answer_ids):
                        loss -= math.log(max(current[token_id], 1e-12))
                        if index + 1 < len(answer_ids):
                            current = self.core.forward([token_id])[-1]
                    answer_losses.append((loss, len(answer_ids)))
                loss, count = min(answer_losses, key=lambda item: item[0] / item[1])
                total_loss += loss
                total_tokens += count
            return total_loss / total_tokens
        finally:
            self.core.state = original_state

    def train(self, epochs: int = 1,
              max_validation_loss_increase: float = 0.0) -> dict[str, Any]:
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if (not isinstance(max_validation_loss_increase, (int, float))
                or isinstance(max_validation_loss_increase, bool)
                or not math.isfinite(max_validation_loss_increase)
                or max_validation_loss_increase < 0):
            raise ValueError("max_validation_loss_increase must be finite and non-negative")

        original_parameters = self._copy_parameters(self.core)
        original_state = self.core.state[:]
        original_fast_bias = self.core.fast_bias[:]
        baseline_loss = self._validation_loss()
        epoch_losses = []
        try:
            for _ in range(epochs):
                losses = []
                for item in self.learning_set.training:
                    sequence = self.tokenizer.encode(item["prompt"] + item["target"])
                    losses.append(self.core.train_sequence(sequence))
                epoch_loss = sum(losses) / len(losses)
                if not math.isfinite(epoch_loss):
                    raise ArithmeticError("training produced a non-finite loss")
                epoch_losses.append(epoch_loss)

            after_loss = self._validation_loss()
            if not math.isfinite(after_loss):
                raise ArithmeticError("validation produced a non-finite loss")
            accepted = after_loss <= baseline_loss + max_validation_loss_increase
            if not accepted:
                self._restore_parameters(self.core, original_parameters)
                reason = "validation_loss_increased"
            else:
                reason = "validation_gate_passed"
            self.core.state = original_state
            self.core.fast_bias = original_fast_bias
            return {
                "accepted": accepted,
                "reason": reason,
                "epochs": len(epoch_losses),
                "training_loss": epoch_losses,
                "baseline_validation_loss": baseline_loss,
                "after_validation_loss": after_loss,
                "validation_loss_delta": after_loss - baseline_loss,
                "semantic_understanding": "not_evaluated",
                "checkpoint_saved": False,
            }
        except Exception:
            self._restore_parameters(self.core, original_parameters)
            self.core.state = original_state
            self.core.fast_bias = original_fast_bias
            raise

    def generate_exam(self, max_new_tokens: int = 16) -> dict[str, str]:
        """Generate student answers without exposing exam answer keys."""
        generator = OzoTextGenerator(self.core, self.tokenizer)
        original_state = self.core.state[:]
        try:
            return {
                item["id"]: generator.generate_text(
                    item["prompt"], max_new_tokens=max_new_tokens, reset=True
                )
                for item in self.learning_set.student_exam_view()
            }
        finally:
            self.core.state = original_state
