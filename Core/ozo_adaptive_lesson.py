"""Transactional fast-state adaptation from explicitly approved lessons.

Regression answers may come from OzoGenerationProbe. The byte-level generator
is an inference mechanism only; untrained weights do not establish language
competence, and a zero-correct baseline is rejected.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from Core.ozo_core import OzoCore
from Core.ozo_evaluation import OzoEvaluationSuite
from Core.ozo_lesson import OzoLessonSession


class OzoAdaptiveLesson:
    """Apply a lesson to fast_bias only when the regression gate stays stable."""

    def __init__(self, core: OzoCore, lessons: OzoLessonSession,
                 evaluation: OzoEvaluationSuite):
        if not isinstance(core, OzoCore):
            raise ValueError("core must be an OzoCore instance")
        if not isinstance(lessons, OzoLessonSession):
            raise ValueError("lessons must be an OzoLessonSession instance")
        if not isinstance(evaluation, OzoEvaluationSuite):
            raise ValueError("evaluation must be an OzoEvaluationSuite instance")
        if core.memory is not lessons.memory:
            raise ValueError("core and lesson session must share the same memory")
        self.core = core
        self.lessons = lessons
        self.evaluation = evaluation

    def _probe(self, regression_probe: Callable[[OzoCore], Mapping[str, str]]) -> dict[str, str]:
        if not callable(regression_probe):
            raise ValueError("regression_probe must be callable")
        responses = regression_probe(self.core)
        if not isinstance(responses, Mapping):
            raise ValueError("regression probe must return a response mapping")
        expected_ids = {item["id"] for item in self.evaluation.regression}
        if set(responses) != expected_ids:
            raise ValueError("regression probe must answer every regression task exactly once")
        checked = dict(responses)
        self.evaluation.grade("regression", checked)
        return checked

    def adapt(self, record_id: str, token_ids: list[int], target_token: int,
              regression_probe: Callable[[OzoCore], Mapping[str, str]],
              rate: float = 0.05, max_abs: float = 1.0) -> dict[str, Any]:
        """Adapt, evaluate, and roll back fast state if any baseline skill is lost."""
        self.lessons.practice_view(record_id)
        original_fast_bias = self.core.fast_bias[:]
        original_state = self.core.state[:]
        try:
            before = self._probe(regression_probe)
            self.core.adapt_from_confirmed_memory(
                record_id, token_ids, target_token, rate=rate, max_abs=max_abs
            )
            after = self._probe(regression_probe)
            comparison = self.evaluation.compare_regression(before, after)
            baseline_unusable = comparison["baseline_correct"] == 0
            rejected = (
                baseline_unusable
                or comparison["regression_count"] > 0
                or comparison["after_correct"] < comparison["baseline_correct"]
            )
            if rejected:
                self.core.fast_bias = original_fast_bias
                self.core.state = original_state
            return {
                "accepted": not rejected,
                "reason": (
                    "baseline_unusable" if baseline_unusable
                    else "regression_detected" if rejected
                    else "regression_gate_passed"
                ),
                "baseline_correct": comparison["baseline_correct"],
                "after_correct": comparison["after_correct"],
                "regression_count": comparison["regression_count"],
                "regression_ids": comparison["regression_ids"],
                "semantic_understanding": "not_evaluated",
            }
        except Exception:
            self.core.fast_bias = original_fast_bias
            self.core.state = original_state
            raise
