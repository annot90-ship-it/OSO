"""End-to-end training and held-out generation report for Ozo experiments."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from Core.ozo_core import OzoCore
from Core.ozo_evaluation import OzoEvaluationSuite
from Core.ozo_generation import OzoTextGenerator
from Core.ozo_learning import OzoLearningSet
from Core.ozo_tokenizer import OzoTokenizer
from Core.ozo_training import OzoTrainingSession


class OzoTrainingExperiment:
    """Train once, then compare generated answers across isolated data splits.

    Answer keys are read only by the grading calls, never by generation.
    Exact-match scores are mechanical metrics, not semantic evaluation.
    """

    def __init__(self, session: OzoTrainingSession,
                 evaluation: OzoEvaluationSuite):
        if not isinstance(session, OzoTrainingSession):
            raise ValueError("session must be an OzoTrainingSession instance")
        if not isinstance(evaluation, OzoEvaluationSuite):
            raise ValueError("evaluation must be an OzoEvaluationSuite instance")
        self.session = session
        self.core = session.core
        self.learning_set: OzoLearningSet = session.learning_set
        self.evaluation = evaluation
        self.tokenizer: OzoTokenizer = session.tokenizer

    def _generate(self, items: list[dict[str, Any]],
                  max_new_tokens: int) -> dict[str, str]:
        generator = OzoTextGenerator(self.core, self.tokenizer)
        original_state = self.core.state[:]
        try:
            return {
                item["id"]: generator.generate_text(
                    item["prompt"], max_new_tokens=max_new_tokens, reset=True
                )
                for item in items
            }
        finally:
            self.core.state = original_state

    @staticmethod
    def _grade_training(responses: Mapping[str, str],
                        items: list[dict[str, Any]]) -> dict[str, Any]:
        def normalize(value: str) -> str:
            return " ".join(value.casefold().split())

        correct = sum(
            item["id"] in responses
            and normalize(responses[item["id"]]) == normalize(item["target"])
            for item in items
        )
        total = len(items)
        return {
            "split": "training",
            "total": total,
            "answered": sum(item["id"] in responses for item in items),
            "exact_match_correct": correct,
            "exact_match_score": correct / total if total else None,
            "semantic_understanding": "not_evaluated",
        }

    def run(self, epochs: int = 1, max_new_tokens: int = 1) -> dict[str, Any]:
        if (isinstance(max_new_tokens, bool)
                or not isinstance(max_new_tokens, int)
                or max_new_tokens < 1):
            raise ValueError("max_new_tokens must be a positive integer")

        regression_items = self.evaluation.student_view("regression")
        regression_before = self._generate(regression_items, max_new_tokens)
        training_result = self.session.train(epochs=epochs)

        training_responses = self._generate(
            self.learning_set.student_training_view(), max_new_tokens
        )
        exam_responses = self._generate(
            self.learning_set.student_exam_view(), max_new_tokens
        )
        transfer_responses = self._generate(
            self.evaluation.student_view("transfer"), max_new_tokens
        )
        regression_after = self._generate(regression_items, max_new_tokens)

        training_score = self._grade_training(
            training_responses, self.learning_set.training
        )
        exam_grade = self.learning_set.grade_exam(exam_responses)
        exam_score = {
            **exam_grade,
            "exact_match_total": exam_grade["total"],
            "exact_match_correct": exam_grade["correct"],
            "exact_match_score": exam_grade["score"],
            "semantic_understanding": "not_evaluated",
        }
        transfer_score = self.evaluation.grade("transfer", transfer_responses)
        regression_score = self.evaluation.compare_regression(
            regression_before, regression_after
        )
        exam_value = exam_score["exact_match_score"]
        training_value = training_score["exact_match_score"]

        return {
            "training": training_score,
            "exam": exam_score,
            "transfer": transfer_score,
            "regression": regression_score,
            "generalization_gap": (
                training_value - exam_value
                if training_value is not None and exam_value is not None
                else None
            ),
            "training_result": training_result,
            "predictions": {
                "training": training_responses,
                "exam": exam_responses,
                "transfer": transfer_responses,
                "regression_before": regression_before,
                "regression_after": regression_after,
            },
            "semantic_understanding": "not_evaluated",
            "checkpoint_saved": False,
        }
