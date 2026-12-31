"""Independent transfer and retention evaluator for Ozo learning experiments.

Exact-match tasks are scored automatically. Explanation tasks are routed to
manual review; this module does not claim semantic understanding.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class OzoEvaluationSuite:
    FORMAT_VERSION = 1
    SPLITS = ("transfer", "regression")
    MODES = {"exact_match", "manual_review"}

    def __init__(self, transfer: list[dict[str, Any]],
                 regression: list[dict[str, Any]]):
        self.transfer = self._validate_items(transfer, "transfer")
        self.regression = self._validate_items(regression, "regression")
        all_ids = [item["id"] for item in self.transfer + self.regression]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("evaluation item IDs must be unique across splits")

    @classmethod
    def _validate_items(cls, items: list[dict[str, Any]],
                        split: str) -> list[dict[str, Any]]:
        if not isinstance(items, list) or not items:
            raise ValueError(f"{split} split must be a non-empty list")
        validated = []
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f"{split} item must be an object")
            required = ("id", "skill", "prompt", "source", "evaluation_mode")
            if any(not isinstance(item.get(key), str) or not item[key].strip()
                   for key in required):
                raise ValueError(f"{split} item is missing required text fields")
            if item["evaluation_mode"] not in cls.MODES:
                raise ValueError("unsupported evaluation mode")
            if item["evaluation_mode"] == "exact_match":
                answers = item.get("accepted_answers")
                if (not isinstance(answers, list) or not answers
                        or any(not isinstance(answer, str) or not answer.strip()
                               for answer in answers)):
                    raise ValueError("exact_match item requires accepted answers")
                if "rubric" in item:
                    raise ValueError("exact_match item must not contain a manual rubric")
            else:
                if not isinstance(item.get("rubric"), str) or not item["rubric"].strip():
                    raise ValueError("manual_review item requires a rubric")
                if "accepted_answers" in item:
                    raise ValueError("manual_review item must not contain answer keys")
            validated.append(dict(item))
        return validated

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "OzoEvaluationSuite":
        if (not isinstance(payload, dict)
                or payload.get("format_version") != cls.FORMAT_VERSION):
            raise ValueError("unsupported evaluation-suite format")
        return cls(payload.get("transfer"), payload.get("regression"))

    @staticmethod
    def _normalize(answer: str) -> str:
        if not isinstance(answer, str):
            raise ValueError("evaluation responses must be strings")
        return " ".join(answer.casefold().split())

    def student_view(self, split: str) -> list[dict[str, str]]:
        if split not in self.SPLITS:
            raise ValueError("split must be transfer or regression")
        items = getattr(self, split)
        return [
            {key: item[key] for key in
             ("id", "skill", "prompt", "evaluation_mode")}
            for item in items
        ]

    def grade(self, split: str,
              responses: Mapping[str, str]) -> dict[str, Any]:
        if split not in self.SPLITS:
            raise ValueError("split must be transfer or regression")
        if not isinstance(responses, Mapping):
            raise ValueError("responses must be a mapping")
        items = getattr(self, split)
        known_ids = {item["id"] for item in items}
        if any(item_id not in known_ids for item_id in responses):
            raise ValueError("response contains an unknown evaluation item ID")

        results = []
        exact_total = exact_correct = manual_review = answered = 0
        for item in items:
            response = responses.get(item["id"])
            has_response = response is not None
            if has_response and not isinstance(response, str):
                raise ValueError("evaluation responses must be strings")
            answered += int(has_response)
            if item["evaluation_mode"] == "exact_match":
                exact_total += 1
                correct = has_response and self._normalize(response) in {
                    self._normalize(answer) for answer in item["accepted_answers"]
                }
                exact_correct += int(correct)
                status = "correct" if correct else (
                    "incorrect" if has_response else "not_answered"
                )
            else:
                manual_review += int(has_response)
                status = "manual_review_required" if has_response else "not_answered"
            results.append({
                "id": item["id"],
                "skill": item["skill"],
                "evaluation_mode": item["evaluation_mode"],
                "answered": has_response,
                "status": status,
            })

        return {
            "split": split,
            "total": len(items),
            "answered": answered,
            "exact_match_total": exact_total,
            "exact_match_correct": exact_correct,
            "exact_match_score": exact_correct / exact_total if exact_total else None,
            "manual_review_required": manual_review,
            "semantic_understanding": "not_evaluated",
            "results": results,
        }

    def compare_regression(self, before: Mapping[str, str],
                           after: Mapping[str, str]) -> dict[str, Any]:
        before_result = self.grade("regression", before)
        after_result = self.grade("regression", after)
        before_correct = {
            item["id"] for item in before_result["results"]
            if item["status"] == "correct"
        }
        after_correct = {
            item["id"] for item in after_result["results"]
            if item["status"] == "correct"
        }
        regressions = sorted(before_correct - after_correct)
        return {
            "baseline_correct": len(before_correct),
            "after_correct": len(after_correct),
            "regression_count": len(regressions),
            "regression_ids": regressions,
            "exact_match_delta": (
                after_result["exact_match_score"]
                - before_result["exact_match_score"]
            ),
            "semantic_understanding": "not_evaluated",
        }
