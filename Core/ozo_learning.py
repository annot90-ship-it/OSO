"""Leak-resistant curriculum and exam harness for Ozo's learning experiments.

This module prepares student-visible prompts separately from grading keys.
It does not train neural weights or claim semantic understanding.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class OzoLearningSet:
    FORMAT_VERSION = 1

    def __init__(self, training: list[dict[str, Any]],
                 exams: list[dict[str, Any]]):
        self.training = self._validate_items(training, "training")
        self.exams = self._validate_items(exams, "exam")
        all_ids = [item["id"] for item in self.training + self.exams]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("learning item IDs must be unique across splits")

    @staticmethod
    def _validate_items(items: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
        if not isinstance(items, list) or not items:
            raise ValueError(f"{split} split must be a non-empty list")
        validated = []
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f"{split} item must be an object")
            required = ("id", "skill", "prompt", "source")
            if any(not isinstance(item.get(key), str) or not item[key].strip()
                   for key in required):
                raise ValueError(f"{split} item is missing required text fields")
            if split == "training":
                if not isinstance(item.get("target"), str) or not item["target"].strip():
                    raise ValueError("training item requires a target")
            else:
                answers = item.get("accepted_answers")
                if (not isinstance(answers, list) or not answers
                        or any(not isinstance(answer, str) or not answer.strip()
                               for answer in answers)):
                    raise ValueError("exam item requires accepted answer strings")
            validated.append(dict(item))
        return validated

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "OzoLearningSet":
        if not isinstance(payload, dict) or payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("unsupported learning-set format")
        return cls(payload.get("training"), payload.get("exam"))

    def student_training_view(self) -> list[dict[str, str]]:
        """Return only training prompts and targets for the learner."""
        return [
            {key: item[key] for key in ("id", "skill", "prompt", "target")}
            for item in self.training
        ]

    def student_exam_view(self) -> list[dict[str, str]]:
        """Return exam prompts without accepted answers or grading metadata."""
        return [
            {key: item[key] for key in ("id", "skill", "prompt")}
            for item in self.exams
        ]

    @staticmethod
    def _normalize(answer: str) -> str:
        if not isinstance(answer, str):
            raise ValueError("exam responses must be strings")
        return " ".join(answer.casefold().split())

    def grade_exam(self, responses: Mapping[str, str]) -> dict[str, Any]:
        """Grade exact normalized answer variants; never return hidden answer keys."""
        if not isinstance(responses, Mapping):
            raise ValueError("responses must be a mapping")
        known_ids = {item["id"] for item in self.exams}
        if any(item_id not in known_ids for item_id in responses):
            raise ValueError("response contains an unknown exam item ID")
        results = []
        for item in self.exams:
            response = responses.get(item["id"])
            correct = response is not None and self._normalize(response) in {
                self._normalize(answer) for answer in item["accepted_answers"]
            }
            results.append({
                "id": item["id"],
                "skill": item["skill"],
                "answered": response is not None,
                "correct": correct,
            })
        correct_count = sum(item["correct"] for item in results)
        return {
            "total": len(results),
            "answered": sum(item["answered"] for item in results),
            "correct": correct_count,
            "score": correct_count / len(results),
            "results": results,
        }
