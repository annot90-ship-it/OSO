"""Structured lesson intake with explicit approval and replayable practice.

Lessons are stored as confirmed memory records. This is persistent, verified
experience, not an update to OzoCore's neural parameters.
"""
from __future__ import annotations

import json
from typing import Any

from Core.ozo_memory import OzoMemory


class OzoLessonSession:
    FORMAT_VERSION = 1

    def __init__(self, memory: OzoMemory):
        if not isinstance(memory, OzoMemory):
            raise ValueError("memory must be an OzoMemory instance")
        self.memory = memory

    @classmethod
    def _validate_lesson(cls, lesson: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(lesson, dict):
            raise ValueError("lesson must be an object")
        required = ("skill", "explanation", "source", "examples", "practice")
        if any(not isinstance(lesson.get(key), str) or not lesson[key].strip()
               for key in required):
            raise ValueError("lesson is missing required text fields")
        examples = lesson["examples"]
        practice = lesson["practice"]
        if not isinstance(examples, list) or not examples:
            raise ValueError("lesson requires at least one example")
        if not isinstance(practice, list) or not practice:
            raise ValueError("lesson requires at least one practice task")
        checked_examples = []
        for example in examples:
            if (not isinstance(example, dict)
                    or not isinstance(example.get("prompt"), str)
                    or not example["prompt"].strip()
                    or not isinstance(example.get("answer"), str)
                    or not example["answer"].strip()):
                raise ValueError("each example requires prompt and answer strings")
            checked_examples.append({
                "prompt": example["prompt"].strip(),
                "answer": example["answer"].strip(),
            })
        checked_practice = []
        task_ids = set()
        for task in practice:
            if (not isinstance(task, dict)
                    or not isinstance(task.get("id"), str)
                    or not task["id"].strip()
                    or not isinstance(task.get("prompt"), str)
                    or not task["prompt"].strip()
                    or not isinstance(task.get("accepted_answers"), list)
                    or not task["accepted_answers"]
                    or any(not isinstance(answer, str) or not answer.strip()
                           for answer in task["accepted_answers"])):
                raise ValueError("each practice task requires id, prompt and accepted answers")
            task_id = task["id"].strip()
            if task_id in task_ids:
                raise ValueError("practice task IDs must be unique")
            task_ids.add(task_id)
            checked_practice.append({
                "id": task_id,
                "prompt": task["prompt"].strip(),
                "accepted_answers": [answer.strip() for answer in task["accepted_answers"]],
            })
        return {
            "format_version": cls.FORMAT_VERSION,
            "skill": lesson["skill"].strip(),
            "explanation": lesson["explanation"].strip(),
            "source": lesson["source"].strip(),
            "examples": checked_examples,
            "practice": checked_practice,
        }

    def propose(self, lesson: dict[str, Any]) -> str:
        """Store a candidate lesson in working memory; it is not yet trusted."""
        validated = self._validate_lesson(lesson)
        content = json.dumps(validated, ensure_ascii=False, separators=(",", ":"))
        return self.memory.observe(
            content=content,
            kind="skill",
            source=validated["source"],
            confidence=0.5,
            key=None,
            confirmed=False,
        )

    def approve(self, record_id: str) -> dict[str, list[str]]:
        """Explicitly approve a candidate and move it through memory consolidation."""
        record = self.memory.records.get(record_id)
        if record is None:
            raise KeyError(record_id)
        if record["kind"] != "skill":
            raise ValueError("memory record is not a lesson candidate")
        if record["status"] == "conflict":
            raise ValueError("conflicting lesson requires explicit conflict resolution")
        if record["status"] == "forgotten":
            raise ValueError("forgotten lesson must be restored before approval")
        self._validate_lesson(json.loads(record["content"]))
        self.memory.confirm(record_id)
        return self.memory.consolidate()

    def _load_confirmed(self, record_id: str) -> dict[str, Any]:
        record = self.memory.records.get(record_id)
        if record is None:
            raise KeyError(record_id)
        if record["status"] != "confirmed" or record_id not in self.memory.long_term_ids:
            raise ValueError("lesson must be approved and consolidated first")
        lesson = self._validate_lesson(json.loads(record["content"]))
        return lesson

    def practice_view(self, record_id: str) -> list[dict[str, str]]:
        """Expose practice prompts without accepted answers."""
        lesson = self._load_confirmed(record_id)
        return [{"id": task["id"], "prompt": task["prompt"]}
                for task in lesson["practice"]]

    @staticmethod
    def _normalize(answer: str) -> str:
        if not isinstance(answer, str):
            raise ValueError("practice responses must be strings")
        return " ".join(answer.casefold().split())

    def grade_practice(self, record_id: str,
                       responses: dict[str, str]) -> dict[str, Any]:
        lesson = self._load_confirmed(record_id)
        if not isinstance(responses, dict):
            raise ValueError("responses must be a mapping")
        tasks = lesson["practice"]
        known_ids = {task["id"] for task in tasks}
        if any(task_id not in known_ids for task_id in responses):
            raise ValueError("response contains an unknown practice task ID")
        results = []
        for task in tasks:
            response = responses.get(task["id"])
            if response is not None and not isinstance(response, str):
                raise ValueError("practice responses must be strings")
            correct = response is not None and self._normalize(response) in {
                self._normalize(answer) for answer in task["accepted_answers"]
            }
            results.append({
                "id": task["id"],
                "answered": response is not None,
                "correct": correct,
            })
        correct_count = sum(item["correct"] for item in results)
        return {
            "skill": lesson["skill"],
            "total": len(results),
            "answered": sum(item["answered"] for item in results),
            "correct": correct_count,
            "score": correct_count / len(results),
            "results": results,
            "semantic_understanding": "not_evaluated",
        }
