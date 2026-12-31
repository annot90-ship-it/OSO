import json
import tempfile
import unittest
from pathlib import Path

from Core.ozo_adaptive_lesson import OzoAdaptiveLesson
from Core.ozo_core import OzoCore
from Core.ozo_evaluation import OzoEvaluationSuite
from Core.ozo_lesson import OzoLessonSession
from Core.ozo_memory import OzoMemory


DATASET_PATH = (Path(__file__).resolve().parents[1]
                / "Experiments" / "datasets" / "ru_transfer_retention_v1.json")


def sample_lesson():
    return {
        "skill": "multiplication",
        "explanation": "Умножение — повторное сложение.",
        "source": "explicit-user-confirmation",
        "examples": [{"prompt": "3 умножить на 4", "answer": "12"}],
        "practice": [{"id": "p1", "prompt": "5 умножить на 6?",
                      "accepted_answers": ["30"]}],
    }


def correct_regression_answers():
    return {
        "reg-math-mul-001": "56",
        "reg-math-add-001": "42",
        "reg-math-sub-001": "33",
        "reg-sequence-001": "10",
    }


class OzoAdaptiveLessonTests(unittest.TestCase):
    def setUp(self):
        self.memory = OzoMemory()
        self.core = OzoCore(vocab_size=4, hidden_size=6)
        self.core.memory = self.memory
        self.lessons = OzoLessonSession(self.memory)
        self.suite = OzoEvaluationSuite.from_dict(
            json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        )
        self.adaptive = OzoAdaptiveLesson(self.core, self.lessons, self.suite)
        self.record_id = self.lessons.propose(sample_lesson())
        self.lessons.approve(self.record_id)

    def test_successful_adaptation_keeps_fast_state_and_base_weights(self):
        base = (
            [row[:] for row in self.core.w_x],
            [row[:] for row in self.core.w_h],
            [row[:] for row in self.core.w_o],
            self.core.b_h[:],
            self.core.b_o[:],
        )
        result = self.adaptive.adapt(
            self.record_id, [0, 1], 2,
            lambda core: correct_regression_answers(),
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(result["regression_count"], 0)
        self.assertNotEqual(self.core.fast_bias, [0.0] * self.core.vocab_size)
        self.assertEqual(self.core.w_x, base[0])
        self.assertEqual(self.core.w_h, base[1])
        self.assertEqual(self.core.w_o, base[2])
        self.assertEqual(self.core.b_h, base[3])
        self.assertEqual(self.core.b_o, base[4])

    def test_regression_rolls_back_fast_state_and_recurrent_state(self):
        original_fast = self.core.fast_bias[:]
        original_state = self.core.state[:]

        def probe(core):
            answers = correct_regression_answers()
            if any(value != 0.0 for value in core.fast_bias):
                answers["reg-math-mul-001"] = "55"
            return answers

        result = self.adaptive.adapt(self.record_id, [0, 1], 2, probe)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["regression_ids"], ["reg-math-mul-001"])
        self.assertEqual(self.core.fast_bias, original_fast)
        self.assertEqual(self.core.state, original_state)

    def test_checkpoint_preserves_accepted_fast_state(self):
        result = self.adaptive.adapt(
            self.record_id, [0, 1], 2,
            lambda core: correct_regression_answers(),
        )
        self.assertTrue(result["accepted"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "core.json"
            self.core.save_checkpoint(path)
            restored = OzoCore.load_checkpoint(path)
        self.assertEqual(restored.fast_bias, self.core.fast_bias)

    def test_unapproved_lesson_is_rejected_before_probe(self):
        candidate = self.lessons.propose(sample_lesson())
        called = []
        with self.assertRaises(ValueError):
            self.adaptive.adapt(
                candidate, [0, 1], 2,
                lambda core: called.append(True) or correct_regression_answers(),
            )
        self.assertEqual(called, [])

    def test_incomplete_regression_probe_is_rejected_and_rolled_back(self):
        original_fast = self.core.fast_bias[:]
        with self.assertRaises(ValueError):
            self.adaptive.adapt(
                self.record_id, [0, 1], 2, lambda core: {"reg-math-mul-001": "56"}
            )
        self.assertEqual(self.core.fast_bias, original_fast)

    def test_probe_exception_rolls_back_state(self):
        original_fast = self.core.fast_bias[:]
        original_state = self.core.state[:]
        calls = 0

        def probe(core):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("probe failed")
            return correct_regression_answers()

        with self.assertRaises(RuntimeError):
            self.adaptive.adapt(self.record_id, [0, 1], 2, probe)
        self.assertEqual(self.core.fast_bias, original_fast)
        self.assertEqual(self.core.state, original_state)

    def test_core_and_lesson_session_must_share_memory(self):
        with self.assertRaises(ValueError):
            OzoAdaptiveLesson(
                OzoCore(vocab_size=4), OzoLessonSession(OzoMemory()), self.suite
            )

    def test_zero_correct_baseline_rejects_adaptation(self):
        original_fast = self.core.fast_bias[:]
        original_state = self.core.state[:]

        def empty_baseline(core):
            return {
                "reg-math-mul-001": "",
                "reg-math-add-001": "",
                "reg-math-sub-001": "",
                "reg-sequence-001": "",
            }

        result = self.adaptive.adapt(
            self.record_id, [0, 1], 2, empty_baseline
        )
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "baseline_unusable")
        self.assertEqual(result["baseline_correct"], 0)
        self.assertEqual(self.core.fast_bias, original_fast)
        self.assertEqual(self.core.state, original_state)

    def test_semantic_understanding_is_not_claimed(self):
        result = self.adaptive.adapt(
            self.record_id, [0, 1], 2,
            lambda core: correct_regression_answers(),
        )
        self.assertEqual(result["semantic_understanding"], "not_evaluated")


if __name__ == "__main__":
    unittest.main()
