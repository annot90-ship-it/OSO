import json
import unittest
from pathlib import Path

from Core.ozo_adaptive_lesson import OzoAdaptiveLesson
from Core.ozo_core import OzoCore
from Core.ozo_evaluation import OzoEvaluationSuite
from Core.ozo_generation import OzoGenerationProbe, OzoTextGenerator
from Core.ozo_lesson import OzoLessonSession
from Core.ozo_memory import OzoMemory
from Core.ozo_tokenizer import OzoTokenizer


DATASET_PATH = (Path(__file__).resolve().parents[1]
                / "Experiments" / "datasets" / "ru_transfer_retention_v1.json")


class OzoTextGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = OzoTokenizer()
        self.core = OzoCore(vocab_size=self.tokenizer.vocab_size, hidden_size=8)
        self.generator = OzoTextGenerator(self.core, self.tokenizer)

    def test_greedy_generation_uses_core_output_head(self):
        target = self.tokenizer.BYTE_OFFSET + ord("a")
        self.core.b_o[target] = 10.0
        result = self.generator.generate_text("Привет", max_new_tokens=3)
        self.assertEqual(result, "aaa")

    def test_generation_is_bounded_by_max_new_tokens(self):
        tokens = self.generator.generate_token_ids("Тест", max_new_tokens=7)
        self.assertEqual(len(tokens), 7)
        self.assertTrue(all(self.tokenizer.BYTE_OFFSET <= token
                            < self.tokenizer.VOCAB_SIZE for token in tokens))

    def test_invalid_generation_arguments_are_rejected(self):
        for prompt, count in [("", 2), ("тест", 0), ("тест", True)]:
            with self.subTest(prompt=prompt, count=count):
                with self.assertRaises(ValueError):
                    self.generator.generate_token_ids(prompt, count)

    def test_core_vocabulary_must_match_tokenizer(self):
        with self.assertRaises(ValueError):
            OzoTextGenerator(OzoCore(vocab_size=8))

    def test_invalid_generated_utf8_is_replaced_without_crashing(self):
        self.core.b_o[self.tokenizer.BYTE_OFFSET + 0xFF] = 10.0
        result = self.generator.generate_text("Тест", max_new_tokens=1)
        self.assertEqual(result, "�")


class OzoGenerationProbeTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = OzoTokenizer()
        self.core = OzoCore(vocab_size=self.tokenizer.vocab_size, hidden_size=8)
        payload = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        self.suite = OzoEvaluationSuite.from_dict(payload)
        self.generator = OzoTextGenerator(self.core, self.tokenizer)
        self.probe = OzoGenerationProbe(self.generator, self.suite, max_new_tokens=4)

    def test_probe_returns_generated_text_for_every_regression_item(self):
        responses = self.probe(self.core)
        expected_ids = {item["id"] for item in self.suite.regression}
        self.assertEqual(set(responses), expected_ids)
        self.assertTrue(all(isinstance(value, str) for value in responses.values()))

    def test_probe_restores_recurrent_state_after_evaluation(self):
        self.core.state = [0.25] * self.core.hidden_size
        original_state = self.core.state[:]
        self.probe(self.core)
        self.assertEqual(self.core.state, original_state)

    def test_probe_rejects_different_core(self):
        with self.assertRaises(ValueError):
            self.probe(OzoCore(vocab_size=self.tokenizer.vocab_size))

    def test_probe_does_not_expose_or_copy_answer_keys(self):
        responses = self.probe(self.core)
        self.assertEqual(len(responses), len(self.suite.regression))
        self.assertTrue(all("accepted_answers" not in value
                            for value in responses.values()))

    def test_adaptive_gate_uses_generated_answers_and_rejects_zero_baseline(self):
        memory = OzoMemory()
        self.core.memory = memory
        lessons = OzoLessonSession(memory)
        lesson = {
            "skill": "test",
            "explanation": "Тестовый урок.",
            "source": "explicit-user-confirmation",
            "examples": [{"prompt": "пример", "answer": "ответ"}],
            "practice": [{"id": "p1", "prompt": "проверка",
                          "accepted_answers": ["готово"]}],
        }
        record_id = lessons.propose(lesson)
        lessons.approve(record_id)
        self.core.b_o[self.tokenizer.BYTE_OFFSET + ord("x")] = 20.0
        adaptive = OzoAdaptiveLesson(self.core, lessons, self.suite)
        original_fast = self.core.fast_bias[:]
        result = adaptive.adapt(
            record_id, [self.tokenizer.BYTE_OFFSET + ord("x")],
            self.tokenizer.BYTE_OFFSET + ord("y"), self.probe,
        )
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "baseline_unusable")
        self.assertEqual(self.core.fast_bias, original_fast)


if __name__ == "__main__":
    unittest.main()
