import unittest
from unittest.mock import patch

from Core.ozo_core import OzoCore
from Core.ozo_evaluation import OzoEvaluationSuite
from Core.ozo_experiment import OzoTrainingExperiment
from Core.ozo_learning import OzoLearningSet
from Core.ozo_tokenizer import OzoTokenizer
from Core.ozo_training import OzoTrainingSession


class OzoTrainingExperimentTests(unittest.TestCase):
    def setUp(self):
        tokenizer = OzoTokenizer()
        core = OzoCore(vocab_size=tokenizer.vocab_size, hidden_size=8, seed=5)
        learning = OzoLearningSet(
            training=[{"id": "tr", "skill": "digit", "prompt": "Вопрос?", "target": "7", "source": "test"}],
            exams=[{"id": "ex", "skill": "digit", "prompt": "Новый вопрос?", "accepted_answers": ["7"], "source": "test"}],
        )
        evaluation = OzoEvaluationSuite(
            transfer=[{"id": "tf", "skill": "digit", "prompt": "Перенос?", "evaluation_mode": "exact_match", "accepted_answers": ["7"], "source": "test"}],
            regression=[{"id": "rg", "skill": "digit", "prompt": "Контроль?", "evaluation_mode": "exact_match", "accepted_answers": ["7"], "source": "test"}],
        )
        self.core = core
        self.session = OzoTrainingSession(core, learning, tokenizer)
        self.experiment = OzoTrainingExperiment(self.session, evaluation)

    def test_report_measures_training_exam_gap_and_transfer(self):
        self.session.train = lambda epochs=1: {"accepted": True, "checkpoint_saved": False}
        with patch("Core.ozo_experiment.OzoTextGenerator.generate_text", return_value="7"):
            result = self.experiment.run()
        self.assertEqual(result["training"]["exact_match_score"], 1.0)
        self.assertEqual(result["exam"]["exact_match_score"], 1.0)
        self.assertEqual(result["transfer"]["exact_match_score"], 1.0)
        self.assertEqual(result["generalization_gap"], 0.0)
        self.assertEqual(result["regression"]["regression_count"], 0)
        self.assertEqual(result["semantic_understanding"], "not_evaluated")
        self.assertEqual(result["predictions"]["exam"], {"ex": "7"})
        self.assertEqual(result["predictions"]["transfer"], {"tf": "7"})

    def test_generation_restores_recurrent_state(self):
        self.core.state = [0.2] * self.core.hidden_size
        before = self.core.state[:]
        with patch("Core.ozo_experiment.OzoTextGenerator.generate_text", return_value="7"):
            self.experiment._generate([{"id": "x", "prompt": "Вопрос?"}], 1)
        self.assertEqual(self.core.state, before)

    def test_invalid_generation_limit_is_rejected(self):
        for value in (0, -1, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.experiment.run(max_new_tokens=value)

    def test_answer_keys_are_not_passed_to_generation(self):
        seen = []
        def record(prompt, max_new_tokens=32, reset=True):
            seen.append(prompt)
            return "7"
        self.session.train = lambda epochs=1: {"accepted": True}
        with patch("Core.ozo_experiment.OzoTextGenerator.generate_text", side_effect=record):
            self.experiment.run()
        self.assertEqual(len(seen), 5)
        self.assertTrue(all(isinstance(prompt, str) for prompt in seen))


if __name__ == "__main__":
    unittest.main()
