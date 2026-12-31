import unittest

from Core.ozo_core import OzoCore
from Core.ozo_learning import OzoLearningSet
from Core.ozo_tokenizer import OzoTokenizer
from Core.ozo_training import OzoTrainingSession


class OzoTrainingSessionTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = OzoTokenizer()
        self.learning_set = OzoLearningSet(
            training=[{
                "id": "train-1", "skill": "byte-continuation",
                "prompt": "a", "target": "b", "source": "synthetic-test",
            }],
            exams=[{
                "id": "exam-1", "skill": "byte-continuation",
                "prompt": "a", "accepted_answers": ["b"],
                "source": "heldout-test",
            }],
        )
        self.core = OzoCore(
            vocab_size=self.tokenizer.vocab_size,
            hidden_size=8,
            learning_rate=0.2,
            seed=13,
        )
        self.session = OzoTrainingSession(
            self.core, self.learning_set, self.tokenizer
        )

    @staticmethod
    def _base_snapshot(core):
        return {
            "w_x": [row[:] for row in core.w_x],
            "w_h": [row[:] for row in core.w_h],
            "b_h": core.b_h[:],
            "w_o": [row[:] for row in core.w_o],
            "b_o": core.b_o[:],
        }

    def test_training_reduces_held_out_loss_and_updates_base_weights(self):
        before = self._base_snapshot(self.core)
        result = self.session.train(epochs=8)
        self.assertTrue(result["accepted"])
        self.assertLess(result["after_validation_loss"],
                        result["baseline_validation_loss"])
        self.assertNotEqual(self.core.w_o, before["w_o"])
        self.assertEqual(result["checkpoint_saved"], False)
        self.assertEqual(result["semantic_understanding"], "not_evaluated")

    def test_validation_regression_rolls_back_all_base_parameters(self):
        before = self._base_snapshot(self.core)
        original_fast = self.core.fast_bias[:]
        original_state = self.core.state[:]
        target = self.tokenizer.BYTE_OFFSET + ord("b")

        def damage_model(sequence):
            self.core.b_o[target] = -100.0
            self.core.b_o[self.tokenizer.BYTE_OFFSET + ord("z")] = 100.0
            return 1.0

        self.core.train_sequence = damage_model
        result = self.session.train(epochs=1)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "validation_loss_increased")
        self.assertEqual(self._base_snapshot(self.core), before)
        self.assertEqual(self.core.fast_bias, original_fast)
        self.assertEqual(self.core.state, original_state)

    def test_fast_state_and_recurrent_state_are_not_trained(self):
        self.core.fast_bias[0] = 0.25
        self.core.state = [0.1] * self.core.hidden_size
        fast_before = self.core.fast_bias[:]
        state_before = self.core.state[:]
        self.session.train(epochs=2)
        self.assertEqual(self.core.fast_bias, fast_before)
        self.assertEqual(self.core.state, state_before)

    def test_exam_generation_does_not_expose_answer_keys(self):
        responses = self.session.generate_exam(max_new_tokens=2)
        self.assertEqual(set(responses), {"exam-1"})
        self.assertTrue(all(isinstance(value, str) for value in responses.values()))
        self.assertNotIn("accepted_answers", str(responses))

    def test_validation_resets_prompt_context_for_each_answer_variant(self):
        variants = OzoLearningSet(
            training=self.learning_set.training,
            exams=[{
                "id": "exam-variants", "skill": "byte-continuation",
                "prompt": "a", "accepted_answers": ["b", "c"],
                "source": "heldout-test",
            }],
        )
        session = OzoTrainingSession(self.core, variants, self.tokenizer)
        self.core.state = [0.2] * self.core.hidden_size
        original_state = self.core.state[:]
        loss = session._validation_loss()
        self.assertGreaterEqual(loss, 0.0)
        self.assertEqual(self.core.state, original_state)

    def test_invalid_training_arguments_are_rejected(self):
        for epochs, tolerance in [(0, 0.0), (True, 0.0), (1, -0.1), (1, float("nan"))]:
            with self.subTest(epochs=epochs, tolerance=tolerance):
                with self.assertRaises(ValueError):
                    self.session.train(epochs, tolerance)


if __name__ == "__main__":
    unittest.main()
