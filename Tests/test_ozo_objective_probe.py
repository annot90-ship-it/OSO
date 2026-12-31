import unittest

from Core.ozo_core import OzoCore
from Core.ozo_objective_probe import train_sequence_with_loss_mask
from Core.ozo_tokenizer import OzoTokenizer


class OzoObjectiveProbeTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = OzoTokenizer()
        self.sequence = self.tokenizer.encode("контекст4")

    @staticmethod
    def snapshot(core):
        return {
            "w_x": [row[:] for row in core.w_x],
            "w_h": [row[:] for row in core.w_h],
            "b_h": core.b_h[:],
            "w_o": [row[:] for row in core.w_o],
            "b_o": core.b_o[:],
        }

    def test_full_mask_matches_existing_train_sequence_exactly(self):
        original = OzoCore(self.tokenizer.vocab_size, hidden_size=8, seed=19)
        masked = OzoCore(self.tokenizer.vocab_size, hidden_size=8, seed=19)
        expected_loss = original.train_sequence(self.sequence)
        actual_loss = train_sequence_with_loss_mask(
            masked, self.sequence, 0, len(self.sequence) - 1
        )
        self.assertAlmostEqual(actual_loss, expected_loss, places=12)
        self.assertEqual(self.snapshot(masked), self.snapshot(original))

    def test_target_only_mask_updates_with_context_backpropagation(self):
        core = OzoCore(self.tokenizer.vocab_size, hidden_size=8, seed=19)
        before = self.snapshot(core)
        prompt_length = len(self.tokenizer.encode("контекст"))
        loss = train_sequence_with_loss_mask(
            core, self.sequence, prompt_length - 1, len(self.sequence) - 1
        )
        self.assertGreater(loss, 0.0)
        self.assertNotEqual(core.w_x, before["w_x"])
        self.assertNotEqual(core.w_h, before["w_h"])
        self.assertNotEqual(core.w_o, before["w_o"])

    def test_invalid_loss_masks_are_rejected(self):
        core = OzoCore(self.tokenizer.vocab_size, hidden_size=8, seed=19)
        for start, end in ((-1, 1), (0, 0), (0, len(self.sequence)), (True, 1)):
            with self.subTest(start=start, end=end):
                with self.assertRaises(ValueError):
                    train_sequence_with_loss_mask(
                        core, self.sequence, start, end
                    )

    def test_target_mask_excludes_prompt_output_loss(self):
        core_a = OzoCore(self.tokenizer.vocab_size, hidden_size=8, seed=19)
        core_b = OzoCore(self.tokenizer.vocab_size, hidden_size=8, seed=19)
        target_start = len(self.tokenizer.encode("контекст")) - 1
        target_only_loss = train_sequence_with_loss_mask(
            core_a, self.sequence, target_start, len(self.sequence) - 1
        )
        final_byte_loss = train_sequence_with_loss_mask(
            core_b, self.sequence, len(self.sequence) - 2, len(self.sequence) - 1
        )
        self.assertAlmostEqual(target_only_loss, final_byte_loss, places=12)


if __name__ == "__main__":
    unittest.main()
