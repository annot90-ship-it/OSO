import tempfile
import unittest
from pathlib import Path

from Core.ozo_core import OzoCore


class OzoCoreTests(unittest.TestCase):
    def test_forward_probabilities_are_normalized(self):
        core = OzoCore(vocab_size=4, hidden_size=8)
        output = core.forward([0, 1, 2], reset=True)
        self.assertEqual(len(output), 3)
        for distribution in output:
            self.assertAlmostEqual(sum(distribution), 1.0, places=7)
            self.assertTrue(all(value >= 0.0 for value in distribution))

    def test_training_reduces_toy_sequence_loss(self):
        core = OzoCore(vocab_size=2, hidden_size=12, learning_rate=0.12, seed=3)
        sequence = [0, 1] * 12
        before = core.train_sequence(sequence)
        losses = [core.train_sequence(sequence) for _ in range(180)]
        self.assertLess(losses[-1], before)

    def test_fast_adaptation_does_not_change_base_weights(self):
        core = OzoCore(vocab_size=3, hidden_size=6)
        original = [row[:] for row in core.w_o]
        core.adapt_verified([0, 1], target_token=2, rate=0.2, max_abs=0.3)
        self.assertEqual(core.w_o, original)
        self.assertTrue(all(-0.3 <= value <= 0.3 for value in core.fast_bias))

    def test_unconfirmed_memory_cannot_drive_adaptation(self):
        core = OzoCore(vocab_size=3, hidden_size=6)
        record_id = core.memory.observe("correction", "skill", "dialogue")
        with self.assertRaises(ValueError):
            core.adapt_from_confirmed_memory(record_id, [0], target_token=2)
        self.assertEqual(core.fast_bias, [0.0] * 3)

    def test_confirmed_memory_updates_only_fast_state(self):
        core = OzoCore(vocab_size=3, hidden_size=6)
        record_id = core.memory.observe("confirmed correction", "skill",
                                        "explicit-user-confirmation")
        core.memory.confirm(record_id)
        base = ( [row[:] for row in core.w_x],
                 [row[:] for row in core.w_h],
                 [row[:] for row in core.w_o],
                 core.b_h[:], core.b_o[:] )
        core.adapt_from_confirmed_memory(record_id, [0, 1], target_token=2,
                                         rate=0.2, max_abs=0.3)
        self.assertEqual(core.w_x, base[0])
        self.assertEqual(core.w_h, base[1])
        self.assertEqual(core.w_o, base[2])
        self.assertEqual(core.b_h, base[3])
        self.assertEqual(core.b_o, base[4])
        self.assertNotEqual(core.fast_bias, [0.0] * 3)

    def test_fast_state_decay_and_reset(self):
        core = OzoCore(vocab_size=3, hidden_size=6)
        core.adapt_verified([0], target_token=1)
        before = sum(abs(value) for value in core.fast_bias)
        core.decay_fast_state(0.5)
        after = sum(abs(value) for value in core.fast_bias)
        self.assertAlmostEqual(after, before * 0.5)
        core.reset_fast_state()
        self.assertEqual(core.fast_bias, [0.0] * 3)

    def test_checkpoint_round_trip(self):
        core = OzoCore(vocab_size=3, hidden_size=5)
        core.forward([0, 2], reset=True)
        core.adapt_verified([1], target_token=2)
        memory_id = core.memory.observe("test memory", "fact", "unit-test",
                                        key="checkpoint", confirmed=True)
        core.memory.consolidate()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "core.json"
            core.save_checkpoint(path)
            restored = OzoCore.load_checkpoint(path)
        self.assertEqual(core.state, restored.state)
        self.assertEqual(core.fast_bias, restored.fast_bias)
        self.assertEqual(core.w_h, restored.w_h)
        self.assertEqual(core.memory.recall(key="checkpoint")[0]["id"], memory_id)

    def test_invalid_token_is_rejected(self):
        core = OzoCore(vocab_size=3)
        with self.assertRaises(ValueError):
            core.forward([3])


if __name__ == "__main__":
    unittest.main()
