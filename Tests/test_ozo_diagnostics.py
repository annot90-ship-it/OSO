import unittest

from Core.ozo_core import OzoCore
from Core.ozo_diagnostics import inspect_next_byte
from Core.ozo_tokenizer import OzoTokenizer


class OzoByteDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = OzoTokenizer()
        self.core = OzoCore(
            vocab_size=self.tokenizer.vocab_size,
            hidden_size=8,
            seed=7,
        )

    def test_ascii_nine_maps_to_token_61_and_byte_0x39(self):
        result = inspect_next_byte(self.core, self.tokenizer, "2+2=", "9")
        self.assertEqual(result["target_token_id"], 61)
        self.assertEqual(result["target_byte_hex"], "0x39")

    def test_diagnostic_reports_raw_prediction_and_top_k(self):
        target = self.tokenizer.BYTE_OFFSET + ord("4")
        self.core.b_o[target] = 20.0
        result = inspect_next_byte(self.core, self.tokenizer, "2+2=", "4", top_k=3)
        self.assertEqual(result["predicted_token_id"], target)
        self.assertEqual(result["predicted_byte_hex"], "0x34")
        self.assertTrue(result["byte_exact_match"])
        self.assertEqual(result["target_rank"], 1)
        self.assertEqual(len(result["top_k"]), 3)

    def test_diagnostic_restores_recurrent_state(self):
        self.core.state = [0.25] * self.core.hidden_size
        original_state = self.core.state[:]
        inspect_next_byte(self.core, self.tokenizer, "2+2=", "4")
        self.assertEqual(self.core.state, original_state)

    def test_multibyte_target_is_rejected_for_single_byte_diagnostic(self):
        with self.assertRaises(ValueError):
            inspect_next_byte(self.core, self.tokenizer, "Вопрос", "да")

    def test_invalid_top_k_is_rejected(self):
        for value in (0, -1, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    inspect_next_byte(self.core, self.tokenizer, "2+2=", "4", value)


if __name__ == "__main__":
    unittest.main()
