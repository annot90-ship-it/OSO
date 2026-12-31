import unittest

from Core.ozo_tokenizer import OzoTokenizer


class OzoTokenizerTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = OzoTokenizer()

    def test_russian_text_round_trip(self):
        text = "Привет, Ozo! Как работает память?"
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_empty_text_round_trip(self):
        self.assertEqual(self.tokenizer.encode(""), [])
        self.assertEqual(self.tokenizer.decode([]), "")

    def test_unicode_symbols_and_emoji_round_trip(self):
        text = "Ёжик — тест: № 7; 中文; 😀; 🎙️"
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_ids_are_stable_across_instances(self):
        first = OzoTokenizer()
        second = OzoTokenizer()
        text = "русский текст"
        self.assertEqual(first.encode(text), second.encode(text))
        self.assertEqual(first.vocab_size, 260)
        self.assertEqual(second.vocab_size, 260)

    def test_encoding_does_not_normalize_text(self):
        composed = "ё"
        decomposed = "е\u0308"
        self.assertNotEqual(self.tokenizer.encode(composed),
                            self.tokenizer.encode(decomposed))
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(decomposed)),
                         decomposed)

    def test_non_string_input_is_rejected(self):
        with self.assertRaises(TypeError):
            self.tokenizer.encode(123)

    def test_control_and_out_of_range_ids_are_rejected(self):
        for token_id in (OzoTokenizer.PAD_ID, OzoTokenizer.BOS_ID,
                         OzoTokenizer.EOS_ID, OzoTokenizer.UNK_ID, 260, -1):
            with self.subTest(token_id=token_id):
                with self.assertRaises(ValueError):
                    self.tokenizer.decode([token_id])

    def test_non_integer_ids_are_rejected(self):
        for token_id in (True, 4.0, "4"):
            with self.subTest(token_id=token_id):
                with self.assertRaises(ValueError):
                    self.tokenizer.decode([token_id])

    def test_invalid_utf8_sequence_is_rejected(self):
        with self.assertRaises(ValueError):
            self.tokenizer.decode([OzoTokenizer.BYTE_OFFSET + 0xFF])


if __name__ == "__main__":
    unittest.main()
