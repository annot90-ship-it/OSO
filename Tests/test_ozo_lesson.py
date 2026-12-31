import unittest

from Core.ozo_lesson import OzoLessonSession
from Core.ozo_memory import OzoMemory


def sample_lesson():
    return {
        "skill": "multiplication",
        "explanation": "Умножение можно представить как повторное сложение.",
        "source": "explicit-user-confirmation",
        "examples": [
            {"prompt": "3 умножить на 4", "answer": "12"}
        ],
        "practice": [
            {"id": "p1", "prompt": "Сколько будет 5 умножить на 6?",
             "accepted_answers": ["30"]},
            {"id": "p2", "prompt": "Вычисли произведение 7 и 8.",
             "accepted_answers": ["56"]},
        ],
    }


class OzoLessonSessionTests(unittest.TestCase):
    def setUp(self):
        self.memory = OzoMemory()
        self.session = OzoLessonSession(self.memory)

    def test_proposal_is_working_memory_not_long_term_knowledge(self):
        record_id = self.session.propose(sample_lesson())
        self.assertEqual(self.memory.records[record_id]["status"], "working")
        self.assertNotIn(record_id, self.memory.long_term_ids)

    def test_unapproved_lesson_cannot_be_used_for_practice(self):
        record_id = self.session.propose(sample_lesson())
        with self.assertRaises(ValueError):
            self.session.practice_view(record_id)

    def test_approval_confirms_and_consolidates_lesson(self):
        record_id = self.session.propose(sample_lesson())
        result = self.session.approve(record_id)
        self.assertEqual(result["promoted"], [record_id])
        self.assertEqual(self.memory.records[record_id]["status"], "confirmed")
        self.assertIn(record_id, self.memory.long_term_ids)

    def test_practice_view_hides_answer_keys(self):
        record_id = self.session.propose(sample_lesson())
        self.session.approve(record_id)
        view = self.session.practice_view(record_id)
        self.assertEqual(len(view), 2)
        self.assertTrue(all("accepted_answers" not in task for task in view))

    def test_practice_grading_uses_exact_normalized_answers(self):
        record_id = self.session.propose(sample_lesson())
        self.session.approve(record_id)
        result = self.session.grade_practice(record_id, {"p1": " 30 ", "p2": "56"})
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["semantic_understanding"], "not_evaluated")

    def test_wrong_and_missing_practice_answers_are_distinguished(self):
        record_id = self.session.propose(sample_lesson())
        self.session.approve(record_id)
        result = self.session.grade_practice(record_id, {"p1": "31"})
        self.assertEqual(result["answered"], 1)
        self.assertEqual(result["correct"], 0)
        self.assertFalse(result["results"][1]["answered"])

    def test_unknown_practice_id_is_rejected(self):
        record_id = self.session.propose(sample_lesson())
        self.session.approve(record_id)
        with self.assertRaises(ValueError):
            self.session.grade_practice(record_id, {"unknown": "1"})

    def test_malformed_lesson_is_rejected(self):
        with self.assertRaises(ValueError):
            self.session.propose({"skill": "x"})

    def test_duplicate_practice_ids_are_rejected(self):
        lesson = sample_lesson()
        lesson["practice"][1]["id"] = "p1"
        with self.assertRaises(ValueError):
            self.session.propose(lesson)

    def test_wrong_memory_kind_cannot_be_approved_as_lesson(self):
        record_id = self.memory.observe("not a lesson", "fact", "test")
        with self.assertRaises(ValueError):
            self.session.approve(record_id)

    def test_forgotten_lesson_cannot_be_approved_without_restore(self):
        record_id = self.session.propose(sample_lesson())
        self.memory.forget(record_id)
        with self.assertRaises(ValueError):
            self.session.approve(record_id)

    def test_memory_checkpoint_preserves_approved_lesson(self):
        record_id = self.session.propose(sample_lesson())
        self.session.approve(record_id)
        restored = OzoMemory.from_dict(self.memory.to_dict())
        restored_session = OzoLessonSession(restored)
        self.assertEqual(restored_session.practice_view(record_id)[0]["id"], "p1")

    def test_semantic_understanding_is_not_claimed(self):
        record_id = self.session.propose(sample_lesson())
        self.session.approve(record_id)
        result = self.session.grade_practice(record_id, {"p1": "30", "p2": "56"})
        self.assertEqual(result["semantic_understanding"], "not_evaluated")


if __name__ == "__main__":
    unittest.main()
