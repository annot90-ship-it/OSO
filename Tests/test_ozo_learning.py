import json
import unittest
from pathlib import Path

from Core.ozo_learning import OzoLearningSet


DATASET_PATH = (Path(__file__).resolve().parents[1]
                / "Experiments" / "datasets" / "ru_learning_baseline_v1.json")


class OzoLearningSetTests(unittest.TestCase):
    def setUp(self):
        self.payload = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        self.learning_set = OzoLearningSet.from_dict(self.payload)

    def test_dataset_has_disjoint_training_and_exam_ids(self):
        training_ids = {item["id"] for item in self.learning_set.training}
        exam_ids = {item["id"] for item in self.learning_set.exams}
        self.assertTrue(training_ids.isdisjoint(exam_ids))

    def test_student_exam_view_does_not_expose_answer_keys(self):
        view = self.learning_set.student_exam_view()
        self.assertEqual(len(view), 4)
        self.assertTrue(all("accepted_answers" not in item for item in view))
        self.assertTrue(all("target" not in item for item in view))

    def test_student_training_view_contains_targets(self):
        view = self.learning_set.student_training_view()
        self.assertEqual(len(view), 4)
        self.assertTrue(all("target" in item for item in view))

    def test_paraphrased_exam_prompts_are_separate_from_training_prompts(self):
        training_prompts = {item["prompt"] for item in self.learning_set.training}
        exam_prompts = {item["prompt"] for item in self.learning_set.exams}
        self.assertTrue(training_prompts.isdisjoint(exam_prompts))

    def test_exact_normalized_exam_grading(self):
        responses = {
            "ex-math-001": " 56 ",
            "ex-math-002": "42",
            "ex-math-003": "33",
            "ex-logic-001": "10",
        }
        result = self.learning_set.grade_exam(responses)
        self.assertEqual(result["correct"], 4)
        self.assertEqual(result["score"], 1.0)
        self.assertNotIn("accepted_answers", str(result))

    def test_wrong_and_missing_answers_are_reported(self):
        result = self.learning_set.grade_exam({
            "ex-math-001": "57",
            "ex-math-002": "42",
        })
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["answered"], 2)
        self.assertFalse(result["results"][0]["correct"])
        self.assertFalse(result["results"][2]["answered"])

    def test_unknown_exam_id_is_rejected(self):
        with self.assertRaises(ValueError):
            self.learning_set.grade_exam({"not-an-exam": "42"})

    def test_duplicate_ids_across_splits_are_rejected(self):
        training = [dict(self.learning_set.training[0])]
        exam = [dict(self.learning_set.exams[0], id=training[0]["id"])]
        with self.assertRaises(ValueError):
            OzoLearningSet(training, exam)

    def test_missing_answer_key_is_rejected(self):
        exam = [dict(self.learning_set.exams[0], accepted_answers=[])]
        with self.assertRaises(ValueError):
            OzoLearningSet([dict(self.learning_set.training[0])], exam)

    def test_unsupported_format_is_rejected(self):
        with self.assertRaises(ValueError):
            OzoLearningSet.from_dict({"format_version": 99})

    def test_non_string_response_is_rejected(self):
        with self.assertRaises(ValueError):
            self.learning_set.grade_exam({"ex-math-001": 56})


if __name__ == "__main__":
    unittest.main()
