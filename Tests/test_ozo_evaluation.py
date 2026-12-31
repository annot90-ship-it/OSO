import json
import unittest
from pathlib import Path

from Core.ozo_evaluation import OzoEvaluationSuite


DATASET_PATH = (Path(__file__).resolve().parents[1]
                / "Experiments" / "datasets" / "ru_transfer_retention_v1.json")


class OzoEvaluationSuiteTests(unittest.TestCase):
    def setUp(self):
        self.payload = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        self.suite = OzoEvaluationSuite.from_dict(self.payload)

    def test_transfer_and_regression_ids_are_disjoint(self):
        transfer_ids = {item["id"] for item in self.suite.transfer}
        regression_ids = {item["id"] for item in self.suite.regression}
        self.assertTrue(transfer_ids.isdisjoint(regression_ids))

    def test_student_view_hides_answer_keys_and_manual_rubrics(self):
        view = self.suite.student_view("transfer")
        self.assertEqual(len(view), 6)
        self.assertTrue(all("accepted_answers" not in item for item in view))
        self.assertTrue(all("rubric" not in item for item in view))

    def test_transfer_exact_match_tasks_are_scored(self):
        result = self.suite.grade("transfer", {
            "trf-math-mul-001": "54",
            "trf-math-mul-002": "84",
            "trf-math-add-001": "65",
            "trf-math-sub-001": "45",
            "trf-sequence-001": "25",
        })
        self.assertEqual(result["exact_match_total"], 5)
        self.assertEqual(result["exact_match_correct"], 5)
        self.assertEqual(result["exact_match_score"], 1.0)

    def test_manual_explanation_is_not_auto_scored(self):
        result = self.suite.grade("transfer", {
            "trf-explain-001": "Умножение — это повторное сложение."
        })
        self.assertEqual(result["manual_review_required"], 1)
        self.assertEqual(result["exact_match_correct"], 0)
        self.assertEqual(result["results"][-1]["status"], "manual_review_required")

    def test_semantic_understanding_is_never_claimed(self):
        result = self.suite.grade("transfer", {})
        self.assertEqual(result["semantic_understanding"], "not_evaluated")

    def test_missing_answers_are_not_counted_as_correct(self):
        result = self.suite.grade("transfer", {})
        self.assertEqual(result["answered"], 0)
        self.assertEqual(result["exact_match_correct"], 0)
        self.assertEqual(result["exact_match_score"], 0.0)

    def test_exact_answer_normalization(self):
        result = self.suite.grade("regression", {"reg-math-mul-001": "  56  "})
        self.assertEqual(result["exact_match_correct"], 1)

    def test_unknown_item_id_is_rejected(self):
        with self.assertRaises(ValueError):
            self.suite.grade("transfer", {"unknown": "1"})

    def test_non_string_response_is_rejected(self):
        with self.assertRaises(ValueError):
            self.suite.grade("regression", {"reg-math-mul-001": 56})

    def test_regression_comparison_detects_lost_skill(self):
        before = {
            "reg-math-mul-001": "56",
            "reg-math-add-001": "42",
            "reg-math-sub-001": "33",
            "reg-sequence-001": "10",
        }
        after = {
            "reg-math-mul-001": "55",
            "reg-math-add-001": "42",
            "reg-math-sub-001": "33",
            "reg-sequence-001": "10",
        }
        result = self.suite.compare_regression(before, after)
        self.assertEqual(result["baseline_correct"], 4)
        self.assertEqual(result["after_correct"], 3)
        self.assertEqual(result["regression_count"], 1)
        self.assertEqual(result["regression_ids"], ["reg-math-mul-001"])

    def test_stable_regression_results_have_no_regressions(self):
        answers = {
            "reg-math-mul-001": "56",
            "reg-math-add-001": "42",
            "reg-math-sub-001": "33",
            "reg-sequence-001": "10",
        }
        result = self.suite.compare_regression(answers, answers)
        self.assertEqual(result["regression_count"], 0)
        self.assertEqual(result["exact_match_delta"], 0.0)

    def test_invalid_evaluation_mode_is_rejected(self):
        transfer = [dict(self.suite.transfer[0], evaluation_mode="semantic")]
        with self.assertRaises(ValueError):
            OzoEvaluationSuite(transfer, [dict(self.suite.regression[0])])

    def test_manual_review_requires_rubric_without_answer_keys(self):
        transfer = [dict(self.suite.transfer[-1], rubric="", accepted_answers=["54"])]
        with self.assertRaises(ValueError):
            OzoEvaluationSuite(transfer, [dict(self.suite.regression[0])])

    def test_duplicate_ids_across_splits_are_rejected(self):
        transfer = [dict(self.suite.transfer[0])]
        regression = [dict(self.suite.regression[0], id=transfer[0]["id"])]
        with self.assertRaises(ValueError):
            OzoEvaluationSuite(transfer, regression)

    def test_unsupported_format_is_rejected(self):
        with self.assertRaises(ValueError):
            OzoEvaluationSuite.from_dict({"format_version": 99})


if __name__ == "__main__":
    unittest.main()
