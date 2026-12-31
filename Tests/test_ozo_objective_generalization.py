import unittest

from Tools.run_ozo_objective_generalization import summarize_retention


class OzoObjectiveGeneralizationTests(unittest.TestCase):
    def test_retention_summary_counts_nonzero_baselines_and_forgetting(self):
        rows = [
            {"arms": {"full_sequence_mean": {"retention": {
                "baseline_correct": 3, "after_correct": 2,
                "forgotten_ids": ["r1"], "retained_baseline_count": 2,
                "baseline_nonzero": True,
            }}, "target_only_mask": {"retention": {
                "baseline_correct": 4, "after_correct": 4,
                "forgotten_ids": [], "retained_baseline_count": 4,
                "baseline_nonzero": True,
            }}}},
            {"arms": {"full_sequence_mean": {"retention": {
                "baseline_correct": 0, "after_correct": 0,
                "forgotten_ids": [], "retained_baseline_count": 0,
                "baseline_nonzero": False,
            }}, "target_only_mask": {"retention": {
                "baseline_correct": 4, "after_correct": 3,
                "forgotten_ids": ["r2"], "retained_baseline_count": 3,
                "baseline_nonzero": True,
            }}}},
        ]
        result = summarize_retention(rows)
        self.assertEqual(result["full_sequence_mean"]["nonzero_baseline_seeds"], 1)
        self.assertEqual(result["full_sequence_mean"]["forgotten_count"]["mean"], 0.5)
        self.assertEqual(result["target_only_mask"]["retained_baseline_count"]["mean"], 3.5)


if __name__ == "__main__":
    unittest.main()
