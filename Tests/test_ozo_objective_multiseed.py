import unittest

from Tools.run_ozo_objective_multiseed import aggregate, summarize


class OzoObjectiveMultiSeedTests(unittest.TestCase):
    def test_aggregate_reports_mean_median_and_range(self):
        result = aggregate([0.0, 0.5, 1.0])
        self.assertEqual(result["count"], 3)
        self.assertAlmostEqual(result["mean"], 0.5)
        self.assertAlmostEqual(result["median"], 0.5)
        self.assertEqual(result["minimum"], 0.0)
        self.assertEqual(result["maximum"], 1.0)

    def test_aggregate_rejects_empty_values(self):
        with self.assertRaises(ValueError):
            aggregate([])

    def test_summary_preserves_paired_objective_deltas(self):
        def arm(accuracy, nll):
            return {"after": {
                split: {
                    "byte_exact_accuracy": accuracy,
                    "mean_target_nll": nll,
                }
                for split in ("training", "exam", "transfer", "regression")
            }}
        rows = [
            {"arms": {
                "full_sequence_mean": arm(0.0, 5.0),
                "target_only_mask": arm(0.5, 2.0),
            }},
            {"arms": {
                "full_sequence_mean": arm(0.25, 4.0),
                "target_only_mask": arm(0.75, 1.0),
            }},
        ]
        result = summarize(rows)
        delta = result["paired_deltas"]["exam"]
        self.assertAlmostEqual(
            delta["byte_exact_accuracy_target_only_minus_full"]["mean"], 0.5
        )
        self.assertAlmostEqual(
            delta["mean_target_nll_target_only_minus_full"]["mean"], -3.0
        )


if ( __name__ == "__main__"):
    unittest.main()
