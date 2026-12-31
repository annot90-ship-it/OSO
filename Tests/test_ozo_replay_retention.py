import unittest

from Tools.run_ozo_replay_retention import make_schedule, make_spread_schedule
from Tools.run_ozo_forgetting_profile import checkpoint_positions


class OzoReplayRetentionTests(unittest.TestCase):
    def test_replay_schedule_keeps_equal_total_updates_and_expected_ratio(self):
        training = [{"id": f"t{i}"} for i in range(4)]
        replay = [{"id": f"r{i}"} for i in range(2)]
        schedule = make_schedule(training, replay, 20, 0.25, 7)
        self.assertEqual(len(schedule), 20)
        self.assertEqual(sum(kind == "replay" for kind, _ in schedule), 5)
        self.assertEqual(sum(kind == "curriculum" for kind, _ in schedule), 15)

    def test_lower_replay_ratio_keeps_expected_update_budget(self):
        training = [{"id": f"t{i}"} for i in range(4)]
        replay = [{"id": f"r{i}"} for i in range(2)]
        schedule = make_schedule(training, replay, 320, 0.125, 3)
        self.assertEqual(len(schedule), 320)
        self.assertEqual(sum(kind == "replay" for kind, _ in schedule), 40)
        self.assertEqual(sum(kind == "curriculum" for kind, _ in schedule), 280)

    def test_short_forgetting_profile_uses_exact_replay_ratio(self):
        training = [{"id": f"t{i}"} for i in range(4)]
        replay = [{"id": f"r{i}"} for i in range(2)]
        schedule = make_schedule(training, replay, 16, 0.125, 3)
        self.assertEqual(len(schedule), 16)
        self.assertEqual(sum(kind == "replay" for kind, _ in schedule), 2)
        self.assertEqual(sum(kind == "curriculum" for kind, _ in schedule), 14)

    def test_spread_schedule_distributes_replay_across_full_budget(self):
        training = [{"id": f"t{i}"} for i in range(4)]
        replay = [{"id": f"r{i}"} for i in range(2)]
        schedule = make_spread_schedule(training, replay, 320, 0.125)
        replay_positions = [i for i, (kind, _) in enumerate(schedule) if kind == "replay"]
        self.assertEqual(len(schedule), 320)
        self.assertEqual(len(replay_positions), 40)
        self.assertEqual(sum(kind == "curriculum" for kind, _ in schedule), 280)
        self.assertEqual([b - a for a, b in zip(replay_positions, replay_positions[1:])], [8] * 39)
        self.assertEqual(replay_positions[0], 7)
        self.assertEqual(replay_positions[-1], 319)

    def test_replay_schedule_is_deterministic_for_seed(self):
        training = [{"id": "t1"}, {"id": "t2"}]
        replay = [{"id": "r1"}]
        first = make_schedule(training, replay, 12, 0.25, 19)
        second = make_schedule(training, replay, 12, 0.25, 19)
        self.assertEqual(first, second)

    def test_forgetting_profile_checkpoints_include_zero_and_final_update(self):
        self.assertEqual(checkpoint_positions(320, 40), list(range(0, 321, 40)))
        self.assertEqual(checkpoint_positions(95, 40), [0, 40, 80, 95])
        self.assertEqual(checkpoint_positions(80, 5), list(range(0, 81, 5)))

    def test_forgetting_profile_rejects_invalid_checkpoint_settings(self):
        with self.assertRaises(ValueError):
            checkpoint_positions(0, 40)
        with self.assertRaises(ValueError):
            checkpoint_positions(100, 0)

    def test_replay_schedule_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            make_schedule([], [{"id": "r"}], 10, 0.25, 1)
        with self.assertRaises(ValueError):
            make_schedule([{"id": "t"}], [{"id": "r"}], 10, 1.0, 1)


if __name__ == "__main__":
    unittest.main()
