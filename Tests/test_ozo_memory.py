import tempfile
import unittest
from pathlib import Path

from Core.ozo_memory import OzoMemory


class OzoMemoryTests(unittest.TestCase):
    def test_unconfirmed_observation_is_not_consolidated(self):
        memory = OzoMemory()
        record_id = memory.observe("Пользователь предпочитает краткие ответы",
                                   "preference", "dialogue", key="style")
        result = memory.consolidate()
        self.assertEqual(result["promoted"], [])
        self.assertEqual(memory.long_term_ids, [])
        self.assertEqual(memory.records[record_id]["status"], "working")
        self.assertEqual(memory.recall(key="style")[0]["id"], record_id)

    def test_confirmed_observation_is_promoted_with_provenance(self):
        memory = OzoMemory()
        record_id = memory.observe("Ответы должны быть краткими",
                                   "preference", "explicit-correction",
                                   confidence=1.0, key="response-style")
        memory.confirm(record_id)
        result = memory.consolidate()
        self.assertEqual(result["promoted"], [record_id])
        recalled = memory.recall(key="response-style")
        self.assertEqual(recalled[0]["source"], "explicit-correction")
        self.assertEqual(recalled[0]["status"], "confirmed")

    def test_conflicting_fact_is_not_silently_overwritten(self):
        memory = OzoMemory()
        first = memory.observe("Город: А", "fact", "verified-source",
                               confidence=1.0, key="city", confirmed=True)
        memory.consolidate()
        second = memory.observe("Город: Б", "fact", "new-source",
                                confidence=0.9, key="city", confirmed=True)
        result = memory.consolidate()
        self.assertEqual(result["conflicts"], [second])
        self.assertEqual(memory.recall(key="city")[0]["id"], first)
        self.assertEqual(len(memory.recall(key="city", include_conflicts=True)), 2)

    def test_forget_and_restore(self):
        memory = OzoMemory()
        record_id = memory.observe("Проверенное знание", "fact", "test",
                                   confirmed=True)
        memory.consolidate()
        memory.forget(record_id)
        self.assertEqual(memory.recall(), [])
        memory.restore(record_id)
        self.assertEqual(memory.recall()[0]["id"], record_id)

    def test_working_memory_is_bounded(self):
        memory = OzoMemory(working_limit=2)
        first = memory.observe("one", "episode", "test")
        memory.observe("two", "episode", "test")
        memory.observe("three", "episode", "test")
        self.assertNotIn(first, memory.records)
        self.assertEqual(len(memory.working_ids), 2)

    def test_confirmed_pending_record_survives_working_queue_eviction(self):
        memory = OzoMemory(working_limit=1)
        record_id = memory.observe("Keep this confirmed fact", "fact", "test",
                                   key="durable", confirmed=True)
        memory.observe("temporary one", "episode", "test")
        memory.observe("temporary two", "episode", "test")
        self.assertIn(record_id, memory.pending_ids)
        result = memory.consolidate()
        self.assertEqual(result["promoted"], [record_id])
        self.assertEqual(memory.recall(key="durable")[0]["id"], record_id)

    def test_save_load_round_trip(self):
        memory = OzoMemory()
        record_id = memory.observe("Сохранённое знание", "fact", "test",
                                   confidence=0.8, key="sample", confirmed=True)
        memory.consolidate()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.json"
            memory.save(path)
            restored = OzoMemory.load(path)
        self.assertEqual(restored.recall(key="sample")[0]["id"], record_id)
        self.assertEqual(restored.long_term_ids, memory.long_term_ids)

    def test_invalid_record_is_rejected(self):
        memory = OzoMemory()
        with self.assertRaises(ValueError):
            memory.observe("", "fact", "test")
        with self.assertRaises(ValueError):
            memory.observe("x", "unknown", "test")


if __name__ == "__main__":
    unittest.main()
