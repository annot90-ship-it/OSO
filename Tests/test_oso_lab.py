import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "Tools" / "oso_lab.py"
SPEC = importlib.util.spec_from_file_location("oso_lab", MODULE_PATH)
oso_lab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(oso_lab)


class ExperimentValidationTests(unittest.TestCase):
    def test_valid_experiment_record(self):
        record = {
            "schema_version": "1.0", "experiment_id": "EXP-0001",
            "project_version": "0.6.0", "status": "planned",
            "purpose": "test harness validation", "created_utc": "2026-12-31T00:00:00Z",
            "git_commit": None, "baseline": {}, "configuration": {},
            "metrics": {}, "artifacts": [], "result": {}, "rollback": {}
        }
        self.assertEqual(oso_lab.validate_experiment(record), [])

    def test_missing_required_field_is_reported(self):
        self.assertTrue(any("missing field: experiment_id" in error
                            for error in oso_lab.validate_experiment({})))

    def test_unknown_status_is_rejected(self):
        record = {"schema_version": "1.0", "status": "pretend"}
        self.assertTrue(any("status must be" in error
                            for error in oso_lab.validate_experiment(record)))


class DeviceProfileTests(unittest.TestCase):
    def test_valid_redmi_profile_shape(self):
        record = {
            "schema_version": "1.0", "profile_id": "REDMI-NOTE-8T-BASELINE",
            "device_name": "Xiaomi Redmi Note 8T", "os_version": "not measured",
            "ram_total_mb": 4096, "ram_available_after_os_mb": 0,
            "other_apps_reserve_mb": 0, "storage_free_mb": 0,
            "measurement_source": "manual", "measured_utc": None,
            "notes": "Only nominal capacity recorded; live values remain unmeasured."
        }
        self.assertEqual(oso_lab.validate_device(record), [])

    def test_reserve_cannot_exceed_available_ram(self):
        record = {
            "schema_version": "1.0", "profile_id": "test", "device_name": "test",
            "os_version": "test", "ram_total_mb": 4096,
            "ram_available_after_os_mb": 300, "other_apps_reserve_mb": 500,
            "storage_free_mb": 0, "measurement_source": "manual",
            "measured_utc": None, "notes": ""
        }
        self.assertTrue(any("reserve cannot exceed" in error
                            for error in oso_lab.validate_device(record)))


if __name__ == "__main__":
    unittest.main()
