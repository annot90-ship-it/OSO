#!/usr/bin/env python3
"""Small, offline, standard-library tools for OSO experiments.

This utility validates experiment/device records and renders a report.
It does not download models, train weights, or claim phone measurements.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


EXPERIMENT_REQUIRED = {
    "schema_version", "experiment_id", "project_version", "status",
    "purpose", "created_utc", "git_commit", "baseline", "configuration",
    "metrics", "artifacts", "result", "rollback",
}
DEVICE_REQUIRED = {
    "schema_version", "profile_id", "device_name", "os_version",
    "ram_total_mb", "ram_available_after_os_mb", "other_apps_reserve_mb",
    "storage_free_mb", "measurement_source", "measured_utc", "notes",
}


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read valid JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: root must be a JSON object")
    return value


def validate_experiment(data: dict[str, Any]) -> list[str]:
    errors = [f"missing field: {key}" for key in sorted(EXPERIMENT_REQUIRED - data.keys())]
    if data.get("schema_version") != "1.0":
        errors.append("schema_version must be '1.0'")
    if data.get("status") not in {"planned", "running", "passed", "failed", "blocked", "cancelled"}:
        errors.append("status must be planned/running/passed/failed/blocked/cancelled")
    for key in ("experiment_id", "project_version", "purpose", "created_utc"):
        if key in data and (not isinstance(data[key], str) or not data[key].strip()):
            errors.append(f"{key} must be a non-empty string")
    for key in ("baseline", "configuration", "metrics", "artifacts", "result", "rollback"):
        if key in data and not isinstance(data[key], (dict, list)):
            errors.append(f"{key} must be an object or array")
    if "git_commit" in data and data["git_commit"] is not None:
        commit = data["git_commit"]
        if not isinstance(commit, str) or len(commit) not in (40, 64):
            errors.append("git_commit must be null or a full 40/64-character hash")
    return errors


def validate_device(data: dict[str, Any]) -> list[str]:
    errors = [f"missing field: {key}" for key in sorted(DEVICE_REQUIRED - data.keys())]
    if data.get("schema_version") != "1.0":
        errors.append("schema_version must be '1.0'")
    for key in ("ram_total_mb", "ram_available_after_os_mb", "other_apps_reserve_mb", "storage_free_mb"):
        if key in data and (not isinstance(data[key], int) or data[key] < 0):
            errors.append(f"{key} must be a non-negative integer")
    if all(isinstance(data.get(k), int) for k in (
        "ram_total_mb", "ram_available_after_os_mb", "other_apps_reserve_mb"
    )):
        if data["ram_available_after_os_mb"] > data["ram_total_mb"]:
            errors.append("available RAM after OS cannot exceed total RAM")
        if data["other_apps_reserve_mb"] > data["ram_available_after_os_mb"]:
            errors.append("other-app reserve cannot exceed available RAM after OS")
    if data.get("measurement_source") not in {"android-device", "adb", "manual", "host-only"}:
        errors.append("measurement_source must be android-device/adb/manual/host-only")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline OSO experiment and device-profile validator")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate-experiment", "validate-device"):
        command = sub.add_parser(name)
        command.add_argument("file", type=Path)
    report = sub.add_parser("report")
    report.add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        data = load_json(args.file)
        if args.command == "validate-experiment":
            errors = validate_experiment(data)
        elif args.command == "validate-device":
            errors = validate_device(data)
        else:
            errors = validate_experiment(data)
            if not errors:
                print(f"# Experiment {data['experiment_id']}")
                print(f"- Project version: {data['project_version']}")
                print(f"- Status: {data['status']}")
                print(f"- Purpose: {data['purpose']}")
                print(f"- Git commit: {data['git_commit'] or 'not recorded'}")
                print(f"- Result: {json.dumps(data['result'], ensure_ascii=False, sort_keys=True)}")
                print("- This report reflects only the supplied record; it does not independently verify measurements.")
        if errors:
            print("\n".join(f"ERROR: {item}" for item in errors), file=sys.stderr)
            return 1
        if args.command != "report":
            print(f"OK: {args.file}")
        return 0
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
