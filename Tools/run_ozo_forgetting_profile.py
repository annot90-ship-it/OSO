#!/usr/bin/env python3
"""Profile when previously learned mappings are forgotten during curriculum training."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Core.ozo_core import OzoCore
from Core.ozo_learning import OzoLearningSet
from Core.ozo_tokenizer import OzoTokenizer
from Tools.run_ozo_objective_ab import read_json, sha256
from Tools.run_ozo_objective_multiseed import evaluate, aggregate
from Tools.run_ozo_replay_retention import make_schedule, train_item


def checkpoint_positions(total_updates: int, interval: int) -> list[int]:
    if total_updates < 1 or interval < 1:
        raise ValueError("total_updates and interval must be positive")
    positions = list(range(0, total_updates + 1, interval))
    if positions[-1] != total_updates:
        positions.append(total_updates)
    return positions


def compact_evaluation(result: dict) -> dict:
    return {
        "byte_exact_correct": result["byte_exact_correct"],
        "total": result["total"],
        "byte_exact_accuracy": result["byte_exact_accuracy"],
        "mean_target_nll": result["mean_target_nll"],
    }


def take_snapshot(core, tokenizer, learning, evaluation, step: int) -> dict:
    splits = {
        "training": evaluate(core, tokenizer, learning.training),
        "exam": evaluate(core, tokenizer, learning.exams),
        "transfer": evaluate(core, tokenizer, evaluation["transfer"]),
        "regression": evaluate(core, tokenizer, evaluation["regression"]),
    }
    return {
        "step": step,
        "metrics": {name: compact_evaluation(value) for name, value in splits.items()},
        "regression_items": [
            {
                "id": item["id"],
                "byte_exact_match": item["byte_exact_match"],
                "target_nll": item["target_nll"],
                "target_rank": item["target_rank"],
                "predicted_byte_hex": item["predicted_byte_hex"],
            }
            for item in splits["regression"]["items"]
        ],
    }


def run_arm(seed, arm, args, learning, evaluation, warmup, tokenizer, positions):
    core = OzoCore(
        vocab_size=tokenizer.vocab_size,
        hidden_size=args.hidden_size,
        learning_rate=args.learning_rate,
        seed=seed,
    )
    warmup_updates = 0
    for _ in range(args.warmup_epochs):
        for item in warmup["training"]:
            train_item(core, tokenizer, item)
            warmup_updates += 1

    initial_regression = evaluate(core, tokenizer, evaluation["regression"])
    if initial_regression["byte_exact_correct"] != len(evaluation["regression"]):
        raise RuntimeError(
            f"seed {seed} {arm}: expected full regression baseline, got "
            f"{initial_regression['byte_exact_correct']}/{len(evaluation['regression'])}"
        )

    if arm == "replay_random":
        schedule = make_schedule(
            learning.training, warmup["training"], args.total_updates,
            args.replay_ratio, seed,
        )
    else:
        schedule = [
            ("curriculum", learning.training[index % len(learning.training)])
            for index in range(args.total_updates)
        ]

    snapshots = [
        take_snapshot(core, tokenizer, learning, evaluation, 0)
    ]
    checkpoint_set = set(positions[1:])
    for update_number, (_, item) in enumerate(schedule, start=1):
        train_item(core, tokenizer, item)
        if update_number in checkpoint_set:
            snapshots.append(
                take_snapshot(core, tokenizer, learning, evaluation, update_number)
            )

    regression_ids = [item["id"] for item in evaluation["regression"]]
    first_forgetting = {}
    recovery_steps = {}
    for item_id in regression_ids:
        lost_at = next(
            (
                point["step"] for point in snapshots
                if not next(
                    row["byte_exact_match"]
                    for row in point["regression_items"]
                    if row["id"] == item_id
                )
            ),
            None,
        )
        first_forgetting[item_id] = lost_at
        recovery_steps[item_id] = (
            [
                point["step"] for point in snapshots
                if lost_at is not None and point["step"] > lost_at
                and next(
                    row["byte_exact_match"]
                    for row in point["regression_items"]
                    if row["id"] == item_id
                )
            ]
            if lost_at is not None else []
        )

    return {
        "seed": seed,
        "arm": arm,
        "warmup_updates": warmup_updates,
        "main_updates": len(schedule),
        "curriculum_updates": sum(kind == "curriculum" for kind, _ in schedule),
        "replay_updates": sum(kind == "replay" for kind, _ in schedule),
        "baseline_regression_correct": initial_regression["byte_exact_correct"],
        "snapshots": snapshots,
        "first_forgetting_checkpoint": first_forgetting,
        "recovery_checkpoints": recovery_steps,
        "checkpoint_saved": False,
        "trained_parameters_persisted": False,
    }


def summarize_profiles(results, arms, positions):
    summary = {}
    for arm in arms:
        summary[arm] = {}
        for step in positions:
            rows = [
                next(point for point in run["snapshots"] if point["step"] == step)
                for run in results if run["arm"] == arm
            ]
            summary[arm][str(step)] = {}
            for split in ("training", "exam", "transfer", "regression"):
                summary[arm][str(step)][split] = {
                    metric: aggregate(
                        [row["metrics"][split][metric] for row in rows]
                    )
                    for metric in ("byte_exact_accuracy", "mean_target_nll")
                }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3, 7, 19])
    parser.add_argument("--experiment-id", default="EXP-025-001")
    parser.add_argument("--project-version", default="0.25.0")
    parser.add_argument("--baseline-commit", default="eb78452721ef88f6cb1a2424946a5b241f7ac889")
    parser.add_argument("--warmup-epochs", type=int, default=300)
    parser.add_argument("--total-updates", type=int, default=320)
    parser.add_argument("--replay-ratio", type=float, default=0.125)
    parser.add_argument("--checkpoint-interval", type=int, default=40)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--output", type=Path, default=Path("/tmp/ozo-0.25.0-forgetting-profile.json"))
    args = parser.parse_args()
    if (
        not args.seeds or len(args.seeds) != len(set(args.seeds))
        or args.warmup_epochs < 1 or args.total_updates < 1
        or not 0 < args.replay_ratio < 1 or args.hidden_size < 2
        or args.learning_rate <= 0
    ):
        parser.error("invalid seeds or numeric settings")

    positions = checkpoint_positions(args.total_updates, args.checkpoint_interval)
    started = time.perf_counter()
    learning_path = ROOT / "Experiments/datasets/ru_learning_diverse_v3.json"
    evaluation_path = ROOT / "Experiments/datasets/ru_transfer_retention_v3.json"
    warmup_path = ROOT / "Experiments/datasets/ru_retention_prerequisite_v1.json"
    learning = OzoLearningSet.from_dict(read_json(learning_path))
    evaluation = read_json(evaluation_path)
    warmup = read_json(warmup_path)
    tokenizer = OzoTokenizer()

    arms = ["no_replay", "replay_random"]
    results = [
        run_arm(seed, arm, args, learning, evaluation, warmup, tokenizer, positions)
        for seed in args.seeds for arm in arms
    ]
    report = {
        "experiment_id": args.experiment_id,
        "project_version": args.project_version,
        "status": "running",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": os.environ.get("GITHUB_SHA"),
        "purpose": "Locate when baseline prompt-answer mappings are forgotten during equal-budget curriculum training, comparing no replay with the existing seeded-random replay 12.5% control.",
        "configuration": {
            "seeds": args.seeds,
            "warmup_epochs": args.warmup_epochs,
            "total_main_updates_per_arm": args.total_updates,
            "checkpoint_interval": args.checkpoint_interval,
            "checkpoint_positions": positions,
            "replay_ratio": args.replay_ratio,
            "replay_updates": round(args.total_updates * args.replay_ratio),
            "hidden_size": args.hidden_size,
            "learning_rate": args.learning_rate,
            "same_seed_initialization": True,
            "same_warmup": True,
            "same_total_main_updates": True,
            "same_architecture": True,
            "production_objective_changed": False,
            "checkpoint_saved": False,
            "trained_parameters_persisted": False,
        },
        "datasets": {
            "learning_file": learning_path.name,
            "learning_sha256": sha256(learning_path),
            "evaluation_file": evaluation_path.name,
            "evaluation_sha256": sha256(evaluation_path),
            "warmup_file": warmup_path.name,
            "warmup_sha256": sha256(warmup_path),
            "provenance": "synthetic-authored",
        },
        "arms": arms,
        "per_seed": results,
        "profile_summary": summarize_profiles(results, arms, positions),
        "duration_seconds": time.perf_counter() - started,
        "artifacts": [],
        "result": {
            "decision": "pending_interpretation",
            "semantic_understanding": "not_evaluated",
            "limitations": [
                "synthetic arithmetic and sequence tasks only",
                "one-byte ASCII targets only; no free-form language understanding tested",
                "retention is measured on four exact prompt-answer mappings",
                f"checkpoint resolution is {args.checkpoint_interval} updates, so the exact forgetting update within that interval is not identified",
                "three fixed seeds do not establish broad statistical generalization",
                "GitHub-hosted runner is not the target Android device",
                "no checkpoint or trained parameters persisted",
            ],
        },
        "rollback": {
            "baseline_commit": args.baseline_commit,
            "production_objective_changed": False,
            "checkpoint_saved": False,
            "trained_parameters_persisted": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
