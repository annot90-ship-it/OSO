#!/usr/bin/env python3
"""Controlled replay vs no-replay experiment for retention of learned mappings."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Core.ozo_core import OzoCore
from Core.ozo_learning import OzoLearningSet
from Core.ozo_objective_probe import train_sequence_with_loss_mask
from Core.ozo_tokenizer import OzoTokenizer
from Tools.run_ozo_objective_ab import read_json
from Tools.run_ozo_objective_multiseed import aggregate, evaluate


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_item(core, tokenizer, item):
    prompt_ids = tokenizer.encode(item["prompt"])
    target_ids = tokenizer.encode(item["target"])
    sequence = prompt_ids + target_ids
    return train_sequence_with_loss_mask(
        core, sequence, len(prompt_ids) - 1, len(sequence) - 1
    )


def make_schedule(training, replay, total_updates, replay_ratio, seed):
    replay_updates = round(total_updates * replay_ratio)
    curriculum_updates = total_updates - replay_updates
    if not training or not replay or curriculum_updates < 1:
        raise ValueError("training/replay must be non-empty and replay_ratio must leave curriculum updates")
    rng = random.Random(seed)
    schedule = [("curriculum", training[i % len(training)]) for i in range(curriculum_updates)]
    schedule += [("replay", replay[i % len(replay)]) for i in range(replay_updates)]
    rng.shuffle(schedule)
    return schedule


def make_spread_schedule(training, replay, total_updates, replay_ratio):
    replay_updates = round(total_updates * replay_ratio)
    curriculum_updates = total_updates - replay_updates
    if not training or not replay or curriculum_updates < 1:
        raise ValueError("training/replay must be non-empty and replay_ratio must leave curriculum updates")
    schedule = []
    curriculum_index = 0
    replay_index = 0
    for step in range(total_updates):
        replay_due = ((step + 1) * replay_updates) // total_updates > (step * replay_updates) // total_updates
        if replay_due:
            schedule.append(("replay", replay[replay_index % len(replay)]))
            replay_index += 1
        else:
            schedule.append(("curriculum", training[curriculum_index % len(training)]))
            curriculum_index += 1
    return schedule


def summarize(results, arms):
    output = {}
    for arm in arms:
        output[arm] = {}
        for split in ("training", "exam", "transfer", "regression"):
            for metric in ("byte_exact_accuracy", "mean_target_nll"):
                values = [row["arms"][arm]["after"][split][metric] for row in results]
                output[arm].setdefault(split, {})[metric] = aggregate(values)
        output[arm]["retained_baseline_count"] = aggregate(
            [row["arms"][arm]["retention"]["retained_baseline_count"] for row in results]
        )
        output[arm]["forgotten_count"] = aggregate(
            [len(row["arms"][arm]["retention"]["forgotten_ids"]) for row in results]
        )
    return output


def run_seed(seed, args, learning, evaluation, warmup, tokenizer):
    arms = {}
    arms_to_run = ["no_replay", "replay"]
    if args.include_spread_arm:
        arms_to_run.append("replay_spread")
    for arm in arms_to_run:
        core = OzoCore(vocab_size=tokenizer.vocab_size, hidden_size=args.hidden_size,
                       learning_rate=args.learning_rate, seed=seed)
        warmup_updates = 0
        for _ in range(args.warmup_epochs):
            for item in warmup["training"]:
                train_item(core, tokenizer, item)
                warmup_updates += 1
        baseline = {
            "regression": evaluate(core, tokenizer, evaluation["regression"]),
            "transfer": evaluate(core, tokenizer, evaluation["transfer"]),
        }
        if arm == "replay":
            schedule = make_schedule(learning.training, warmup["training"], args.total_updates,
                                     args.replay_ratio, seed)
        elif arm == "replay_spread":
            schedule = make_spread_schedule(learning.training, warmup["training"],
                                            args.total_updates, args.replay_ratio)
        else:
            schedule = [("curriculum", learning.training[i % len(learning.training)])
                        for i in range(args.total_updates)]
        losses = []
        for _, item in schedule:
            losses.append(train_item(core, tokenizer, item))
        after = {
            "training": evaluate(core, tokenizer, learning.training),
            "exam": evaluate(core, tokenizer, learning.exams),
            "transfer": evaluate(core, tokenizer, evaluation["transfer"]),
            "regression": evaluate(core, tokenizer, evaluation["regression"]),
        }
        baseline_ids = {x["id"] for x in baseline["regression"]["items"] if x["byte_exact_match"]}
        after_ids = {x["id"] for x in after["regression"]["items"] if x["byte_exact_match"]}
        arms[arm] = {
            "warmup_updates": warmup_updates,
            "total_main_updates": len(schedule),
            "curriculum_updates": sum(1 for kind, _ in schedule if kind == "curriculum"),
            "replay_updates": sum(1 for kind, _ in schedule if kind == "replay"),
            "mean_update_loss": sum(losses) / len(losses),
            "baseline": baseline,
            "after": after,
            "retention": {
                "baseline_correct_ids": sorted(baseline_ids),
                "after_correct_ids": sorted(after_ids),
                "baseline_correct": len(baseline_ids),
                "after_correct": len(after_ids),
                "forgotten_ids": sorted(baseline_ids - after_ids),
                "retained_baseline_count": len(baseline_ids & after_ids),
                "baseline_nonzero": bool(baseline_ids),
            },
            "checkpoint_saved": False,
            "trained_parameters_persisted": False,
        }
    return {"seed": seed, "arms": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3, 7, 19])
    parser.add_argument("--experiment-id", default="EXP-022-001")
    parser.add_argument("--project-version", default="0.22.0")
    parser.add_argument("--baseline-commit", default="5ae5a2aa4c47b92caf93e7b6a238e875638f5b55")
    parser.add_argument("--warmup-epochs", type=int, default=300)
    parser.add_argument("--total-updates", type=int, default=320)
    parser.add_argument("--replay-ratio", type=float, default=0.25)
    parser.add_argument("--include-spread-arm", action="store_true")
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--output", type=Path, default=Path("/tmp/ozo-0.22.0-replay-retention.json"))
    args = parser.parse_args()
    if (not args.seeds or len(args.seeds) != len(set(args.seeds))
            or args.warmup_epochs < 1 or args.total_updates < 2
            or not 0 < args.replay_ratio < 1 or args.hidden_size < 2
            or args.learning_rate <= 0):
        parser.error("invalid seeds or numeric settings")
    started = time.perf_counter()
    learning_path = ROOT / "Experiments/datasets/ru_learning_diverse_v3.json"
    evaluation_path = ROOT / "Experiments/datasets/ru_transfer_retention_v3.json"
    warmup_path = ROOT / "Experiments/datasets/ru_retention_prerequisite_v1.json"
    learning = OzoLearningSet.from_dict(read_json(learning_path))
    evaluation, warmup = read_json(evaluation_path), read_json(warmup_path)
    tokenizer = OzoTokenizer()
    results = [run_seed(seed, args, learning, evaluation, warmup, tokenizer) for seed in args.seeds]
    report = {
        "experiment_id": args.experiment_id,
        "project_version": args.project_version,
        "status": "running",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": os.environ.get("GITHUB_SHA"),
        "purpose": "Test whether replay of previously learned examples reduces forgetting under an equal total update budget.",
        "baseline": {"warmup_regression_expected": "4/4 per seed, must be measured before main training"},
        "configuration": {
            "seeds": args.seeds, "warmup_epochs": args.warmup_epochs,
            "total_main_updates_per_arm": args.total_updates,
            "replay_ratio": args.replay_ratio,
            "replay_updates_per_seed": round(args.total_updates * args.replay_ratio),
            "curriculum_updates_in_replay_arm": args.total_updates - round(args.total_updates * args.replay_ratio),
            "hidden_size": args.hidden_size, "learning_rate": args.learning_rate,
            "same_seed_initialization": True, "same_warmup": True,
            "same_total_main_updates": True, "same_architecture": True,
            "production_objective_changed": False, "checkpoint_saved": False,
            "trained_parameters_persisted": False,
        },
        "datasets": {
            "learning_file": learning_path.name, "learning_sha256": sha256(learning_path),
            "evaluation_file": evaluation_path.name, "evaluation_sha256": sha256(evaluation_path),
            "warmup_file": warmup_path.name, "warmup_sha256": sha256(warmup_path),
            "provenance": "synthetic-authored",
        },
        "arms_included": ["no_replay", "replay"] + (["replay_spread"] if args.include_spread_arm else []),
        "per_seed": results,
        "metrics": summarize(results, ["no_replay", "replay"] + (["replay_spread"] if args.include_spread_arm else [])),
        "duration_seconds": time.perf_counter() - started,
        "artifacts": [],
        "result": {
            "decision": "pending_interpretation",
            "semantic_understanding": "not_evaluated",
            "limitations": [
                "synthetic arithmetic and sequence tasks only",
                "one-byte ASCII targets only; no free-form language understanding tested",
                "retention measures exact prompt-answer mappings, not broad skills",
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
