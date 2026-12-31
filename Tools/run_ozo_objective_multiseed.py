#!/usr/bin/env python3
"""Multi-seed paired A/B test for full-sequence and target-only objectives."""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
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
from Tools.run_ozo_objective_ab import evaluate, read_json, sha256, train_arm


def aggregate(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("cannot aggregate an empty metric list")
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def run_pair(seed: int, args, learning, evaluation, tokenizer) -> dict:
    arms = {}
    for objective in ("full_sequence_mean", "target_only_mask"):
        core = OzoCore(
            vocab_size=tokenizer.vocab_size,
            hidden_size=args.hidden_size,
            learning_rate=args.learning_rate,
            seed=seed,
        )
        before = {
            "training": evaluate(core, tokenizer, learning.training),
            "exam": evaluate(core, tokenizer, learning.exams),
            "transfer": evaluate(core, tokenizer, evaluation["transfer"]),
            "regression": evaluate(core, tokenizer, evaluation["regression"]),
        }
        losses = train_arm(
            core, tokenizer, learning.training, args.epochs, objective
        )
        after = {
            "training": evaluate(core, tokenizer, learning.training),
            "exam": evaluate(core, tokenizer, learning.exams),
            "transfer": evaluate(core, tokenizer, evaluation["transfer"]),
            "regression": evaluate(core, tokenizer, evaluation["regression"]),
        }
        arms[objective] = {
            "training_objective": objective,
            "updates": args.epochs * len(learning.training),
            "epoch_loss": losses,
            "before": before,
            "after": after,
            "checkpoint_saved": False,
            "trained_parameters_persisted": False,
        }
    return {"seed": seed, "arms": arms}


def summarize(results: list[dict]) -> dict:
    summary = {}
    for objective in ("full_sequence_mean", "target_only_mask"):
        summary[objective] = {}
        for split in ("training", "exam", "transfer", "regression"):
            for metric in ("byte_exact_accuracy", "mean_target_nll"):
                values = [
                    item["arms"][objective]["after"][split][metric]
                    for item in results
                ]
                summary[objective].setdefault(split, {})[metric] = aggregate(values)
    paired = {}
    for split in ("training", "exam", "transfer", "regression"):
        paired[split] = {}
        for metric in ("byte_exact_accuracy", "mean_target_nll"):
            deltas = [
                item["arms"]["target_only_mask"]["after"][split][metric]
                - item["arms"]["full_sequence_mean"]["after"][split][metric]
                for item in results
            ]
            paired[split][metric + "_target_only_minus_full"] = aggregate(deltas)
    return {"by_objective": summary, "paired_deltas": paired}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3, 7, 19])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument(
        "--output", type=Path,
        default=Path("/tmp/ozo-0.20.0-multiseed-objective-ab.json"),
    )
    args = parser.parse_args()
    if (not args.seeds or len(args.seeds) != len(set(args.seeds))
            or args.epochs < 1 or args.hidden_size < 2
            or args.learning_rate <= 0):
        parser.error("seeds must be unique; epochs/hidden-size/learning-rate must be positive")

    started = time.perf_counter()
    learning_path = ROOT / "Experiments/datasets/ru_learning_curriculum_v2.json"
    evaluation_path = ROOT / "Experiments/datasets/ru_transfer_retention_v2.json"
    learning = OzoLearningSet.from_dict(read_json(learning_path))
    evaluation = read_json(evaluation_path)
    tokenizer = OzoTokenizer()

    results = [
        run_pair(seed, args, learning, evaluation, tokenizer)
        for seed in args.seeds
    ]
    report = {
        "experiment_id": "EXP-020-001",
        "project_version": "0.20.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": os.environ.get("GITHUB_SHA"),
        "runner": "GitHub Actions ubuntu-latest",
        "python_version": platform.python_version(),
        "configuration": {
            "seeds": args.seeds,
            "epochs": args.epochs,
            "updates_per_arm_per_seed": args.epochs * len(learning.training),
            "hidden_size": args.hidden_size,
            "learning_rate": args.learning_rate,
            "paired_initialization_per_seed": True,
            "same_training_order": True,
            "same_architecture": True,
            "same_data_and_update_count": True,
            "checkpoint_saved": False,
            "trained_parameters_persisted": False,
        },
        "datasets": {
            "learning_file": learning_path.name,
            "learning_sha256": sha256(learning_path),
            "evaluation_file": evaluation_path.name,
            "evaluation_sha256": sha256(evaluation_path),
            "provenance": "synthetic-authored",
        },
        "per_seed": results,
        "summary": summarize(results),
        "duration_seconds": time.perf_counter() - started,
        "interpretation_limits": [
            "three fixed seeds on one small synthetic arithmetic curriculum",
            "one-byte targets only; no free-form language generation tested",
            "exact byte match and NLL are not semantic evaluation",
            "the same dataset is reused; wording and target diversity remain limited",
            "regression baseline may be zero, so retention conclusions are limited",
            "GitHub-hosted runner is not the target Android device",
            "no checkpoint or trained parameters were persisted",
        ],
        "semantic_understanding": "not_evaluated",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
