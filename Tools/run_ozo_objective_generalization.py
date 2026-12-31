#!/usr/bin/env python3
"""Multi-seed A/B objective test with a non-zero retention warm-up baseline."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from Tools.run_ozo_objective_ab import read_json, train_arm
from Tools.run_ozo_objective_multiseed import aggregate, describe_token, evaluate, summarize


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_seed(seed, args, learning, evaluation, warmup, tokenizer):
    arms = {}
    for objective in ("full_sequence_mean", "target_only_mask"):
        core = OzoCore(
            vocab_size=tokenizer.vocab_size,
            hidden_size=args.hidden_size,
            learning_rate=args.learning_rate,
            seed=seed,
        )
        warmup_losses = train_arm(
            core, tokenizer, warmup.training, args.warmup_epochs,
            "target_only_mask",
        )
        baseline = {
            "regression": evaluate(core, tokenizer, evaluation["regression"]),
            "transfer": evaluate(core, tokenizer, evaluation["transfer"]),
        }
        main_losses = train_arm(
            core, tokenizer, learning.training, args.epochs, objective
        )
        after = {
            "training": evaluate(core, tokenizer, learning.training),
            "exam": evaluate(core, tokenizer, learning.exams),
            "transfer": evaluate(core, tokenizer, evaluation["transfer"]),
            "regression": evaluate(core, tokenizer, evaluation["regression"]),
        }
        baseline_correct = {
            item["id"] for item in baseline["regression"]["items"]
            if item["byte_exact_match"]
        }
        after_correct = {
            item["id"] for item in after["regression"]["items"]
            if item["byte_exact_match"]
        }
        arms[objective] = {
            "warmup_objective": "target_only_mask",
            "warmup_updates": args.warmup_epochs * len(warmup.training),
            "warmup_epoch_loss": warmup_losses,
            "main_objective": objective,
            "main_updates": args.epochs * len(learning.training),
            "main_epoch_loss": main_losses,
            "baseline": baseline,
            "after": after,
            "retention": {
                "baseline_correct_ids": sorted(baseline_correct),
                "after_correct_ids": sorted(after_correct),
                "baseline_correct": len(baseline_correct),
                "after_correct": len(after_correct),
                "forgotten_ids": sorted(baseline_correct - after_correct),
                "retained_baseline_count": len(baseline_correct & after_correct),
                "baseline_nonzero": bool(baseline_correct),
            },
            "checkpoint_saved": False,
            "trained_parameters_persisted": False,
        }
    return {"seed": seed, "arms": arms}


def summarize_retention(results):
    output = {}
    for objective in ("full_sequence_mean", "target_only_mask"):
        rows = [row["arms"][objective]["retention"] for row in results]
        output[objective] = {
            "baseline_correct": aggregate([r["baseline_correct"] for r in rows]),
            "after_correct": aggregate([r["after_correct"] for r in rows]),
            "forgotten_count": aggregate([len(r["forgotten_ids"]) for r in rows]),
            "retained_baseline_count": aggregate([r["retained_baseline_count"] for r in rows]),
            "nonzero_baseline_seeds": sum(r["baseline_nonzero"] for r in rows),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3, 7, 19])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup-epochs", type=int, default=300)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--output", type=Path,
                        default=Path("/tmp/ozo-0.21.0-generalization-retention.json"))
    args = parser.parse_args()
    if (not args.seeds or len(args.seeds) != len(set(args.seeds))
            or args.epochs < 1 or args.warmup_epochs < 1
            or args.hidden_size < 2 or args.learning_rate <= 0):
        parser.error("seeds must be unique and all numeric settings positive")

    started = time.perf_counter()
    learning_path = ROOT / "Experiments/datasets/ru_learning_diverse_v3.json"
    evaluation_path = ROOT / "Experiments/datasets/ru_transfer_retention_v3.json"
    warmup_path = ROOT / "Experiments/datasets/ru_retention_prerequisite_v1.json"
    learning = OzoLearningSet.from_dict(read_json(learning_path))
    warmup = OzoLearningSet.from_dict(read_json(warmup_path))
    evaluation = read_json(evaluation_path)
    tokenizer = OzoTokenizer()
    results = [
        run_seed(seed, args, learning, evaluation, warmup, tokenizer)
        for seed in args.seeds
    ]
    report = {
        "experiment_id": "EXP-021-001",
        "project_version": "0.21.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": os.environ.get("GITHUB_SHA"),
        "runner": "GitHub Actions ubuntu-latest",
        "python_version": platform.python_version(),
        "configuration": {
            "seeds": args.seeds,
            "warmup_epochs": args.warmup_epochs,
            "main_epochs": args.epochs,
            "warmup_updates_per_arm_per_seed": args.warmup_epochs * len(warmup.training),
            "main_updates_per_arm_per_seed": args.epochs * len(learning.training),
            "hidden_size": args.hidden_size,
            "learning_rate": args.learning_rate,
            "paired_initialization_per_seed": True,
            "same_warmup_for_both_arms": True,
            "same_main_data_and_order": True,
            "same_architecture": True,
            "checkpoint_saved": False,
            "trained_parameters_persisted": False,
        },
        "datasets": {
            "learning_file": learning_path.name,
            "learning_sha256": sha256(learning_path),
            "evaluation_file": evaluation_path.name,
            "evaluation_sha256": sha256(evaluation_path),
            "retention_warmup_file": warmup_path.name,
            "retention_warmup_sha256": sha256(warmup_path),
            "provenance": "synthetic-authored",
        },
        "per_seed": results,
        "objective_summary": summarize([
            {"arms": row["arms"]} for row in results
        ]),
        "retention_summary": summarize_retention(results),
        "duration_seconds": time.perf_counter() - started,
        "interpretation_limits": [
            "small synthetic arithmetic and sequence tasks, not natural-language understanding",
            "all targets remain one-byte ASCII digits; multi-byte and free-form generation are not tested",
            "retention warm-up intentionally trains the exact regression prompts before the main curriculum",
            "retention measures preservation of already learned exact prompt-answer mappings, not broad skill retention",
            "exam and transfer exact-match are not semantic evaluation",
            "three fixed seeds do not establish broad statistical generalization",
            "GitHub-hosted runner is not the target Android device",
            "no checkpoint or trained parameters were persisted",
        ],
        "semantic_understanding": "not_evaluated",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
