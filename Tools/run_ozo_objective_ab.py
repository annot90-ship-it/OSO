#!/usr/bin/env python3
"""Paired A/B experiment: full-sequence mean loss vs target-only masked loss."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Core.ozo_core import OzoCore
from Core.ozo_diagnostics import inspect_next_byte
from Core.ozo_learning import OzoLearningSet
from Core.ozo_objective_probe import train_sequence_with_loss_mask
from Core.ozo_tokenizer import OzoTokenizer


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(core, tokenizer, items):
    results = []
    total_nll = 0.0
    for item in items:
        target = item.get("target")
        if target is None:
            answers = item.get("accepted_answers", [])
            target = answers[0] if answers else ""
        if len(tokenizer.encode(target)) != 1:
            raise ValueError(f"{item['id']}: target must encode to one byte")
        result = inspect_next_byte(core, tokenizer, item["prompt"], target, 5)
        result["id"] = item["id"]
        total_nll += result["target_nll"]
        results.append(result)
    correct = sum(item["byte_exact_match"] for item in results)
    return {
        "items": results,
        "byte_exact_correct": correct,
        "total": len(results),
        "byte_exact_accuracy": correct / len(results) if results else None,
        "mean_target_nll": total_nll / len(results) if results else None,
    }


def train_arm(core, tokenizer, training, epochs, objective):
    epoch_losses = []
    for _ in range(epochs):
        losses = []
        for item in training:
            prompt_ids = tokenizer.encode(item["prompt"])
            target_ids = tokenizer.encode(item["target"])
            sequence = prompt_ids + target_ids
            if objective == "full_sequence_mean":
                losses.append(core.train_sequence(sequence))
            else:
                losses.append(train_sequence_with_loss_mask(
                    core, sequence, len(prompt_ids) - 1, len(sequence) - 1
                ))
        epoch_losses.append(sum(losses) / len(losses))
    return epoch_losses


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument(
        "--output", type=Path,
        default=Path("/tmp/ozo-0.19.0-objective-ab.json"),
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.hidden_size < 2 or args.learning_rate <= 0:
        parser.error("epochs/hidden-size/learning-rate must be positive")

    started = time.perf_counter()
    learning_path = ROOT / "Experiments/datasets/ru_learning_curriculum_v2.json"
    evaluation_path = ROOT / "Experiments/datasets/ru_transfer_retention_v2.json"
    learning = OzoLearningSet.from_dict(read_json(learning_path))
    evaluation = read_json(evaluation_path)
    tokenizer = OzoTokenizer()

    arms = {}
    for objective in ("full_sequence_mean", "target_only_mask"):
        core = OzoCore(
            vocab_size=tokenizer.vocab_size,
            hidden_size=args.hidden_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
        )
        before = {
            "training": evaluate(core, tokenizer, learning.training),
            "exam": evaluate(core, tokenizer, learning.exams),
            "transfer": evaluate(core, tokenizer, evaluation["transfer"]),
        }
        losses = train_arm(core, tokenizer, learning.training, args.epochs, objective)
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
        }

    duration = time.perf_counter() - started
    report = {
        "experiment_id": "EXP-019-001",
        "project_version": "0.19.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": os.environ.get("GITHUB_SHA"),
        "runner": "GitHub Actions ubuntu-latest",
        "python_version": platform.python_version(),
        "configuration": {
            "seed": args.seed,
            "epochs": args.epochs,
            "updates_per_arm": args.epochs * len(learning.training),
            "hidden_size": args.hidden_size,
            "learning_rate": args.learning_rate,
            "same_training_order": True,
            "same_initial_parameters": True,
            "architecture_changed": False,
            "checkpoint_saved": False,
        },
        "datasets": {
            "learning_file": learning_path.name,
            "learning_sha256": sha256(learning_path),
            "evaluation_file": evaluation_path.name,
            "evaluation_sha256": sha256(evaluation_path),
            "provenance": "synthetic-authored",
        },
        "arms": arms,
        "duration_seconds": duration,
        "interpretation_limits": [
            "single fixed seed and one synthetic arithmetic curriculum",
            "one-byte targets only",
            "byte exact-match is not semantic evaluation",
            "no checkpoint or trained parameters persisted",
            "GitHub-hosted runner is not the target Android device",
        ],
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
