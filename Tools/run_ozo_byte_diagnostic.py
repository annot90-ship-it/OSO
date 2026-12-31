#!/usr/bin/env python3
"""Run raw-token diagnostics and a bounded one-byte ASCII learning probe."""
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
from Core.ozo_tokenizer import OzoTokenizer
from Core.ozo_training import OzoTrainingSession


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_split(core, tokenizer, items):
    results = []
    for item in items:
        target = item.get("target")
        if target is None:
            answers = item.get("accepted_answers", [])
            target = answers[0] if answers else ""
        if len(tokenizer.encode(target)) != 1:
            raise ValueError(f"{item['id']}: target must be exactly one byte")
        diagnostic = inspect_next_byte(
            core, tokenizer, item["prompt"], target, top_k=5
        )
        diagnostic["id"] = item["id"]
        results.append(diagnostic)
    return {
        "items": results,
        "byte_exact_correct": sum(item["byte_exact_match"] for item in results),
        "total": len(results),
        "byte_exact_accuracy": (
            sum(item["byte_exact_match"] for item in results) / len(results)
            if results else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--toy-updates", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument(
        "--output", type=Path,
        default=Path("/tmp/ozo-0.18.0-byte-diagnostic.json"),
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.toy_updates < 1 or args.hidden_size < 2:
        parser.error("epochs/toy-updates must be positive and hidden-size >= 2")
    if args.learning_rate <= 0:
        parser.error("learning-rate must be positive")

    started = time.perf_counter()
    learning_path = ROOT / "Experiments/datasets/ru_learning_curriculum_v2.json"
    evaluation_path = ROOT / "Experiments/datasets/ru_transfer_retention_v2.json"
    learning = OzoLearningSet.from_dict(read_json(learning_path))
    evaluation = read_json(evaluation_path)
    tokenizer = OzoTokenizer()
    core = OzoCore(
        vocab_size=tokenizer.vocab_size,
        hidden_size=args.hidden_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    session = OzoTrainingSession(core, learning, tokenizer)

    baseline = {
        "training": inspect_split(core, tokenizer, learning.training),
        "exam": inspect_split(core, tokenizer, learning.exams),
        "transfer": inspect_split(core, tokenizer, evaluation["transfer"]),
    }
    training_result = session.train(epochs=args.epochs)
    after_training = {
        "training": inspect_split(core, tokenizer, learning.training),
        "exam": inspect_split(core, tokenizer, learning.exams),
        "transfer": inspect_split(core, tokenizer, evaluation["transfer"]),
    }

    toy_core = OzoCore(
        vocab_size=tokenizer.vocab_size,
        hidden_size=args.hidden_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    toy_prompt, toy_target = "2+2=", "4"
    toy_sequence = tokenizer.encode(toy_prompt + toy_target)
    toy_before = inspect_next_byte(
        toy_core, tokenizer, toy_prompt, toy_target, top_k=5
    )
    toy_losses = [
        toy_core.train_sequence(toy_sequence)
        for _ in range(args.toy_updates)
    ]
    toy_after = inspect_next_byte(
        toy_core, tokenizer, toy_prompt, toy_target, top_k=5
    )

    duration = time.perf_counter() - started
    report = {
        "experiment_id": "EXP-017-002",
        "project_version": "0.18.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": os.environ.get("GITHUB_SHA"),
        "runner": "GitHub Actions ubuntu-latest",
        "python_version": platform.python_version(),
        "configuration": {
            "seed": args.seed,
            "epochs": args.epochs,
            "toy_updates": args.toy_updates,
            "hidden_size": args.hidden_size,
            "learning_rate": args.learning_rate,
            "top_k": 5,
            "checkpoint_saved": False,
        },
        "datasets": {
            "learning_file": learning_path.name,
            "learning_sha256": sha256(learning_path),
            "evaluation_file": evaluation_path.name,
            "evaluation_sha256": sha256(evaluation_path),
            "provenance": "synthetic-authored",
        },
        "training_gate": training_result,
        "baseline_byte_diagnostics": baseline,
        "after_training_byte_diagnostics": after_training,
        "controlled_ascii_probe": {
            "prompt": toy_prompt,
            "target": toy_target,
            "target_token_id": tokenizer.encode(toy_target)[0],
            "target_byte_hex": "0x34",
            "updates": args.toy_updates,
            "first_training_loss": toy_losses[0],
            "last_training_loss": toy_losses[-1],
            "before": toy_before,
            "after": toy_after,
        },
        "duration_seconds": duration,
        "limitations": [
            "synthetic tasks only",
            "one UTF-8 byte target per diagnostic item",
            "exact byte match is not semantic evaluation",
            "GitHub-hosted CPU runner is not the target Android device",
            "model parameters were not saved",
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
