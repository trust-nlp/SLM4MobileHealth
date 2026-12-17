#!/usr/bin/env python3
"""Run zero-shot or 16-shot prompting evaluation under a specified input policy."""

from __future__ import annotations

import argparse
from pathlib import Path

from slm4mhealth.config import INPUT_POLICIES, MODELS, TASKS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run zero-shot or few-shot prompting for SLM4MobileHealth."
    )
    parser.add_argument("--model", required=True, choices=tuple(MODELS))
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--policy", required=True, choices=INPUT_POLICIES)
    parser.add_argument("--split-dir", type=Path, default=Path("data/mimic-iv/split"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--n-shot", type=int, default=0, help="0 for zero-shot, 16 for 16-shot.")
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Note-token budget override (default: 1024 mortality, 256 readmission, 512 los).",
    )
    parser.add_argument(
        "--method",
        choices=("lexical", "bm25", "semantic"),
        default=None,
        help="Task-aware scorer override (default: semantic for mortality, lexical for readmission/los).",
    )
    parser.add_argument("--selection-seed", type=int, default=42, help="Seed for random_chunks control.")
    parser.add_argument("--excerpt-tokens", type=int, default=8, help="Demonstration excerpt tokens (default: 8).")
    parser.add_argument("--max-input-tokens", type=int, default=20480)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--quantization", choices=("none", "nf4"), default="none")
    parser.add_argument("--limit", type=int, default=None, help="Optional admission cap for smoke testing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from slm4mhealth.prompting.runner import run_prompting_experiment

    pred_path = run_prompting_experiment(
        model_name=args.model,
        task=args.task,
        policy=args.policy,
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        split=args.split,
        n_shot=args.n_shot,
        budget=args.budget,
        method=args.method,
        selection_seed=args.selection_seed,
        excerpt_tokens=args.excerpt_tokens,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        quantization=args.quantization,
        limit=args.limit,
    )
    print(f"Saved predictions to {pred_path}")


if __name__ == "__main__":
    main()
