#!/usr/bin/env python3
"""Train and evaluate NF4 QLoRA + scalar prediction head SFT models."""

from __future__ import annotations

import argparse
from pathlib import Path

from slm4mhealth.config import MODELS, TASKS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run NF4 QLoRA SFT (512 labels, scalar head) for SLM4MobileHealth."
    )
    parser.add_argument("--model", required=True, choices=tuple(MODELS))
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--policy", required=True, choices=("full_input", "head_tail", "task_aware"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/mimic-iv/split"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42, help="Training seed (paper uses 42, 43, 44).")
    parser.add_argument("--train-size", type=int, default=512)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--method", choices=("lexical", "bm25", "semantic"), default=None)
    parser.add_argument("--max-length", type=int, default=14336)
    parser.add_argument("--max-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--accumulate-grad-batches", type=int, default=16)
    parser.add_argument("--quantization", choices=("nf4", "none"), default="nf4")
    parser.add_argument(
        "--gemma-flex-attention",
        action="store_true",
        help="Use uncompiled FlexAttention for Gemma-3 models (matches paper Gemma-3 SFT protocol).",
    )
    parser.add_argument("--limit-val", type=int, default=None, help="Optional validation cap for smoke testing.")
    parser.add_argument("--limit-test", type=int, default=None, help="Optional test cap for smoke testing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from slm4mhealth.sft.model import train_and_evaluate_sft

    summary_path = train_and_evaluate_sft(
        model_name=args.model,
        task=args.task,
        policy=args.policy,
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        train_size=args.train_size,
        budget=args.budget,
        method=args.method,
        max_length=args.max_length,
        max_epochs=args.max_epochs,
        patience=args.patience,
        learning_rate=args.learning_rate,
        accumulate_grad_batches=args.accumulate_grad_batches,
        quantization=args.quantization,
        gemma_flex_attention=args.gemma_flex_attention,
        limit_val=args.limit_val,
        limit_test=args.limit_test,
    )
    print(f"Saved SFT summary to {summary_path}")


if __name__ == "__main__":
    main()
