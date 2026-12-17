#!/usr/bin/env python3
"""Profile end-to-end SFT inference efficiency (throughput, peak GPU memory, GPU energy)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from slm4mhealth.config import MODELS, TASKS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure throughput, peak GPU memory (GiB), and NVML GPU energy (J/adm)."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to saved best-model.ckpt.")
    parser.add_argument("--model", required=True, choices=tuple(MODELS))
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--policy", required=True, choices=("full_input", "head_tail", "task_aware"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/mimic-iv/split"))
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path for efficiency report.")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--method", choices=("lexical", "bm25", "semantic"), default=None)
    parser.add_argument("--max-length", type=int, default=14336)
    parser.add_argument("--gemma-flex-attention", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Optional admission cap for smoke testing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from slm4mhealth.sft.model import profile_sft_inference_efficiency

    report = profile_sft_inference_efficiency(
        checkpoint_path=args.checkpoint,
        model_name=args.model,
        task=args.task,
        policy=args.policy,
        split_dir=args.split_dir,
        output_path=args.output,
        split=args.split,
        budget=args.budget,
        method=args.method,
        max_length=args.max_length,
        gemma_flex_attention=args.gemma_flex_attention,
        limit=args.limit,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
