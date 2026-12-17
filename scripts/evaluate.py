#!/usr/bin/env python3
"""Evaluate saved predictions, aggregate multi-seed runs, and compute paired bootstrap CIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from slm4mhealth.config import TASKS
from slm4mhealth.evaluation.metrics import compute_metrics, paired_bootstrap_ci


def _load_predictions(path: Path) -> pd.DataFrame:
    if path.suffix == ".jsonl":
        df = pd.read_json(path, lines=True, dtype={"id": str})
        return df[["id", "label", "prediction"]].copy()
    if path.suffix == ".pkl":
        obj = pd.read_pickle(path)
        ids = obj.get("ids") or obj.get("test_ids") or obj.get("validation_ids")
        y_true = np.asarray(obj["y_true"], dtype=float).reshape(-1)
        y_pred = np.asarray(obj["y_pred"], dtype=float).reshape(-1)
        return pd.DataFrame({"id": [str(i) for i in ids], "label": y_true, "prediction": y_pred})
    raise ValueError(f"Unsupported prediction file format: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute outcome metrics, multi-seed mean±SD, and paired patient-clustered 95% bootstrap CIs."
    )
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument(
        "--predictions",
        type=Path,
        nargs="+",
        required=True,
        help="One or more prediction files (.jsonl or .pkl). Passing multiple files reports mean ± SD across seeds.",
    )
    parser.add_argument(
        "--compare-to",
        type=Path,
        default=None,
        help="Optional baseline predictions (.jsonl or .pkl) for paired bootstrap CI (single-file mode).",
    )
    parser.add_argument(
        "--los-train-median",
        type=float,
        default=None,
        help="Optional training-set LOS median (hours) to also report constant-predictor baseline MAE.",
    )
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames = [_load_predictions(p) for p in args.predictions]
    per_run = [compute_metrics(df["label"].to_numpy(), df["prediction"].to_numpy(), args.task) for df in frames]

    report: dict = {
        "task": args.task,
        "n_admissions": int(len(frames[0])),
        "n_runs": len(frames),
    }
    if len(frames) == 1:
        report["metrics"] = per_run[0]
    else:
        keys = per_run[0].keys()
        report["per_run_metrics"] = per_run
        report["summary_mean_sd"] = {
            k: {
                "mean": float(np.mean([r[k] for r in per_run])),
                "sd": float(np.std([r[k] for r in per_run], ddof=1)),
            }
            for k in keys
        }

    if args.task == "los" and args.los_train_median is not None:
        y_true = frames[0]["label"].to_numpy()
        report["constant_baseline_mae"] = float(np.mean(np.abs(y_true - args.los_train_median)))

    if args.compare_to is not None:
        if len(frames) != 1:
            raise ValueError("--compare-to expects a single --predictions file")
        df_a = frames[0]
        df_b = _load_predictions(args.compare_to)
        merged = df_a.merge(df_b, on="id", suffixes=("_a", "_b"), validate="one_to_one")
        if not np.allclose(merged["label_a"].to_numpy(), merged["label_b"].to_numpy(), atol=1e-5):
            raise ValueError("Labels differ between compared prediction files")
        patient_ids = merged["id"].str.split("_").str[0].to_numpy()
        report["paired_bootstrap"] = paired_bootstrap_ci(
            y_true=merged["label_a"].to_numpy(),
            pred_a=merged["prediction_a"].to_numpy(),
            pred_b=merged["prediction_b"].to_numpy(),
            patient_ids=patient_ids,
            task=args.task,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
