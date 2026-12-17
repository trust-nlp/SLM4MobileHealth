#!/usr/bin/env python3
"""Run integrated MIMIC-IV v2.2 + MIMIC-IV-Note v2.2 preprocessing (with GCS total fix)."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge raw PhysioNet MIMIC-IV v2.2 EHR tables and MIMIC-IV-Note v2.2 discharge summaries."
    )
    parser.add_argument(
        "--mimic4-ehr-dir",
        type=Path,
        required=True,
        help="Path to raw PhysioNet MIMIC-IV v2.2 directory (containing hosp/ and icu/).",
    )
    parser.add_argument(
        "--mimic4-note-dir",
        type=Path,
        required=True,
        help="Path to raw PhysioNet MIMIC-IV-Note v2.2 directory (containing note/discharge.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/mimic-iv/raw_merged"),
        help="Output directory for mimic4_discharge_note_ehr.parquet (default: data/mimic-iv/raw_merged).",
    )
    parser.add_argument(
        "--parts",
        nargs="+",
        choices=("ehr", "note", "icd"),
        default=["ehr", "note"],
        help="MIMIC-IV components to process (default: ehr note).",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Skip merging EHR and discharge note tables after processing.",
    )
    parser.add_argument("--log-file", type=str, default=None, help="Optional log file path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from mimic_preprocessor.mimic_iv_processor import MIMICIVProcessor

    processor = MIMICIVProcessor(
        data_dir=str(args.mimic4_ehr_dir),
        note_dir=str(args.mimic4_note_dir),
        processed_dir=str(args.output_dir),
        log_file=args.log_file,
        one_hot_encode_categorical=False,
    )
    processor.process(parts=args.parts, merge_ehr_note=not args.no_merge)


if __name__ == "__main__":
    main()
