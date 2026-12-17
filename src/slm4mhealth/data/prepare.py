"""MIMIC-IV cohort preparation, patient-stratified 80/10/10 splitting, and SFT manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from slm4mhealth.config import TASKS
from slm4mhealth.data.masking import NOTE_MASK_POLICY_VERSION, mask_note_target_language

SEED = 42
TASK_SEEDS = {"mortality": 11, "readmission": 23, "los": 37}


def final_label(record: dict, task: str) -> float:
    """Return the scalar admission-level target from a split record."""
    value = record[f"y_{task}"]
    if isinstance(value, (list, tuple, np.ndarray)):
        value = value[-1]
    return float(value)


def ids_fingerprint(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


def _rng(seed: int, task: str, stream: int) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), TASK_SEEDS[task], int(stream)])
    )


def _binary_prefixes(
    labels: np.ndarray,
    sizes: Sequence[int],
    seed: int,
    task: str,
) -> dict[int, np.ndarray]:
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    _rng(seed, task, 1).shuffle(positive)
    _rng(seed, task, 0).shuffle(negative)
    prevalence = len(positive) / len(labels)

    subsets: dict[int, np.ndarray] = {}
    for size in sizes:
        if size == len(labels):
            selected = np.arange(len(labels))
        else:
            n_positive = int(round(size * prevalence))
            n_positive = min(max(n_positive, 1), len(positive), size - 1)
            n_negative = size - n_positive
            if n_negative > len(negative):
                n_negative = len(negative)
                n_positive = size - n_negative
            selected = np.concatenate([positive[:n_positive], negative[:n_negative]])
        subsets[size] = np.sort(selected)
    return subsets


def _los_order(labels: np.ndarray, seed: int, bins: int = 16) -> np.ndarray:
    codes = np.asarray(
        pd.qcut(labels, q=bins, labels=False, duplicates="drop"), dtype=int
    )
    groups: list[list[int]] = []
    for code in sorted(np.unique(codes)):
        indices = np.flatnonzero(codes == code)
        _rng(seed, "los", int(code)).shuffle(indices)
        groups.append(indices.tolist())

    order: list[int] = []
    cursor = 0
    while len(order) < len(labels):
        appended = False
        for group in groups:
            if cursor < len(group):
                order.append(group[cursor])
                appended = True
        if not appended:
            break
        cursor += 1
    if len(order) != len(labels) or len(set(order)) != len(labels):
        raise RuntimeError("LOS stratified ordering did not cover the training split")
    return np.asarray(order, dtype=int)


def build_sft_manifest(
    train_records: Sequence[dict],
    task: str,
    size: int = 512,
    seed: int = SEED,
) -> dict:
    """Deterministically select a stratified subset of training admissions for SFT."""
    if task not in TASKS:
        raise ValueError(f"Unsupported task: {task}")
    if size <= 0 or size > len(train_records):
        raise ValueError(f"Invalid size {size} for {len(train_records)} training records")

    labels = np.asarray([final_label(r, task) for r in train_records])
    if task in {"mortality", "readmission"}:
        indices = _binary_prefixes(labels, [size], seed, task)[size].tolist()
        selected_labels = labels[indices]
        label_summary = {
            "n_positive": int((selected_labels == 1).sum()),
            "n_negative": int((selected_labels == 0).sum()),
            "prevalence": float((selected_labels == 1).mean()),
        }
    else:
        order = _los_order(labels, seed)
        indices = np.sort(order[:size]).tolist()
        selected_labels = labels[indices]
        label_summary = {
            "mean": float(selected_labels.mean()),
            "std": float(selected_labels.std()),
            "median": float(np.median(selected_labels)),
        }

    selected_ids = [str(train_records[i]["id"]) for i in indices]
    return {
        "task": task,
        "size": int(size),
        "seed": int(seed),
        "selected_indices": indices,
        "selected_ids": selected_ids,
        "selected_ids_fingerprint": ids_fingerprint(selected_ids),
        "label_summary": label_summary,
    }


def _extract_admission_notes(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-timestamp EHR rows to one discharge-summary row per admission.

    In ``mimic4_discharge_note_ehr.parquet``, the discharge note text is stored
    on the first timestamp row of each ``RecordID`` and blanked on subsequent rows.
    """
    cols = ["RecordID", "PatientID", "AdmissionID", "Outcome", "LOS", "Text"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Input parquet is missing required columns: {missing}")
    ordered = (
        df.sort_values(["RecordID", "RecordTime"], kind="stable")
        if "RecordTime" in df.columns
        else df
    )
    first_rows = ordered.groupby("RecordID", sort=False).first().reset_index()
    # Ensure non-empty text is recovered if any admission had blank first row
    non_empty = ordered[ordered["Text"].fillna("").astype(str).str.strip() != ""]
    if not non_empty.empty:
        text_map = non_empty.groupby("RecordID", sort=False)["Text"].first()
        first_rows["Text"] = first_rows["RecordID"].map(text_map).fillna(first_rows["Text"])
    return first_rows


def prepare_mimic_iv_splits(
    merged_parquet: Path,
    mimic_iv_dir: Path,
    output_dir: Path,
    seed: int = SEED,
    sft_size: int = 512,
) -> dict:
    """Build masked, patient-stratified 80/10/10 splits and n=512 SFT manifests.

    Parameters
    ----------
    merged_parquet:
        Path to ``mimic4_discharge_note_ehr.parquet`` produced by ``mimic_preprocessor``.
    mimic_iv_dir:
        Path to the PhysioNet MIMIC-IV v2.2 directory containing ``hosp/admissions.csv``
        and ``icu/icustays.csv`` (`.csv` or `.csv.gz` are both supported).
    output_dir:
        Directory where ``train_data.pkl``, ``val_data.pkl``, ``test_data.pkl``,
        ``los_info.pkl``, and ``manifests/`` will be written.
    """
    output_dir = Path(output_dir)
    split_dir = output_dir / "split"
    manifest_dir = output_dir / "manifests"
    split_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_parquet(merged_parquet)
    adm_df = _extract_admission_notes(raw_df)

    # Locate admissions.csv(.gz) and icustays.csv(.gz)
    hosp_path = mimic_iv_dir / "hosp" / "admissions.csv"
    if not hosp_path.exists():
        hosp_path = mimic_iv_dir / "hosp" / "admissions.csv.gz"
    icu_path = mimic_iv_dir / "icu" / "icustays.csv"
    if not icu_path.exists():
        icu_path = mimic_iv_dir / "icu" / "icustays.csv.gz"

    admissions = pd.read_csv(
        hosp_path,
        usecols=["subject_id", "hadm_id", "admittime", "dischtime", "hospital_expire_flag"],
    )
    admissions["admittime"] = pd.to_datetime(admissions["admittime"], errors="coerce")
    admissions["dischtime"] = pd.to_datetime(admissions["dischtime"], errors="coerce")
    admissions = admissions.sort_values(["subject_id", "admittime", "hadm_id"], kind="stable")
    admissions["next_hospital_admittime"] = admissions.groupby("subject_id")["admittime"].shift(-1)
    gap_days = (admissions["next_hospital_admittime"] - admissions["dischtime"]).dt.total_seconds() / 86400.0
    admissions["hospital_readmission_30d"] = (gap_days.gt(0) & gap_days.le(30)).astype(int)

    adm_lookup = admissions.set_index("hadm_id")
    adm_df["y_readmission"] = adm_df["AdmissionID"].map(adm_lookup["hospital_readmission_30d"])
    adm_df["y_mortality"] = adm_df["AdmissionID"].map(adm_lookup["hospital_expire_flag"])
    if adm_df["y_readmission"].isna().any() or adm_df["y_mortality"].isna().any():
        raise ValueError("Some eligible admissions are missing labels in hosp/admissions.csv")
    adm_df["y_readmission"] = adm_df["y_readmission"].astype(int)
    adm_df["y_mortality"] = adm_df["y_mortality"].astype(int)

    # Final ICU stay length of stay in hours
    icustays = pd.read_csv(icu_path, usecols=["hadm_id", "stay_id", "intime", "los"])
    last_icu = (
        icustays.sort_values(["hadm_id", "intime", "stay_id"], kind="stable")
        .groupby("hadm_id")
        .tail(1)
        .set_index("hadm_id")
    )
    adm_df["los_hours"] = adm_df["AdmissionID"].map(last_icu["los"]) * 24.0
    if adm_df["los_hours"].isna().any():
        raise ValueError("Some eligible admissions are missing final ICU LOS in icu/icustays.csv")

    # Apply target-language masking
    raw_notes = adm_df["Text"].fillna("").astype(str)
    masked_notes = raw_notes.map(mask_note_target_language)
    n_masked = int((raw_notes != masked_notes).sum())
    adm_df["x_note"] = masked_notes

    # Patient-stratified 80/10/10 split on joint (mortality, readmission) status
    # Stratify using original Outcome + Readmission to match paper's exact split
    adm_df = adm_df.sort_values("RecordID", kind="stable").reset_index(drop=True)
    grouped = adm_df.groupby("PatientID", sort=True)
    patients = np.array(list(grouped.groups.keys()))
    patient_strata = np.array(
        [
            f"{int(group['Outcome'].max())}_{int(group['y_readmission'].max())}"
            for _, group in grouped
        ]
    )
    stratum_by_patient = dict(zip(patients, patient_strata))

    train_patients, heldout_patients = train_test_split(
        patients, test_size=0.20, random_state=seed, stratify=patient_strata
    )
    heldout_strata = np.array([stratum_by_patient[p] for p in heldout_patients])
    val_patients, test_patients = train_test_split(
        heldout_patients, test_size=0.50, random_state=seed, stratify=heldout_strata
    )

    assert set(train_patients).isdisjoint(val_patients)
    assert set(train_patients).isdisjoint(test_patients)
    assert set(val_patients).isdisjoint(test_patients)

    train_frame = adm_df[adm_df["PatientID"].isin(train_patients)].copy()
    val_frame = adm_df[adm_df["PatientID"].isin(val_patients)].copy()
    test_frame = adm_df[adm_df["PatientID"].isin(test_patients)].copy()

    # Compute LOS normalization statistics on the training split (5%-95% quantile range)
    q05, q95 = train_frame["los_hours"].quantile([0.05, 0.95])
    trimmed = train_frame["los_hours"][
        (train_frame["los_hours"] >= q05) & (train_frame["los_hours"] <= q95)
    ]
    los_mean = float(trimmed.mean())
    los_std = float(trimmed.std())
    los_info = {
        "los_mean": los_mean,
        "los_std": los_std,
        "train_median_hours": float(train_frame["los_hours"].median()),
        "large_los": float(train_frame["los_hours"].max()),
        "threshold": float(train_frame["los_hours"].median()),
    }

    def to_records(frame: pd.DataFrame) -> list[dict]:
        records = []
        for row in frame.itertuples(index=False):
            norm_los = (float(row.los_hours) - los_mean) / los_std
            records.append(
                {
                    "id": str(row.RecordID),
                    "patient_id": str(row.PatientID),
                    "admission_id": int(row.AdmissionID),
                    "x_note": str(row.x_note),
                    "y_mortality": [int(row.y_mortality)],
                    "y_readmission": [int(row.y_readmission)],
                    "y_los": [float(norm_los)],
                    "los_hours": float(row.los_hours),
                }
            )
        return records

    train_records = to_records(train_frame)
    val_records = to_records(val_frame)
    test_records = to_records(test_frame)

    pd.to_pickle(train_records, split_dir / "train_data.pkl")
    pd.to_pickle(val_records, split_dir / "val_data.pkl")
    pd.to_pickle(test_records, split_dir / "test_data.pkl")
    pd.to_pickle(los_info, split_dir / "los_info.pkl")

    # Build deterministic seed-42 n=512 SFT manifests for each task
    for task in TASKS:
        manifest = build_sft_manifest(train_records, task=task, size=min(sft_size, len(train_records)), seed=seed)
        (manifest_dir / f"{task}_n{manifest['size']}_seed{seed}.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )

    summary = {
        "mask_policy_version": NOTE_MASK_POLICY_VERSION,
        "n_patients": int(len(patients)),
        "n_admissions": int(len(adm_df)),
        "n_notes_masked": n_masked,
        "splits": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
        },
        "los_info": los_info,
    }
    (split_dir / "cohort_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
