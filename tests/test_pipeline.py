"""Unit and integration tests for SLM4MobileHealth."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from slm4mhealth.config import MODELS
from slm4mhealth.data.masking import MASK_TOKEN, mask_note_target_language
from slm4mhealth.data.prepare import build_sft_manifest, prepare_mimic_iv_splits
from slm4mhealth.efficiency.energy import energy_values
from slm4mhealth.evaluation.metrics import compute_metrics, paired_bootstrap_ci
from slm4mhealth.prompting.runner import (
    format_prompt,
    make_support_block,
    parse_prediction,
    select_supports,
)
from slm4mhealth.selection.policies import (
    apply_input_policy,
    head_tail,
    random_chunks,
    select_task_aware,
)


class WhitespaceTokenizer:
    """Minimal deterministic tokenizer for fast CPU unit tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        return [abs(hash(tok)) % 100_000 for tok in text.split()]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"w{i % 97}" for i in ids)


def test_target_language_masking():
    note = (
        "Patient admitted with septic shock and respiratory failure.\n"
        "Discharge Disposition: Expired\n"
        "He was readmitted 10 days later.\n"
        "ICU length of stay was 4 days.\n"
        "Blood pressure stabilized on norepinephrine."
    )
    masked = mask_note_target_language(note)
    assert "septic shock" in masked
    assert "Blood pressure stabilized" in masked
    assert "Expired" not in masked
    assert "readmitted" not in masked
    assert "length of stay" not in masked
    assert masked.count(MASK_TOKEN) == 3


def test_input_policies_respect_exact_budget_and_order():
    tok = WhitespaceTokenizer()
    note = "\n".join(
        [
            "History of present illness with mild headache and normal labs.",
            "Developed severe septic shock requiring vasopressor and ventilation.",
            "Social history notable for retired teacher living with spouse.",
            "Acute renal failure with elevated lactate in intensive care.",
            "Discharged home with outpatient follow-up instructions.",
        ]
    )

    sel_lex = select_task_aware(note, "mortality", tok, budget=22, method="lexical")
    assert sel_lex.retained_tokens <= 22
    assert "septic shock" in sel_lex.text
    assert "renal failure" in sel_lex.text
    # Original order preserved
    assert sel_lex.text.index("septic shock") < sel_lex.text.index("renal failure")

    sel_bm25 = select_task_aware(note, "mortality", tok, budget=22, method="bm25")
    assert sel_bm25.retained_tokens <= 22

    ht_text, ht_len, truncated = head_tail(note, tok, budget=15)
    assert truncated is True
    assert ht_len <= 15
    assert "[NOTE_MIDDLE_TRUNCATED]" in ht_text

    rc_text_1, rc_len_1 = random_chunks(note, tok, budget=20, seed=42, record_id="100_1")
    rc_text_2, _ = random_chunks(note, tok, budget=20, seed=42, record_id="100_1")
    assert rc_len_1 <= 20
    assert rc_text_1 == rc_text_2

    full_text, orig, ret = apply_input_policy(note, "mortality", "full_input", tok)
    assert full_text == note
    assert orig == ret


def test_prompt_parsing_and_fewshot_supports():
    assert parse_prediction('{"risk": 0.42}', "mortality") == (0.42, "ok", True)
    assert parse_prediction('```json\n{"risk": 0.8}\n```', "readmission") == (0.8, "fenced_json", False)
    assert parse_prediction('{"risk": 1.5}', "mortality")[0] is None
    assert parse_prediction('{"los_hours": 48.5}', "los") == (48.5, "ok", True)
    assert parse_prediction('{"los_hours": -2}', "los")[0] is None
    assert parse_prediction("The risk is 0.5", "mortality")[0] is None

    tok = WhitespaceTokenizer()
    train_rows = [
        {
            "id": f"p{i}_a{i}",
            "x_note": f"patient {i} admitted for care with stable vitals and routine labs",
            "y_mortality": [i % 2],
            "y_readmission": [i % 2],
            "y_los": [float(i - 20) / 10.0],
            "los_hours": float(10 + i * 2),
        }
        for i in range(40)
    ]
    supports = select_supports(train_rows, "mortality", n_shot=16)
    assert len(supports) == 16
    assert sum(int(r["y_mortality"][-1]) for r in supports) == 8
    block = make_support_block(
        supports, "mortality", tok, los_info={"los_mean": 50.0, "los_std": 20.0}, excerpt_tokens=8
    )
    assert len(block.splitlines()) == 16
    prompt = format_prompt("sample note", "mortality", tok, MODELS["Qwen3-4B"], block)
    assert "Labeled training examples" in prompt
    assert "hospital_expire_flag=1" in prompt


def test_prepare_mimic_iv_splits_and_manifest(tmp_path: Path):
    # Create synthetic MIMIC-IV tables for 40 patients (patient-stratified 80/10/10)
    n_patients = 40
    adm_rows = []
    icu_rows = []
    parquet_rows = []
    for i in range(n_patients):
        subj = 1000 + i
        hadm = 20000 + i
        outcome = 1 if i % 4 == 0 else 0
        adm_rows.append(
            {
                "subject_id": subj,
                "hadm_id": hadm,
                "admittime": "2150-01-01 00:00:00",
                "dischtime": "2150-01-05 00:00:00",
                "hospital_expire_flag": outcome,
            }
        )
        icu_rows.append(
            {
                "hadm_id": hadm,
                "stay_id": 30000 + i,
                "intime": "2150-01-01 01:00:00",
                "los": 1.5 + (i % 5) * 0.5,
            }
        )
        parquet_rows.append(
            {
                "RecordID": f"{subj}_{hadm}",
                "PatientID": subj,
                "AdmissionID": hadm,
                "RecordTime": 1.0,
                "Outcome": outcome,
                "LOS": (1.5 + (i % 5) * 0.5) * 24.0,
                "Text": f"Patient {subj} admitted. Discharge Disposition: Home.",
            }
        )
        # Second timestamp row with blank Text (mirrors mimic_iv_processor.py merge output)
        parquet_rows.append(
            {
                "RecordID": f"{subj}_{hadm}",
                "PatientID": subj,
                "AdmissionID": hadm,
                "RecordTime": 2.0,
                "Outcome": outcome,
                "LOS": (1.5 + (i % 5) * 0.5) * 24.0,
                "Text": "",
            }
        )

    raw_dir = tmp_path / "mimiciv"
    (raw_dir / "hosp").mkdir(parents=True)
    (raw_dir / "icu").mkdir(parents=True)
    pd.DataFrame(adm_rows).to_csv(raw_dir / "hosp" / "admissions.csv", index=False)
    pd.DataFrame(icu_rows).to_csv(raw_dir / "icu" / "icustays.csv", index=False)
    parquet_path = tmp_path / "mimic4_discharge_note_ehr.parquet"
    pd.DataFrame(parquet_rows).to_parquet(parquet_path, index=False)

    out_dir = tmp_path / "prepared"
    summary = prepare_mimic_iv_splits(
        merged_parquet=parquet_path,
        mimic_iv_dir=raw_dir,
        output_dir=out_dir,
        seed=42,
        sft_size=16,
    )
    assert summary["n_patients"] == n_patients
    assert summary["splits"]["train"] == 32
    assert summary["splits"]["val"] == 4
    assert summary["splits"]["test"] == 4

    train_data = pd.read_pickle(out_dir / "split" / "train_data.pkl")
    val_data = pd.read_pickle(out_dir / "split" / "val_data.pkl")
    test_data = pd.read_pickle(out_dir / "split" / "test_data.pkl")
    assert {r["patient_id"] for r in train_data}.isdisjoint({r["patient_id"] for r in val_data})
    assert {r["patient_id"] for r in train_data}.isdisjoint({r["patient_id"] for r in test_data})
    assert MASK_TOKEN in train_data[0]["x_note"]

    manifest = build_sft_manifest(train_data, "mortality", size=16, seed=42)
    assert len(manifest["selected_indices"]) == 16


def test_metrics_bootstrap_and_energy():
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    pred_a = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.85, 0.2, 0.7])
    pred_b = np.array([0.4, 0.5, 0.6, 0.55, 0.45, 0.5, 0.4, 0.5])
    patients = np.array(["p1", "p1", "p2", "p3", "p4", "p5", "p6", "p7"])

    m = compute_metrics(y_true, pred_a, "mortality")
    assert m["auprc"] == pytest.approx(1.0)
    assert m["auroc"] == pytest.approx(1.0)

    ci = paired_bootstrap_ci(y_true, pred_a, pred_b, patients, "mortality", n_resamples=100, seed=42)
    assert ci["delta"] > 0
    assert ci["ci_low"] <= ci["delta"] <= ci["ci_high"]

    ev = energy_values(start_mj=100_000, end_mj=250_000, n=10, seconds=5.0)
    assert ev["gpu_energy_joules"] == pytest.approx(150.0)
    assert ev["gpu_energy_j_per_admission"] == pytest.approx(15.0)
    assert ev["average_gpu_power_watts"] == pytest.approx(30.0)


@pytest.mark.parametrize(
    "script_name",
    [
        "preprocess_mimic.py",
        "prepare_data.py",
        "run_prompting.py",
        "run_sft.py",
        "run_efficiency.py",
        "evaluate.py",
    ],
)
def test_cli_scripts_runnable(script_name: str):
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / script_name
    result = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "usage:" in result.stdout.lower()


def test_evaluate_cli_end_to_end(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    pred_a = tmp_path / "a.jsonl"
    pred_b = tmp_path / "b.jsonl"
    rows_a = [
        {"id": "1_10", "label": 0, "prediction": 0.1},
        {"id": "2_20", "label": 1, "prediction": 0.9},
        {"id": "3_30", "label": 0, "prediction": 0.2},
        {"id": "4_40", "label": 1, "prediction": 0.8},
    ]
    rows_b = [
        {"id": "1_10", "label": 0, "prediction": 0.4},
        {"id": "2_20", "label": 1, "prediction": 0.6},
        {"id": "3_30", "label": 0, "prediction": 0.5},
        {"id": "4_40", "label": 1, "prediction": 0.55},
    ]
    pred_a.write_text("\n".join(json.dumps(r) for r in rows_a) + "\n")
    pred_b.write_text("\n".join(json.dumps(r) for r in rows_b) + "\n")

    res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "evaluate.py"),
            "--task",
            "mortality",
            "--predictions",
            str(pred_a),
            "--compare-to",
            str(pred_b),
            "--n-resamples",
            "50",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    assert payload["metrics"]["auprc"] == pytest.approx(1.0)
    assert "paired_bootstrap" in payload


def test_integrated_mimic_preprocessor_import_and_configs(tmp_path: Path):
    from mimic_preprocessor.mimic_iv_processor import MIMICIVProcessor
    from mimic_preprocessor.utils import preprocess_text

    assert preprocess_text("Patient ___ admitted.\n\nStable!") == "patient admitted. stable!"
    ehr_dir = tmp_path / "ehr"
    (ehr_dir / "hosp").mkdir(parents=True)
    (ehr_dir / "hosp" / "patients.csv.gz").write_bytes(b"")
    note_dir = tmp_path / "note"
    note_dir.mkdir()
    proc = MIMICIVProcessor(
        data_dir=str(ehr_dir),
        note_dir=str(note_dir),
        processed_dir=str(tmp_path / "out"),
    )
    assert not (note_dir / "processed").exists()
    assert proc._resolve_csv(str(ehr_dir), "hosp", "patients.csv").endswith("patients.csv.gz")
    assert Path(proc._config_path("config.toml")).exists()
    assert Path(proc._config_path("mimic4_item2var.csv")).exists()


def test_evaluate_cli_multiseed_and_los_baseline(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    s1 = tmp_path / "seed42.jsonl"
    s2 = tmp_path / "seed43.jsonl"
    rows1 = [{"id": "1_1", "label": 40.0, "prediction": 50.0}, {"id": "2_2", "label": 60.0, "prediction": 50.0}]
    rows2 = [{"id": "1_1", "label": 40.0, "prediction": 46.0}, {"id": "2_2", "label": 60.0, "prediction": 54.0}]
    s1.write_text("\n".join(json.dumps(r) for r in rows1) + "\n")
    s2.write_text("\n".join(json.dumps(r) for r in rows2) + "\n")

    res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "evaluate.py"),
            "--task",
            "los",
            "--predictions",
            str(s1),
            str(s2),
            "--los-train-median",
            "45.86",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    assert payload["n_runs"] == 2
    assert payload["summary_mean_sd"]["mae"]["mean"] == pytest.approx(8.0)
    assert payload["constant_baseline_mae"] == pytest.approx(10.0)
