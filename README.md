# SLM4MobileHealth

Official replication repository for **"Mobilizing Patient Outcome Analysis by Small Language Models"** (accepted at **IEEE ICHI 2027**).

**Authors:** Ibra Niang<sup>1</sup>, Yu Wu<sup>2</sup>, Franck Dernoncourt<sup>3</sup>, Ryan A. Rossi<sup>3</sup>, I-Chan Huang<sup>4</sup>, Qiunan Zhang<sup>5</sup>, Xiaolei Huang<sup>2*</sup>
<sup>1</sup>University of Memphis · <sup>2</sup>University of Missouri · <sup>3</sup>Adobe Research · <sup>4</sup>St. Jude Children's Research Hospital · <sup>5</sup>Alabama State University
<sup>*</sup>Corresponding author: Xiaolei Huang (`xiaolei.huang@missouri.edu`)

---

## Overview

Processing lengthy clinical discharge summaries (~2,700 tokens on average in MIMIC-IV) imposes substantial memory, latency, and energy costs on small language models (SLMs). This repository implements our controlled systems evaluation across:

- **Tasks (MIMIC-IV v2.2 + MIMIC-IV-Note v2.2; 65,330 admissions, 50,253 patients):**
  - **In-hospital mortality** (`hospital_expire_flag`, primary metric: AUPRC)
  - **Observed 30-day readmission** (subsequent hospital admission within 30 days of discharge, primary metric: AUPRC)
  - **Final ICU length of stay (LOS)** (hours, primary metric: MAE)
- **Input Policies:**
  - `full_input`: full masked discharge summary
  - `head_tail`: 65%/35% positional truncation with `[NOTE_MIDDLE_TRUNCATED]`
  - `task_aware`: sentence/line relevance ranking against predefined outcome vocabularies, preserving original order within task-specific budgets (**1,024 tokens / CPU `all-MiniLM-L6-v2` semantic** for mortality; **256 tokens / lexical** for readmission; **512 tokens / lexical** for LOS)
  - `random_chunks`: deterministic 3-seed sentence-level compression control
- **Adaptation Regimes:** Zero-shot prompting, 16-shot prompting (8-token masked excerpts), and NF4 QLoRA supervised fine-tuning (512 training labels, scalar prediction head, seeds 42/43/44).
- **Models:**
  - **4B SLMs:** `Gemma-3-4B-IT`, `Qwen3-4B`, `MedGemma-4B-IT`
  - **27B–32B Comparators:** `Gemma-3-27B-IT`, `Qwen3-32B`, `MedGemma-27B-IT`
- **Systems Efficiency Profiling:** Retained tokens, end-to-end latency/throughput (including selection overhead), peak allocated GPU memory (GiB), and NVML cumulative GPU energy (J/admission).

---

## Repository Structure

```text
SLM4MobileHealth/
├── README.md
├── LICENSE
├── pyproject.toml
├── src/
│   ├── mimic_preprocessor/            # Integrated MIMIC-IV preprocessor (adapted from PKU-AICare/mimic_preprocessor + GCS fix)
│   │   ├── mimic_iv_processor.py
│   │   ├── utils.py
│   │   └── configs/
│   │       ├── config.toml            # Static MIMIC-IV variable schema
│   │       └── mimic4_item2var.csv    # Static chartevents itemid mapping (no patient data)
│   └── slm4mhealth/                   # Clinical benchmark & SLM pipeline (adapted from yhzhu99/ehr-llm-benchmark)
│       ├── config.py                  # Model specs, task budgets, prompts
│       ├── data/
│       │   ├── masking.py             # sentence-target-v1 outcome-language masking
│       │   └── prepare.py             # 80/10/10 patient-stratified split & n=512 SFT manifests
│       ├── selection/
│       │   └── policies.py            # full_input, head_tail, task_aware (lexical/BM25/semantic), random_chunks
│       ├── prompting/
│       │   └── runner.py              # Zero-shot & 16-shot bf16 prompting + JSON parser
│       ├── sft/
│       │   └── model.py               # NF4 QLoRA + scalar prediction head training & efficiency replay
│       ├── efficiency/
│       │   └── energy.py              # NVML cumulative GPU energy counter
│       └── evaluation/
│           └── metrics.py             # AUPRC/AUROC/Brier/MAE + paired patient-clustered bootstrap CIs
├── scripts/
│   ├── preprocess_mimic.py            # Step 1a: run integrated mimic_preprocessor on raw MIMIC-IV + MIMIC-IV-Note
│   ├── prepare_data.py                # Step 1b: cohort split, masking, and n=512 SFT manifests
│   ├── run_prompting.py               # Step 2: zero-shot / 16-shot prompting
│   ├── run_sft.py                     # Step 3: NF4 QLoRA SFT training & test evaluation
│   ├── run_efficiency.py              # Step 4: throughput, peak GPU memory & NVML energy profiling
│   └── evaluate.py                    # Step 5: metrics & paired 1,000-resample patient bootstrap CIs
└── tests/
    └── test_pipeline.py               # CPU unit & CLI integration tests
```

> **Data Privacy Notice:** No MIMIC-IV patient records, discharge notes, admission IDs, logs, or model checkpoints are included in this repository. All data and outputs are ignored via `.gitignore`.

---

## Environment Setup

Requires Python `>=3.11` and a CUDA-capable GPU (experiments in the paper were run on NVIDIA H100 GPUs).

```bash
git clone git@github.com:trust-nlp/SLM4MobileHealth.git
cd SLM4MobileHealth

# Using uv (recommended)
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# Or using pip
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### Model Access
- Authenticate with Hugging Face (`huggingface-cli login`) and accept the model licenses for `google/gemma-3-4b-it`, `google/medgemma-4b-it`, `google/gemma-3-27b-it`, and `google/medgemma-27b-it`.
- For offline/air-gapped compute clusters, set `HF_HOME` to your Hugging Face cache and optionally set `SLM4MHEALTH_MINILM_PATH` to your local `sentence-transformers/all-MiniLM-L6-v2` snapshot directory.

---

## Step-by-Step Replication

### Step 1: PhysioNet MIMIC-IV Acquisition & Preprocessing

1. **Obtain MIMIC-IV data from PhysioNet** (requires CITI training and PhysioNet credentialing):
   - [MIMIC-IV v2.2](https://physionet.org/content/mimiciv/2.2/)
   - [MIMIC-IV-Note v2.2](https://physionet.org/content/mimic-iv-note/2.2/)

2. **Merge EHR + discharge notes using the integrated `mimic_preprocessor`** (includes our GCS total `min_count=3` / nullable `Int64` fix, built-in static schema configs, automatic `.csv` / `.csv.gz` support, and read-only raw directory safety—no external clone, patch, or manual decompression needed):
   ```bash
   python scripts/preprocess_mimic.py \
       --mimic4-ehr-dir /path/to/mimiciv/2.2 \
       --mimic4-note-dir /path/to/mimic-iv-note/2.2 \
       --output-dir data/mimic-iv/raw_merged
   ```
   This produces `data/mimic-iv/raw_merged/mimic4_discharge_note_ehr.parquet`.

3. **Build masked 80/10/10 patient-stratified splits and deterministic `n=512` SFT manifests:**
   ```bash
   python scripts/prepare_data.py \
       --merged-parquet data/mimic-iv/raw_merged/mimic4_discharge_note_ehr.parquet \
       --mimic-iv-dir /path/to/mimiciv/2.2 \
       --output-dir data/mimic-iv \
       --seed 42 \
       --sft-size 512
   ```
   This applies `sentence-target-v1` target-language masking, aligns `hospital_expire_flag`, observed 30-day hospital readmission, and final ICU stay LOS (hours), and writes:
   - `data/mimic-iv/split/{train,val,test}_data.pkl` (52,219 / 6,553 / 6,558 admissions from 50,253 patients)
   - `data/mimic-iv/split/los_info.pkl`
   - `data/mimic-iv/manifests/{mortality,readmission,los}_n512_seed42.json`

---

### Step 2: Zero-Shot and 16-Shot Prompting (Tables I & III)

Run frozen `bf16` prompting under `full_input`, `head_tail`, `task_aware`, or `random_chunks`:

```bash
# Zero-shot mortality with task-aware selection (default: 1,024 tokens, CPU MiniLM semantic)
python scripts/run_prompting.py \
    --model Gemma-3-4B-IT \
    --task mortality \
    --policy task_aware \
    --split test \
    --n-shot 0 \
    --output-dir outputs/prompting/Gemma-3-4B-IT/0shot/mortality/task_aware

# 16-shot readmission with head-tail truncation (default: 256 tokens)
python scripts/run_prompting.py \
    --model Qwen3-4B \
    --task readmission \
    --policy head_tail \
    --split test \
    --n-shot 16 \
    --output-dir outputs/prompting/Qwen3-4B/16shot/readmission/head_tail

# Random-chunk validation control (seeds 42, 43, 44)
python scripts/run_prompting.py \
    --model MedGemma-4B-IT \
    --task mortality \
    --policy random_chunks \
    --split val \
    --selection-seed 42 \
    --output-dir outputs/prompting/MedGemma-4B-IT/0shot/mortality/random_seed42
```

> Add `--limit 5` for a quick smoke test before launching a full evaluation.

#### Selector Configuration Pilot (512-Patient Validation Sweep)
To reproduce the validation pilot comparing `lexical`, `bm25`, and `semantic` scorers across budgets `256, 512, 1024, 2048` on `Gemma-3-4B-IT`:

```bash
for task in mortality readmission los; do
  for method in lexical bm25 semantic; do
    for budget in 256 512 1024 2048; do
      python scripts/run_prompting.py \
          --model Gemma-3-4B-IT --task "$task" --policy task_aware \
          --method "$method" --budget "$budget" --split val --limit 512 \
          --output-dir "outputs/pilot/${task}_${method}_${budget}"
    done
  done
done
```

#### Full Prompting Grid (Tables I & III)
- **4B Zero-Shot & 16-Shot (Test):** Loop `--model` over `Gemma-3-4B-IT Qwen3-4B MedGemma-4B-IT`, `--task` over `mortality readmission los`, `--policy` over `full_input head_tail task_aware`, and `--n-shot` over `0 16`.
- **27B–32B Zero-Shot (Test):** Same loop with `--model` in `Gemma-3-27B-IT Qwen3-32B MedGemma-27B-IT` and `--n-shot 0`.
- **Random-Chunk Control (Validation):** Loop `--selection-seed` over `42 43 44` with `--policy random_chunks --split val`.

---

### Step 3: Supervised Fine-Tuning (Tables I & III)

Train NF4 QLoRA (`r=8`, `alpha=16`, `dropout=0.1`, AdamW `lr=2e-4`, effective batch size 16, max 5 epochs, early-stopping patience 2) on the 512-admission training manifest across seeds `42`, `43`, `44`:

```bash
# Qwen3-4B SFT (mortality, task_aware, seed 42)
python scripts/run_sft.py \
    --model Qwen3-4B \
    --task mortality \
    --policy task_aware \
    --seed 42 \
    --output-dir outputs/sft/Qwen3-4B/mortality/task_aware/seed42

# Gemma-3-4B-IT / MedGemma-4B-IT SFT (use --gemma-flex-attention to match paper protocol)
python scripts/run_sft.py \
    --model Gemma-3-4B-IT \
    --task mortality \
    --policy full_input \
    --seed 42 \
    --gemma-flex-attention \
    --output-dir outputs/sft/Gemma-3-4B-IT/mortality/full_input/seed42
```

Large-model comparators (`Qwen3-32B`, `Gemma-3-27B-IT`, `MedGemma-27B-IT`) use the exact same script with `--model <MODEL_NAME>`. Before test scoring, `scripts/run_sft.py` reloads `best-model.ckpt` and verifies that validation predictions match the saved best-epoch predictions within `< 1e-2`.

#### Full 81-Run 4B SFT Grid (Table I)
```bash
for model in Gemma-3-4B-IT Qwen3-4B MedGemma-4B-IT; do
  flex_flag=""
  if [[ "$model" != "Qwen3-4B" ]]; then flex_flag="--gemma-flex-attention"; fi
  for task in mortality readmission los; do
    for policy in full_input head_tail task_aware; do
      for seed in 42 43 44; do
        python scripts/run_sft.py \
            --model "$model" --task "$task" --policy "$policy" --seed "$seed" $flex_flag \
            --output-dir "outputs/sft/${model}/${task}/${policy}/seed${seed}"
      done
    done
  done
done
```

---

### Step 4: End-to-End Inference Efficiency Profiling (Table II & Fig. 3)

Measure validation throughput (admissions/s), mean latency (s/admission), peak allocated GPU memory (GiB), and NVML GPU energy (J/admission) on a saved seed-42 SFT checkpoint (including input preparation and evidence selection overhead, excluding checkpoint loading):

```bash
python scripts/run_efficiency.py \
    --checkpoint outputs/sft/Qwen3-4B/mortality/task_aware/seed42/checkpoints/best-model.ckpt \
    --model Qwen3-4B \
    --task mortality \
    --policy task_aware \
    --split val \
    --output outputs/efficiency/Qwen3-4B_mortality_task_aware.json
```

---

### Step 5: Evaluation, Multi-Seed Aggregation & Paired Bootstrap CIs

Compute AUPRC, AUROC, Brier score (mortality/readmission) or MAE/RMSE (LOS), multi-seed `mean ± SD`, constant LOS baseline MAE, and paired 1,000-resample 95% patient-clustered bootstrap confidence intervals:

```bash
# Paired comparison between two policies (with 1,000 patient-clustered bootstrap resamples)
python scripts/evaluate.py \
    --task mortality \
    --predictions outputs/prompting/Gemma-3-4B-IT/0shot/mortality/task_aware/predictions.jsonl \
    --compare-to outputs/prompting/Gemma-3-4B-IT/0shot/mortality/head_tail/predictions.jsonl \
    --n-resamples 1000

# 3-seed SFT mean ± SD + constant LOS baseline (train median = 45.86 hours -> test MAE = 54.97 hours)
python scripts/evaluate.py \
    --task los \
    --predictions \
        outputs/sft/Qwen3-4B/los/task_aware/seed42/test_results.pkl \
        outputs/sft/Qwen3-4B/los/task_aware/seed43/test_results.pkl \
        outputs/sft/Qwen3-4B/los/task_aware/seed44/test_results.pkl \
    --los-train-median 45.86
```

`scripts/evaluate.py` accepts both prompting `.jsonl` files and SFT `test_results.pkl` / `validation_results.pkl` files.

---

## Verification Tests

Run the CPU unit and CLI integration test suite (requires no MIMIC data or GPU):

```bash
pytest -v
```

---

## Upstream Attribution & Acknowledgments

- **Upstream Projects:** Our preprocessing and benchmark scaffolding build on [PKU-AICare/mimic_preprocessor](https://github.com/PKU-AICare/mimic_preprocessor) and [yhzhu99/ehr-llm-benchmark](https://github.com/yhzhu99/ehr-llm-benchmark), using [MIMIC-IV v2.2](https://physionet.org/content/mimiciv/2.2/) and [MIMIC-IV-Note v2.2](https://physionet.org/content/mimic-iv-note/2.2/) from PhysioNet.
- **Funding:** Partially supported by the National Science Foundation (NSF) under awards **HCC-2502941** and **III-2646189**. Compute resources were provided by the iTiger GPU cluster supported by NSF MRI award **2318210**.

---

## Citation

```bibtex
@inproceedings{niang2027mobilizing,
  title     = {Mobilizing Patient Outcome Analysis by Small Language Models},
  author    = {Niang, Ibra and Wu, Yu and Dernoncourt, Franck and Rossi, Ryan A. and Huang, I-Chan and Zhang, Qiunan and Huang, Xiaolei},
  booktitle = {IEEE International Conference on Healthcare Informatics (ICHI)},
  year      = {2027}
}
```
