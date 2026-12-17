"""Deterministic zero-shot and 16-shot prompting runner for SLM4MobileHealth."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from slm4mhealth.config import (
    MODELS,
    ModelSpec,
    PROMPT_TASK_INSTRUCTIONS,
    SYSTEM_PROMPT,
    TASKS,
)
from slm4mhealth.data.masking import mask_note_target_language
from slm4mhealth.data.prepare import SEED, final_label
from slm4mhealth.selection.policies import apply_input_policy


def resolve_model_source(spec: ModelSpec) -> str:
    """Resolve a local Hugging Face snapshot if cached, else return ``spec.hf_id``."""
    if spec.revision:
        cache_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
        repo_dir = "models--" + spec.hf_id.replace("/", "--")
        for base in (cache_root / "hub", cache_root):
            snapshot = base / repo_dir / "snapshots" / spec.revision
            if snapshot.exists() and (
                any(snapshot.glob("*.safetensors"))
                or (snapshot / "model.safetensors.index.json").exists()
                or (snapshot / "pytorch_model.bin").exists()
            ):
                return str(snapshot)
    return spec.hf_id


def load_causal_model(model_name: str, quantization: str = "none"):
    """Load tokenizer and model in bf16 (prompting) or NF4 (matched quantization)."""
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    spec = MODELS[model_name]
    source = resolve_model_source(spec)
    revision = None if source != spec.hf_id else spec.revision
    config = AutoConfig.from_pretrained(source, revision=revision, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_cls = (
        AutoModelForImageTextToText
        if config.model_type == "gemma3"
        else AutoModelForCausalLM
    )
    kwargs: dict = {
        "revision": revision,
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "device_map": "auto",
    }
    if quantization == "nf4":
        if not torch.cuda.is_available():
            raise RuntimeError("NF4 quantization requires a CUDA GPU")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": torch.cuda.current_device()}
    model = model_cls.from_pretrained(source, **kwargs)
    model.eval()
    return tokenizer, model, config


def format_prompt(
    note: str,
    task: str,
    tokenizer,
    spec: ModelSpec,
    support_block: str = "",
) -> str:
    """Format the chat prompt with Qwen3 thinking mode disabled."""
    support = (
        "\n\nLabeled training examples (example_id|note_excerpt|label):\n"
        f"{support_block}"
        if support_block
        else ""
    )
    user = (
        f"{SYSTEM_PROMPT}{support}\n\nUnlabeled discharge summary:\n{note}\n\n"
        f"Task: {PROMPT_TASK_INSTRUCTIONS[task]}"
    )
    if not getattr(tokenizer, "chat_template", None):
        return f"Instruction:\n{user}\n\nPrediction:"
    messages = [{"role": "user", "content": user}]
    kwargs: dict = {"tokenize": False, "add_generation_prompt": True}
    if spec.hf_id.startswith("Qwen/Qwen3"):
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(messages, **kwargs)


def parse_prediction(text: str, task: str) -> tuple[float | None, str, bool]:
    """Parse one bare or Markdown-fenced JSON object and reject surrounding prose."""
    stripped = text.strip()
    strict = True
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        fenced = re.fullmatch(
            r"```(?:json)?\s*(\{.*\})\s*```",
            stripped,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if fenced is None:
            return None, "no_contract_json", False
        try:
            value = json.loads(fenced.group(1))
        except json.JSONDecodeError:
            return None, "invalid_fenced_json", False
        strict = False
    if not isinstance(value, dict):
        return None, "no_json", False
    key = "los_hours" if task == "los" else "risk"
    if key not in value:
        return None, "missing_key", False
    try:
        prediction = float(value[key])
    except (TypeError, ValueError):
        return None, "non_numeric", False
    if not math.isfinite(prediction):
        return None, "non_finite", False
    if task == "los" and prediction < 0:
        return None, "negative_los", False
    if task != "los" and not 0.0 <= prediction <= 1.0:
        return None, "risk_out_of_range", False
    return prediction, "ok" if strict else "fenced_json", strict


def select_supports(train_rows: Sequence[dict], task: str, n_shot: int) -> list[dict]:
    """Select deterministic, task-stratified training demonstrations."""
    if n_shot == 0:
        return []
    rng = np.random.RandomState(SEED + TASKS.index(task) * 10_000)
    ordered = sorted(train_rows, key=lambda item: str(item["id"]))
    if task in {"mortality", "readmission"}:
        groups = []
        for label in (0, 1):
            group = [item for item in ordered if int(final_label(item, task)) == label]
            indices = rng.permutation(len(group))
            groups.append([group[int(i)] for i in indices])
        supports: list[dict] = []
        for i in range(n_shot // 2):
            supports.extend((groups[0][i], groups[1][i]))
        return supports

    ordered = sorted(ordered, key=lambda item: final_label(item, "los"))
    strata = []
    for stratum in np.array_split(np.arange(len(ordered)), 16):
        shuffled = rng.permutation(stratum)
        strata.append([ordered[int(i)] for i in shuffled])
    supports = []
    for round_idx in range(n_shot // 16):
        supports.extend(stratum[round_idx] for stratum in strata)
    return supports


def support_excerpt(note: str, tokenizer, token_budget: int = 8) -> str:
    ids = tokenizer.encode(note, add_special_tokens=False)
    if len(ids) <= token_budget:
        return note.replace("\n", " ")
    head = (token_budget + 1) // 2
    tail = token_budget - head
    selected = ids[:head] + (ids[-tail:] if tail else [])
    return tokenizer.decode(selected, skip_special_tokens=True).replace("\n", " ")


def make_support_block(
    supports: Sequence[dict],
    task: str,
    tokenizer,
    los_info: dict,
    excerpt_tokens: int = 8,
) -> str:
    if not supports:
        return ""
    lines = []
    for index, item in enumerate(supports, start=1):
        masked = mask_note_target_language(str(item["x_note"]))
        excerpt = support_excerpt(masked, tokenizer, excerpt_tokens)
        label = final_label(item, task)
        if task == "los":
            hours = float(item["los_hours"]) if "los_hours" in item else label * los_info["los_std"] + los_info["los_mean"]
            outcome = f"los_hours={hours:.4f}"
        else:
            outcome = f"risk_label={int(label)}"
        lines.append(f"{index}|{excerpt}|{outcome}")
    return "\n".join(lines)


def run_prompting_experiment(
    model_name: str,
    task: str,
    policy: str,
    split_dir: Path,
    output_dir: Path,
    split: str = "test",
    n_shot: int = 0,
    budget: int | None = None,
    method: str | None = None,
    selection_seed: int = 42,
    excerpt_tokens: int = 8,
    max_input_tokens: int = 20480,
    max_new_tokens: int = 32,
    quantization: str = "none",
    limit: int | None = None,
) -> Path:
    """Run zero-shot or few-shot prompting and write predictions.jsonl + metadata.json."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = pd.read_pickle(Path(split_dir) / f"{split}_data.pkl")
    train_records = pd.read_pickle(Path(split_dir) / "train_data.pkl")
    los_info = pd.read_pickle(Path(split_dir) / "los_info.pkl")

    train_patients = {str(r["id"]).split("_")[0] for r in train_records}
    eval_patients = {str(r["id"]).split("_")[0] for r in records}
    assert train_patients.isdisjoint(eval_patients), "Patient leakage between train and eval split"

    if limit is not None:
        records = records[:limit]

    fallback_los = float(
        los_info.get(
            "train_median_hours",
            np.median([final_label(r, "los") * los_info["los_std"] + los_info["los_mean"] for r in train_records]),
        )
    )

    torch.manual_seed(SEED)
    tokenizer, model, _ = load_causal_model(model_name, quantization=quantization)
    spec = MODELS[model_name]

    supports = select_supports(train_records, task, n_shot) if n_shot > 0 else []
    support_block = (
        make_support_block(supports, task, tokenizer, los_info, excerpt_tokens=excerpt_tokens)
        if supports
        else ""
    )

    meta = {
        "model": model_name,
        "hf_id": spec.hf_id,
        "task": task,
        "policy": policy,
        "budget": budget,
        "method": method,
        "split": split,
        "n_records": len(records),
        "n_shot": n_shot,
        "selection_seed": selection_seed,
        "quantization": quantization,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    }
    (output_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    pred_path = output_dir / "predictions.jsonl"
    if pred_path.exists():
        pred_path.unlink()

    pending: list[dict] = []
    for idx, record in enumerate(records):
        rec_id = str(record["id"])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()

        note = mask_note_target_language(str(record["x_note"]))
        selected_text, original_tokens, retained_tokens = apply_input_policy(
            note=note,
            task=task,
            policy=policy,
            tokenizer=tokenizer,
            budget=budget,
            method=method,
            selection_seed=selection_seed,
            record_id=rec_id,
        )
        prompt = format_prompt(selected_text, task, tokenizer, spec, support_block)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > max_input_tokens:
            ids = ids[:max_input_tokens]

        x = torch.tensor([ids], device=model.device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        pre_seconds = time.perf_counter() - start

        with torch.inference_mode():
            generated = model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_seconds = time.perf_counter() - start
        response = tokenizer.decode(generated[0, len(ids) :], skip_special_tokens=True)

        raw_pred, parse_status, strict_json = parse_prediction(response, task)
        pred = raw_pred if raw_pred is not None else (fallback_los if task == "los" else 0.5)
        if task == "los":
            label = (
                float(record["los_hours"])
                if "los_hours" in record
                else final_label(record, "los") * los_info["los_std"] + los_info["los_mean"]
            )
        else:
            label = final_label(record, task)

        pending.append(
            {
                "id": rec_id,
                "label": float(label),
                "prediction": float(pred),
                "parse_success": raw_pred is not None,
                "parse_status": parse_status,
                "strict_json": strict_json,
                "input_tokens": len(ids),
                "original_note_tokens": original_tokens,
                "retained_note_tokens": retained_tokens,
                "seconds": total_seconds,
                "preprocessing_seconds": pre_seconds,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            }
        )
        if (idx + 1) % 16 == 0 or (idx + 1) == len(records):
            with pred_path.open("a", encoding="utf-8") as fh:
                for row in pending:
                    fh.write(json.dumps(row) + "\n")
            pending.clear()
            print(f"[{model_name} | {task} | {policy}] {idx + 1}/{len(records)}", flush=True)

    return pred_path
