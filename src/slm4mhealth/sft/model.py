"""NF4 QLoRA + scalar prediction head training, test evaluation, and efficiency replay."""

from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import lightning as L
import numpy as np
import pandas as pd
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from slm4mhealth.config import MODELS, SFT_TASK_PROMPTS, TASK_BUDGETS
from slm4mhealth.data.masking import mask_note_target_language
from slm4mhealth.data.prepare import build_sft_manifest, final_label
from slm4mhealth.efficiency.energy import GPUEnergy, energy_values
from slm4mhealth.evaluation.metrics import compute_metrics
from slm4mhealth.prompting.runner import resolve_model_source
from slm4mhealth.selection.policies import apply_input_policy


def select_lora_target_modules(base_model) -> list[str]:
    module_names = {name.rsplit(".", 1)[-1] for name, _ in base_model.named_modules()}
    candidates = (
        ("q_proj", "v_proj"),
        ("c_attn",),
        ("query_key_value",),
        ("Wqkv",),
        ("qkv_proj",),
    )
    for candidate in candidates:
        if all(name in module_names for name in candidate):
            return list(candidate)
    raise ValueError(f"No supported LoRA attention projection found in {type(base_model).__name__}")


def _prompt_parts(task: str) -> tuple[str, str]:
    return (
        f"Clinical prediction task:\n{SFT_TASK_PROMPTS[task]}\n\nMasked discharge summary:\n",
        "\n\nLabel:",
    )


def build_sft_token_ids(
    note: str,
    task: str,
    policy: str,
    tokenizer,
    max_length: int = 14336,
    budget: int | None = None,
    method: str | None = None,
) -> tuple[list[int], int, int]:
    """Assemble prompt-preserving SFT token IDs and report original/retained note tokens."""
    prefix, suffix = _prompt_parts(task)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=True)
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    max_note_tokens = max_length - len(prefix_ids) - len(suffix_ids)
    if max_note_tokens < 1:
        raise ValueError(f"Prompt overhead exceeds max_length={max_length}")

    masked = mask_note_target_language(note)
    effective_budget = max_note_tokens if policy == "full_input" else min(
        budget if budget is not None else TASK_BUDGETS[task], max_note_tokens
    )
    selected_text, original_tokens, _ = apply_input_policy(
        note=masked,
        task=task,
        policy=policy,
        tokenizer=tokenizer,
        budget=effective_budget,
        method=method,
    )
    note_ids = tokenizer.encode(selected_text, add_special_tokens=False)[:max_note_tokens]
    return prefix_ids + note_ids + suffix_ids, original_tokens, len(note_ids)


class ClinicalNoteSFTDataset(Dataset):
    def __init__(
        self,
        records: Sequence[dict],
        tokenizer,
        task: str,
        policy: str,
        max_length: int = 14336,
        budget: int | None = None,
        method: str | None = None,
        cache_inputs: bool = True,
    ):
        self.records = list(records)
        self.tokenizer = tokenizer
        self.task = task
        self.policy = policy
        self.max_length = max_length
        self.budget = budget
        self.method = method
        self._build = (
            lru_cache(maxsize=len(self.records))(self._encode_note)
            if cache_inputs
            else self._encode_note
        )

    def _encode_note(self, note: str) -> tuple[tuple[int, ...], int, int]:
        ids, orig, ret = build_sft_token_ids(
            note=note,
            task=self.task,
            policy=self.policy,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            budget=self.budget,
            method=self.method,
        )
        return tuple(ids), orig, ret

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        ids, orig, ret = self._build(str(rec["x_note"]))
        label = final_label(rec, self.task)
        return {
            "id": str(rec["id"]),
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.float32),
            "note_tokens_before_crop": torch.tensor(orig, dtype=torch.long),
            "retained_note_tokens": torch.tensor(ret, dtype=torch.long),
        }


def _decoder_backbone(causal_model):
    if hasattr(causal_model, "language_model"):
        lm = causal_model.language_model
        return lm.model if hasattr(lm, "model") else lm
    decoder = causal_model.get_decoder() if hasattr(causal_model, "get_decoder") else None
    return decoder if decoder is not None else causal_model.base_model


def _load_sft_backbone(
    model_name: str,
    quantization: str = "nf4",
    gemma_flex_attention: bool = False,
):
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        BitsAndBytesConfig,
    )

    spec = MODELS[model_name]
    source = resolve_model_source(spec)
    revision = None if source != spec.hf_id else spec.revision
    config = AutoConfig.from_pretrained(source, revision=revision, trust_remote_code=True)
    model_cls = (
        AutoModelForImageTextToText
        if config.model_type == "gemma3"
        else AutoModelForCausalLM
    )
    kwargs: dict = {
        "revision": revision,
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
    }
    if gemma_flex_attention and config.model_type == "gemma3":
        kwargs["attn_implementation"] = "flex_attention"
    if quantization == "nf4":
        if not torch.cuda.is_available():
            raise RuntimeError("NF4 QLoRA requires a CUDA GPU")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": torch.cuda.current_device()}
    causal_model = model_cls.from_pretrained(source, **kwargs)
    causal_model.config.use_cache = False
    if quantization == "nf4":
        gc_kwargs = {"use_reentrant": bool(gemma_flex_attention and config.model_type == "gemma3")}
        causal_model = prepare_model_for_kbit_training(
            causal_model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs=gc_kwargs,
        )
    elif hasattr(causal_model, "gradient_checkpointing_enable"):
        causal_model.gradient_checkpointing_enable()
    return causal_model, config


class ScalarHeadSLM(L.LightningModule):
    """LoRA-adapted SLM backbone with a scalar linear head on the final token representation."""

    def __init__(
        self,
        model_name: str,
        task: str,
        los_info: dict,
        learning_rate: float = 2e-4,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        quantization: str = "nf4",
        gemma_flex_attention: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=("los_info",))
        self.model_name = model_name
        self.task = task
        self.los_info = los_info
        self.learning_rate = learning_rate

        causal_model, config = _load_sft_backbone(
            model_name=model_name,
            quantization=quantization,
            gemma_flex_attention=gemma_flex_attention,
        )
        backbone = _decoder_backbone(causal_model)
        target_modules = select_lora_target_modules(backbone)
        peft_cfg = LoraConfig(
            task_type="FEATURE_EXTRACTION",
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        self.model = get_peft_model(backbone, peft_cfg)
        text_config = getattr(config, "text_config", config)
        hidden_size = getattr(text_config, "hidden_size", getattr(text_config, "d_model", None))
        if hidden_size is None:
            raise ValueError(f"Cannot infer hidden size for {model_name}")
        self.score = nn.Linear(hidden_size, 1)
        del causal_model

        self._val_outputs: list[dict] = []
        self._test_outputs: list[dict] = []
        self.validation_results: dict = {}
        self.best_validation_results: dict = {}
        self._best_monitor_value: float | None = None
        self.test_results: dict = {}

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden = outputs.last_hidden_state
        last_token = attention_mask.long().sum(dim=1).sub(1).clamp_min(0)
        batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
        pooled = hidden[batch_idx, last_token]
        logits = self.score(pooled.float()).reshape(-1)
        if labels is None:
            loss = None
        elif self.task == "los":
            loss = F.mse_loss(logits, labels.float().reshape(-1))
        else:
            loss = F.binary_cross_entropy_with_logits(logits, labels.float().reshape(-1))
        return SimpleNamespace(loss=loss, logits=logits)

    def _predict_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if self.task == "los":
            return logits.reshape(-1)
        return torch.sigmoid(logits.reshape(-1))

    def training_step(self, batch, batch_idx):
        out = self(batch["input_ids"], batch["attention_mask"], batch["labels"])
        self.log("train_loss", out.loss, prog_bar=True)
        return out.loss

    def _eval_step(self, batch, sink: list[dict]):
        out = self(batch["input_ids"], batch["attention_mask"], batch["labels"])
        sink.append(
            {
                "id": list(batch["id"]),
                "preds": self._predict_from_logits(out.logits).detach().cpu(),
                "labels": batch["labels"].detach().cpu(),
                "loss": out.loss.detach().cpu(),
                "input_tokens": batch["attention_mask"].sum(dim=1).detach().cpu(),
                "note_tokens_before_crop": batch["note_tokens_before_crop"].detach().cpu(),
                "retained_note_tokens": batch["retained_note_tokens"].detach().cpu(),
            }
        )
        return out.loss

    def validation_step(self, batch, batch_idx):
        return self._eval_step(batch, self._val_outputs)

    def test_step(self, batch, batch_idx):
        return self._eval_step(batch, self._test_outputs)

    def _finish_eval(self, sink: list[dict], prefix: str) -> dict:
        ids = [i for item in sink for i in item["id"]]
        preds = torch.cat([item["preds"] for item in sink]).numpy().astype(float)
        labels = torch.cat([item["labels"] for item in sink]).numpy().astype(float)
        if self.task == "los":
            preds_eval = preds * self.los_info["los_std"] + self.los_info["los_mean"]
            labels_eval = labels * self.los_info["los_std"] + self.los_info["los_mean"]
        else:
            preds_eval, labels_eval = preds, labels
        metrics = compute_metrics(labels_eval, preds_eval, self.task)
        for k, v in metrics.items():
            self.log(f"{prefix}_{k}", v, prog_bar=(prefix == "val" and k in {"auprc", "auroc", "mae"}))
        result = {
            "ids": ids,
            "y_true": labels_eval,
            "y_pred": preds_eval,
            "metrics": metrics,
            "input_tokens": torch.cat([item["input_tokens"] for item in sink]).numpy(),
            "note_tokens_before_crop": torch.cat([item["note_tokens_before_crop"] for item in sink]).numpy(),
            "retained_note_tokens": torch.cat([item["retained_note_tokens"] for item in sink]).numpy(),
        }
        sink.clear()
        return result

    def on_validation_epoch_end(self):
        if self._val_outputs:
            res = self._finish_eval(self._val_outputs, "val")
            self.validation_results = res
            metric_key = "mae" if self.task == "los" else "auroc"
            val_score = res["metrics"].get(metric_key)
            if val_score is not None:
                is_better = (
                    self._best_monitor_value is None
                    or (val_score < self._best_monitor_value if self.task == "los" else val_score > self._best_monitor_value)
                )
                if is_better:
                    self._best_monitor_value = val_score
                    self.best_validation_results = {
                        "y_true": np.array(res["y_true"], copy=True),
                        "y_pred": np.array(res["y_pred"], copy=True),
                    }

    def on_test_epoch_end(self):
        if self._test_outputs:
            self.test_results = self._finish_eval(self._test_outputs, "test")

    def configure_optimizers(self):
        return torch.optim.AdamW(
            [p for p in self.parameters() if p.requires_grad],
            lr=self.learning_rate,
        )


def train_and_evaluate_sft(
    model_name: str,
    task: str,
    policy: str,
    split_dir: Path,
    output_dir: Path,
    seed: int = 42,
    train_size: int = 512,
    budget: int | None = None,
    method: str | None = None,
    max_length: int = 14336,
    max_epochs: int = 5,
    patience: int = 2,
    learning_rate: float = 2e-4,
    accumulate_grad_batches: int = 16,
    quantization: str = "nf4",
    gemma_flex_attention: bool = False,
    limit_val: int | None = None,
    limit_test: int | None = None,
) -> Path:
    """Train NF4 QLoRA SFT model on 512 labels and evaluate on validation + test splits."""
    from transformers import AutoTokenizer

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    L.seed_everything(seed, workers=True)

    train_all = pd.read_pickle(Path(split_dir) / "train_data.pkl")
    val_records = pd.read_pickle(Path(split_dir) / "val_data.pkl")
    test_records = pd.read_pickle(Path(split_dir) / "test_data.pkl")
    los_info = pd.read_pickle(Path(split_dir) / "los_info.pkl")

    # Fixed seed-42 512-admission training subset, varying optimization seed (42/43/44)
    manifest = build_sft_manifest(train_all, task=task, size=min(train_size, len(train_all)), seed=42)
    train_records = [train_all[i] for i in manifest["selected_indices"]]
    if limit_val is not None:
        val_records = val_records[:limit_val]
    if limit_test is not None:
        test_records = test_records[:limit_test]

    spec = MODELS[model_name]
    source = resolve_model_source(spec)
    revision = None if source != spec.hf_id else spec.revision
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = ClinicalNoteSFTDataset(train_records, tokenizer, task, policy, max_length, budget, method)
    val_ds = ClinicalNoteSFTDataset(val_records, tokenizer, task, policy, max_length, budget, method)
    test_ds = ClinicalNoteSFTDataset(test_records, tokenizer, task, policy, max_length, budget, method)

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

    module = ScalarHeadSLM(
        model_name=model_name,
        task=task,
        los_info=los_info,
        learning_rate=learning_rate,
        quantization=quantization,
        gemma_flex_attention=gemma_flex_attention,
    )

    monitor_metric, mode = ("val_mae", "min") if task == "los" else ("val_auroc", "max")
    ckpt_cb = ModelCheckpoint(
        dirpath=str(output_dir / "checkpoints"),
        filename="best-model",
        monitor=monitor_metric,
        mode=mode,
        save_top_k=1,
    )
    early_cb = EarlyStopping(monitor=monitor_metric, mode=mode, patience=patience)

    trainer = L.Trainer(
        max_epochs=max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="bf16-mixed" if torch.cuda.is_available() else "32-true",
        accumulate_grad_batches=accumulate_grad_batches,
        callbacks=[ckpt_cb, early_cb],
        logger=CSVLogger(save_dir=str(output_dir), name="lightning_logs"),
        enable_progress_bar=False,
    )
    trainer.fit(module, train_loader, val_loader)

    best_ckpt = ckpt_cb.best_model_path
    # Reload best checkpoint with NF4-compatible strict=False and verify validation replay
    eval_module = ScalarHeadSLM(
        model_name=model_name,
        task=task,
        los_info=los_info,
        learning_rate=learning_rate,
        quantization=quantization,
        gemma_flex_attention=gemma_flex_attention,
    )
    checkpoint = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    missing = eval_module.load_state_dict(checkpoint["state_dict"], strict=False)
    if missing.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {missing.unexpected_keys}")

    trainer.validate(eval_module, val_loader, verbose=False)
    val_res = eval_module.validation_results
    replay_gap = None
    if module.best_validation_results:
        saved_pred = module.best_validation_results["y_pred"]
        replay_gap = float(np.abs(val_res["y_pred"] - saved_pred).max())
        if replay_gap >= 1e-2:
            raise RuntimeError(
                f"Validation replay differs from saved best-epoch predictions by {replay_gap:.6f} (>= 0.01)"
            )
    trainer.test(eval_module, test_loader, verbose=False)
    test_res = eval_module.test_results

    pd.to_pickle(val_res, output_dir / "validation_results.pkl")
    pd.to_pickle(test_res, output_dir / "test_results.pkl")
    summary = {
        "model": model_name,
        "task": task,
        "policy": policy,
        "seed": seed,
        "train_size": len(train_records),
        "best_checkpoint": best_ckpt,
        "validation_replay_max_abs_diff": replay_gap,
        "val_metrics": val_res["metrics"],
        "test_metrics": test_res["metrics"],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return output_dir / "summary.json"


def profile_sft_inference_efficiency(
    checkpoint_path: Path,
    model_name: str,
    task: str,
    policy: str,
    split_dir: Path,
    output_path: Path,
    split: str = "val",
    budget: int | None = None,
    method: str | None = None,
    max_length: int = 14336,
    gemma_flex_attention: bool = False,
    limit: int | None = None,
) -> dict:
    """Measure end-to-end throughput, peak allocated GPU memory, and NVML GPU energy."""
    from transformers import AutoTokenizer

    records = pd.read_pickle(Path(split_dir) / f"{split}_data.pkl")
    los_info = pd.read_pickle(Path(split_dir) / "los_info.pkl")
    if limit is not None:
        records = records[:limit]

    spec = MODELS[model_name]
    source = resolve_model_source(spec)
    revision = None if source != spec.hf_id else spec.revision
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    module = ScalarHeadSLM(
        model_name=model_name,
        task=task,
        los_info=los_info,
        quantization="nf4",
        gemma_flex_attention=gemma_flex_attention,
    )
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    missing = module.load_state_dict(checkpoint["state_dict"], strict=False)
    if missing.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {missing.unexpected_keys}")
    module.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module.to(device)

    # Disable input caching so selection/preparation overhead is measured per admission
    ds = ClinicalNoteSFTDataset(
        records, tokenizer, task, policy, max_length, budget, method, cache_inputs=False
    )

    energy_meter = None
    start_mj = None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        try:
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            energy_meter = GPUEnergy(str(props.uuid))
            start_mj = energy_meter.read()
        except Exception:
            energy_meter = None

    retained_counts: list[int] = []
    start_time = time.perf_counter()
    with torch.inference_mode():
        for i in range(len(ds)):
            item = ds[i]
            input_ids = item["input_ids"].unsqueeze(0).to(device)
            attention_mask = item["attention_mask"].unsqueeze(0).to(device)
            _ = module(input_ids, attention_mask)
            retained_counts.append(int(item["retained_note_tokens"]))

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time

    report: dict = {
        "model": model_name,
        "task": task,
        "policy": policy,
        "split": split,
        "n_admissions": len(ds),
        "wall_seconds": elapsed,
        "seconds_per_admission": elapsed / max(1, len(ds)),
        "admissions_per_second": len(ds) / max(elapsed, 1e-9),
        "mean_retained_note_tokens": float(np.mean(retained_counts)),
    }
    if torch.cuda.is_available():
        report["peak_gpu_memory_gib"] = torch.cuda.max_memory_allocated() / (1024**3)
        if energy_meter is not None and start_mj is not None:
            end_mj = energy_meter.read()
            energy_meter.close()
            if end_mj > start_mj:
                report.update(energy_values(start_mj, end_mj, len(ds), elapsed))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    return report
