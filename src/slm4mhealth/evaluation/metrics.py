"""Primary/secondary metrics and paired patient-clustered bootstrap CIs."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: str,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute primary and secondary metrics for mortality, readmission, or LOS."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if task == "los":
        mae = float(np.average(np.abs(y_true - y_pred), weights=sample_weight))
        rmse = float(np.sqrt(np.average((y_true - y_pred) ** 2, weights=sample_weight)))
        return {"mae": mae, "rmse": rmse}

    auprc = float(average_precision_score(y_true, y_pred, sample_weight=sample_weight))
    auroc = float(roc_auc_score(y_true, y_pred, sample_weight=sample_weight))
    brier = float(brier_score_loss(y_true, np.clip(y_pred, 0.0, 1.0), sample_weight=sample_weight))
    prevalence = float(np.average(y_true, weights=sample_weight))
    return {
        "auprc": auprc,
        "auroc": auroc,
        "brier": brier,
        "prevalence": prevalence,
    }


def primary_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: str,
    sample_weight: np.ndarray | None = None,
) -> float:
    if task == "los":
        return float(np.average(np.abs(y_true - y_pred), weights=sample_weight))
    return float(average_precision_score(y_true, y_pred, sample_weight=sample_weight))


def patient_bootstrap_weights(
    patient_ids: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Generate patient-clustered bootstrap sample weights preserving repeated admissions."""
    _, inv = np.unique(patient_ids, return_inverse=True)
    rng = np.random.default_rng(seed)
    n_patients = int(inv.max()) + 1
    return np.asarray(
        [np.bincount(rng.integers(n_patients, size=n_patients), minlength=n_patients)[inv] for _ in range(n_resamples)],
        dtype=np.int16,
    )


def paired_bootstrap_ci(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    patient_ids: np.ndarray,
    task: str,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired 95% patient-clustered bootstrap CI for ``score(pred_a) - score(pred_b)``."""
    y_true = np.asarray(y_true, dtype=float)
    pred_a = np.asarray(pred_a, dtype=float)
    pred_b = np.asarray(pred_b, dtype=float)
    patient_ids = np.asarray(patient_ids)

    score_a = primary_score(y_true, pred_a, task)
    score_b = primary_score(y_true, pred_b, task)
    weights = patient_bootstrap_weights(patient_ids, n_resamples=n_resamples, seed=seed)
    deltas = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        w = weights[i]
        deltas[i] = primary_score(y_true, pred_a, task, w) - primary_score(y_true, pred_b, task, w)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "score_a": score_a,
        "score_b": score_b,
        "delta": score_a - score_b,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_resamples": n_resamples,
    }
