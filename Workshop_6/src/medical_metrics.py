"""Phase 4: Clinical evaluation metrics, calibration (ECE/Brier), DCA Net Benefit, and clustered bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute top-label Expected Calibration Error (ECE) for binary or multiclass probabilities."""
    if probs.ndim == 1:
        conf = np.where(probs >= 0.5, probs, 1.0 - probs)
        pred = (probs >= 0.5).astype(int)
    else:
        conf = probs.max(axis=1)
        pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / max(1, n)) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute multiclass Brier score (mean squared error against one-hot targets)."""
    n, k = probs.shape
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def binary_clinical_metrics(
    y_true: np.ndarray,
    pos_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute full clinical binary metrics at a given decision threshold."""
    y_pred = (pos_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = float(tp / max(1, tp + fn))
    spec = float(tn / max(1, tn + fp))
    ppv = float(tp / max(1, tp + fp))
    npv = float(tn / max(1, tn + fn))
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_pos": float(f1_score(y_true, y_pred, pos_label=1)),
        "sensitivity": sens,
        "specificity": spec,
        "ppv": ppv,
        "npv": npv,
        "auc_roc": float(roc_auc_score(y_true, pos_prob)) if len(np.unique(y_true)) == 2 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, pos_prob)) if len(np.unique(y_true)) == 2 else float("nan"),
        "ece": expected_calibration_error(y_true, pos_prob),
        "brier": float(brier_score_loss(y_true, pos_prob)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def multiclass_clinical_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Compute full clinical multiclass metrics (macro OvR sensitivity/specificity/PPV/NPV included)."""
    y_pred = probs.argmax(axis=1)
    k = probs.shape[1]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(k)))
    total = cm.sum()
    sens_list, spec_list, ppv_list, npv_list, pr_aucs = [], [], [], [], []
    for c in range(k):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = total - tp - fn - fp
        sens_list.append(tp / max(1, tp + fn))
        spec_list.append(tn / max(1, tn + fp))
        ppv_list.append(tp / max(1, tp + fp))
        npv_list.append(tn / max(1, tn + fn))
        y_bin = (y_true == c).astype(int)
        if y_bin.sum() > 0:
            pr_aucs.append(float(average_precision_score(y_bin, probs[:, c])))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "sensitivity_macro": float(np.mean(sens_list)),
        "specificity_macro": float(np.mean(spec_list)),
        "ppv_macro": float(np.mean(ppv_list)),
        "npv_macro": float(np.mean(npv_list)),
        "auc_roc_ovr_macro": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
        "pr_auc_macro": float(np.mean(pr_aucs)) if pr_aucs else float("nan"),
        "ece": expected_calibration_error(y_true, probs),
        "brier": multiclass_brier_score(y_true, probs),
    }


def decision_curve_analysis(
    y_true: np.ndarray,
    pos_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute Net Benefit for Decision Curve Analysis (Vickers & Elkin 2006)."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.90, 35)
    n = float(len(y_true))
    prevalence = float(y_true.mean())
    nb_model = np.zeros_like(thresholds)
    nb_all = np.zeros_like(thresholds)
    nb_none = np.zeros_like(thresholds)

    for i, pt in enumerate(thresholds):
        odds = pt / (1.0 - pt)
        pred = pos_prob >= pt
        tp = float(np.sum(pred & (y_true == 1)))
        fp = float(np.sum(pred & (y_true == 0)))
        nb_model[i] = (tp / n) - (fp / n) * odds
        nb_all[i] = prevalence - (1.0 - prevalence) * odds
    return {"thresholds": thresholds, "net_benefit_model": nb_model, "net_benefit_all": nb_all, "net_benefit_none": nb_none}


def select_operating_thresholds(y_val: np.ndarray, pos_prob_val: np.ndarray) -> dict[str, float]:
    """Select 3 clinical operating thresholds strictly on validation set."""
    grid = np.linspace(0.02, 0.98, 193)
    best_youden_t, best_youden = 0.5, -1.0
    screen_t = 0.15
    confirm_t = 0.85

    for t in grid:
        m = binary_clinical_metrics(y_val, pos_prob_val, threshold=float(t))
        youden = m["sensitivity"] + m["specificity"] - 1.0
        if youden > best_youden:
            best_youden = youden
            best_youden_t = float(t)

    # Highest threshold achieving Sensitivity >= 0.95 (Screening)
    for t in reversed(grid):
        m = binary_clinical_metrics(y_val, pos_prob_val, threshold=float(t))
        if m["sensitivity"] >= 0.95:
            screen_t = float(t)
            break

    # Lowest threshold achieving Specificity >= 0.95 (Confirmatory)
    for t in grid:
        m = binary_clinical_metrics(y_val, pos_prob_val, threshold=float(t))
        if m["specificity"] >= 0.95:
            confirm_t = float(t)
            break

    return {
        "screening_high_sens": screen_t,
        "balanced_youden": best_youden_t,
        "confirmatory_high_spec": confirm_t,
    }


def document_bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    metric_fn: Any,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Document-level non-parametric bootstrap 95% CI (never IID over windows)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = float(metric_fn(y_true, probs))
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            v = float(metric_fn(y_true[idx], probs[idx]))
            if np.isfinite(v):
                vals.append(v)
        except ValueError:
            continue
    if not vals:
        return point, point, point
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)
