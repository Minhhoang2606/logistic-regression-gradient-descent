"""Binary classification evaluation metrics implemented from scratch."""

from __future__ import annotations

import numpy as np

from src.model import binary_cross_entropy


def confusion_matrix_binary(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute a 2x2 binary confusion matrix [[TN, FP], [FN, TP]].

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground-truth binary labels in {0, 1}.
    y_pred : array-like of shape (n_samples,)
        Predicted binary labels in {0, 1}.

    Returns
    -------
    np.ndarray of shape (2, 2)
        Integer counts arranged as [[TN, FP], [FN, TP]].
    """
    yt = np.asarray(y_true, dtype=int).reshape(-1)
    yp = np.asarray(y_pred, dtype=int).reshape(-1)
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tp = int(np.sum((yt == 1) & (yp == 1)))
    return np.array([[tn, fp], [fn, tp]], dtype=int)


def roc_curve_scratch(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact ROC curve coordinates (FPR, TPR) across all probability thresholds."""
    yt = np.asarray(y_true, dtype=int).reshape(-1)
    yp = np.asarray(y_proba, dtype=float).reshape(-1)

    order = np.argsort(-yp, kind="mergesort")
    yt_sorted = yt[order]
    yp_sorted = yp[order]

    # Group tied probabilities together so thresholds match exact ROC step points.
    distinct_indices = np.where(np.diff(yp_sorted))[0]
    threshold_idxs = np.r_[distinct_indices, yt_sorted.size - 1]

    tps = np.cumsum(yt_sorted)[threshold_idxs]
    fps = (threshold_idxs + 1) - tps

    total_pos = max(1, int(np.sum(yt == 1)))
    total_neg = max(1, int(np.sum(yt == 0)))

    tpr = np.r_[0.0, tps / total_pos]
    fpr = np.r_[0.0, fps / total_neg]
    thresholds = np.r_[np.inf, yp_sorted[threshold_idxs]]
    return fpr, tpr, thresholds


def auc_score(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Compute Area Under the Curve using the trapezoidal rule."""
    # Support both NumPy 2.x (trapezoid) and NumPy 1.x (trapz) cleanly.
    trapezoid_fn = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid_fn(tpr, fpr))


def _safe_div(num: float, den: float) -> float:
    """Return num / den, or 0.0 when denominator is zero."""
    return float(num / den) if den != 0 else 0.0


def classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | list[list[int]]]:
    """Compute comprehensive binary classification metrics from probabilities.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground-truth binary labels in {0, 1}.
    y_proba : array-like of shape (n_samples,)
        Predicted probabilities for class 1.
    threshold : float, default=0.5
        Classification cutoff applied to y_proba.

    Returns
    -------
    dict
        Accuracy, precision, recall (sensitivity), specificity, F1-score,
        log-loss, ROC-AUC, and confusion matrix as a nested list.
    """
    yt = np.asarray(y_true, dtype=int).reshape(-1)
    yp_proba = np.asarray(y_proba, dtype=float).reshape(-1)
    yp = (yp_proba >= threshold).astype(int)

    cm = confusion_matrix_binary(yt, yp)
    tn, fp, fn, tp = cm.ravel()

    accuracy = _safe_div(tp + tn, tp + tn + fp + fn)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    loss = binary_cross_entropy(yt, yp_proba)
    fpr, tpr, _ = roc_curve_scratch(yt, yp_proba)
    roc_auc = auc_score(fpr, tpr)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "log_loss": loss,
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
    }
