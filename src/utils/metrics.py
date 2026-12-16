"""Segmentation (Dice, IoU) and classification (Acc, P, Sens, Spec, F1, AUC) metrics."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_segmentation_metrics(
    pred_logits_or_probs: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
    from_logits: bool = True,
) -> Dict[str, float]:
    """Compute mean Dice score and Intersection over Union (IoU) across a batch/set."""
    probs = (
        1.0 / (1.0 + np.exp(-np.clip(pred_logits_or_probs, -30, 30)))
        if from_logits
        else pred_logits_or_probs
    )
    preds = (probs >= threshold).astype(np.float32)
    targs = (targets > 0.5).astype(np.float32)

    intersection = float((preds * targs).sum())
    pred_sum = float(preds.sum())
    targ_sum = float(targs.sum())
    union = pred_sum + targ_sum - intersection

    eps = 1e-7
    dice = (2.0 * intersection + eps) / (pred_sum + targ_sum + eps)
    iou = (intersection + eps) / (union + eps)
    return {"dice": dice, "iou": iou}


def compute_multiclass_specificity(cm: np.ndarray) -> Tuple[float, List[float]]:
    """Compute per-class and macro-averaged specificity from a confusion matrix."""
    total = float(cm.sum())
    specs: List[float] = []
    for c in range(cm.shape[0]):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        tn = total - tp - fp - fn
        denom = tn + fp
        specs.append(tn / denom if denom > 0 else 0.0)
    return float(np.mean(specs)), specs


def compute_classification_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: Tuple[str, ...],
) -> Dict[str, object]:
    """Compute Accuracy, Precision, Sensitivity, Specificity, F1, ROC-AUC, and Confusion Matrix."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_probs = np.asarray(y_probs, dtype=np.float64)
    y_pred = np.argmax(y_probs, axis=1)
    labels = list(range(len(class_names)))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    macro_spec, per_class_spec = compute_multiclass_specificity(cm)

    roc_auc: Optional[float] = None
    unique_classes = np.unique(y_true)
    if len(unique_classes) == len(class_names):
        roc_auc = float(roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro"))
    elif len(unique_classes) == 2:
        pos_cls = unique_classes[1]
        roc_auc = float(roc_auc_score((y_true == pos_cls).astype(int), y_probs[:, pos_cls]))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "sensitivity_macro": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "specificity_macro": macro_spec,
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "roc_auc_ovr": roc_auc,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            name: {
                "precision": float(precision_score(y_true, y_pred, labels=[i], average="macro", zero_division=0)),
                "sensitivity": float(recall_score(y_true, y_pred, labels=[i], average="macro", zero_division=0)),
                "specificity": per_class_spec[i],
                "f1": float(f1_score(y_true, y_pred, labels=[i], average="macro", zero_division=0)),
                "support": int((y_true == i).sum()),
            }
            for i, name in enumerate(class_names)
        },
    }


def compute_subgroup_breakdown(
    df_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_probs: np.ndarray,
    group_col: str,
    class_names: Tuple[str, ...],
) -> Dict[str, Dict[str, object]]:
    """Break down evaluation metrics by 'source' (scanner bias) or 'stage' (early-stage)."""
    if group_col not in df_meta.columns:
        return {}

    breakdown: Dict[str, Dict[str, object]] = {}
    y_pred = np.argmax(y_probs, axis=1)
    for group_val, grp in df_meta.groupby(group_col):
        idx = grp.index.to_numpy()
        g_true = y_true[idx]
        g_pred = y_pred[idx]
        breakdown[str(group_val)] = {
            "count": int(len(idx)),
            "accuracy": float(accuracy_score(g_true, g_pred)),
            "f1_macro": float(f1_score(g_true, g_pred, average="macro", zero_division=0)),
            "label_counts": {
                class_names[c]: int((g_true == c).sum())
                for c in range(len(class_names))
                if int((g_true == c).sum()) > 0
            },
        }
    return breakdown
