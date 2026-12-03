"""Shared evaluation metrics; no results are hardcoded."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def score(y_true, y_pred, classes) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(classes))), average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    # Only real normal observations count toward the normal false-alarm rate.
    normal = (y_true == 0)
    false_alarm_rate = float((y_pred[normal] != 0).mean()) if normal.any() else None
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision), 4),
        "macro_recall": round(float(recall), 4),
        "macro_f1": round(float(f1), 4),
        "normal_false_alarm_rate": None if false_alarm_rate is None else round(false_alarm_rate, 4),
        "confusion_matrix": cm.tolist(), "class_order": list(map(str, classes)),
    }
