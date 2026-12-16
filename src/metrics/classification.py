"""Classification metrics with explicit averaging conventions (numpy / scikit-learn).

* accuracy, balanced_accuracy (= macro-averaged recall)
* macro_f1 (unweighted mean of per-class F1)
* per-class precision / recall(=sensitivity) / specificity, one-vs-rest
* one-vs-rest ROC-AUC per class, macro_auc (unweighted mean), micro_auc (pooled one-vs-rest decisions,
  as reported by Liu et al.) and one-vs-rest average precision (PR-AUC)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score)

CLASSES = ("CN", "MCI", "AD")


def classification_summary(probs: np.ndarray, y: np.ndarray, classes=CLASSES) -> dict:
    k = len(classes)
    pred = probs.argmax(1)
    cm = confusion_matrix(y, pred, labels=list(range(k)))
    out = {"n": int(len(y)), "accuracy": float((pred == y).mean()),
           "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
           "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(k)), zero_division=0))}
    onehot = np.eye(k)[y]
    aucs = []
    for i, c in enumerate(classes):
        tp, fn = cm[i, i], cm[i].sum() - cm[i, i]
        fp, tn = cm[:, i].sum() - cm[i, i], cm.sum() - cm[i].sum() - cm[:, i].sum() + cm[i, i]
        out[f"{c}_precision"] = float(tp / (tp + fp)) if tp + fp else float("nan")
        out[f"{c}_sensitivity"] = float(tp / (tp + fn)) if tp + fn else float("nan")
        out[f"{c}_specificity"] = float(tn / (tn + fp)) if tn + fp else float("nan")
        present = 0 < onehot[:, i].sum() < len(y)
        out[f"{c}_auc_ovr"] = float(roc_auc_score(onehot[:, i], probs[:, i])) if present else float("nan")
        out[f"{c}_ap_ovr"] = float(average_precision_score(onehot[:, i], probs[:, i])) if present else float("nan")
        aucs.append(out[f"{c}_auc_ovr"])
    out["macro_auc"] = float(np.nanmean(aucs))
    out["micro_auc"] = float(roc_auc_score(onehot.ravel(), probs.ravel()))
    out["confusion_matrix"] = cm.tolist()
    return out
