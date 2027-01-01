import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

METRICS = ["accuracy", "precision", "recall", "f1", "mcc", "auroc", "auprc"]


def compute_metrics(y, p, thr=0.5):
    y, p = np.asarray(y), np.asarray(p)
    yhat = (p >= thr).astype(int)
    out = dict(accuracy=accuracy_score(y, yhat),
               precision=precision_score(y, yhat, zero_division=0),
               recall=recall_score(y, yhat, zero_division=0),
               f1=f1_score(y, yhat, zero_division=0),
               mcc=matthews_corrcoef(y, yhat))
    if len(np.unique(y)) == 2:
        out["auroc"] = roc_auc_score(y, p)
        out["auprc"] = average_precision_score(y, p)
    else:
        out["auroc"] = out["auprc"] = np.nan
    return out
