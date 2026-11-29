import warnings
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    recall_score,
    precision_score,
)

# Finalized paper metrics requested by the user.
MAIN_METRICS = [
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "sensitivity",
    "specificity",
    "fnr",
    "fpr",
    "auroc",
    "auprc",
    "mcc",
    "loss",
]


def _macro_binary_stats(y_true, y_pred, num_classes):
    """Macro one-vs-rest sensitivity/specificity/FNR/FPR.

    Sensitivity is mathematically the same as macro recall when all present
    classes are averaged in the same way. We keep both because the experiment
    specification explicitly requests both columns.
    """
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    present = np.unique(y_true)
    sensitivities, specificities, fnrs, fprs = [], [], [], []
    for c in present:
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        sensitivities.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        specificities.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
        fnrs.append(fn / (fn + tp) if (fn + tp) > 0 else 0.0)
        fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
    vals = [sensitivities, specificities, fnrs, fprs]
    return tuple(float(np.mean(v)) if v else np.nan for v in vals)


def _macro_ovr_auc_ap(y, p):
    """Macro one-vs-rest AUROC and AUPRC over classes present in y."""
    aucs, aps = [], []
    classes = np.unique(y)
    for c in classes:
        truth = (y == c).astype(np.int32)
        if truth.min() == truth.max():
            continue
        try:
            aucs.append(roc_auc_score(truth, p[:, c]))
        except ValueError:
            pass
        try:
            aps.append(average_precision_score(truth, p[:, c]))
        except ValueError:
            pass
    return (
        float(np.mean(aucs)) if aucs else np.nan,
        float(np.mean(aps)) if aps else np.nan,
    )


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, probs = [], []
    total_loss, n = 0.0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        p = torch.softmax(logits, dim=1)
        total_loss += float(F.cross_entropy(logits, y, reduction="sum").item())
        n += y.numel()
        ys.append(y.detach().cpu().numpy())
        probs.append(p.detach().cpu().numpy())

    if not ys:
        raise RuntimeError("Evaluation loader is empty.")

    y = np.concatenate(ys)
    p = np.concatenate(probs)
    pred = p.argmax(axis=1)
    num_classes = p.shape[1]

    sensitivity, specificity, fnr, fpr = _macro_binary_stats(y, pred, num_classes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        macro_f1 = f1_score(y, pred, average="macro", zero_division=0)
        macro_precision = precision_score(y, pred, average="macro", zero_division=0)
        macro_recall = recall_score(y, pred, average="macro", zero_division=0)
        mcc = matthews_corrcoef(y, pred)

    auroc, auprc = _macro_ovr_auc_ap(y, p)
    mean_loss = total_loss / max(n, 1)

    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(macro_f1),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "fnr": float(fnr),
        "fpr": float(fpr),
        "auroc": float(auroc),
        "auprc": float(auprc),
        "mcc": float(mcc),
        "loss": float(mean_loss),
    }


@torch.no_grad()
def mean_loss(model, loader, device):
    model.eval()
    total_loss, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += float(F.cross_entropy(logits, y, reduction="sum").item())
        n += y.numel()
    if n == 0:
        raise RuntimeError("Loss-evaluation loader is empty.")
    return total_loss / n


@torch.no_grad()
def prediction_distribution(model, loader, device):
    model.eval()
    accum = None
    count = 0
    for x, _ in loader:
        x = x.to(device)
        p = torch.softmax(model(x), dim=1).sum(dim=0)
        accum = p if accum is None else accum + p
        count += x.shape[0]
    if accum is None:
        raise RuntimeError("Prediction-distribution loader is empty.")
    q = (accum / max(count, 1)).detach().cpu().numpy()
    return q / (q.sum() + 1e-12)


@torch.no_grad()
def accuracy_only(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
    if total == 0:
        raise RuntimeError("Accuracy-evaluation loader is empty.")
    return correct / total
