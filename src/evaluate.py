from dataclasses import dataclass, asdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


@dataclass
class Metrics:
    accuracy: float
    precision: float
    recall: float
    tp: int
    fp: int
    tn: int
    fn: int

    def as_dict(self):
        return asdict(self)


def confusion_counts(y_pred, y_true):
    pred = (y_pred >= 0.5).float()
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    return tp, fp, tn, fn


def compute_metrics(y_pred, y_true):
    tp, fp, tn, fn = confusion_counts(y_pred, y_true)
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return Metrics(accuracy, precision, recall, tp, fp, tn, fn)


def roc_auc(y_pred, y_true):
    p = y_pred.reshape(-1)
    y = y_true.reshape(-1)
    order = torch.argsort(p)
    ranks = torch.empty_like(p)
    ranks[order] = torch.arange(1, len(p) + 1, dtype=p.dtype)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    sum_pos_ranks = float(ranks[y == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def threshold_sweep(y_pred, y_true, thresholds):
    rows = []
    for t in thresholds:
        pred = (y_pred >= t).float()
        m = compute_metrics(pred, y_true)
        rows.append({"threshold": round(t, 3), "accuracy": round(m.accuracy, 3),
                     "precision": round(m.precision, 3),
                     "recall": round(m.recall, 3)})
    return rows


def majority_baseline_metrics(y_true):
    majority = 1.0 if (y_true == 1).sum() >= (y_true == 0).sum() else 0.0
    const_pred = torch.full_like(y_true, majority)
    return compute_metrics(const_pred, y_true)


def plot_loss_curve(history, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(len(history)), history, color="#1f77b4")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training BCE loss")
    ax.set_title("Training loss over epochs")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(m, path):
    matrix = [[m.tn, m.fp], [m.fn, m.tp]]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pred safe", "Pred unsafe"])
    ax.set_yticks([0, 1], labels=["Actual safe", "Actual unsafe"])
    labels = [["TN", "FP"], ["FN\n(dangerous)", "TP"]]
    vmax = max(max(row) for row in matrix) or 1
    for i in range(2):
        for j in range(2):
            val = matrix[i][j]
            color = "white" if val > vmax * 0.5 else "black"
            ax.text(
                j, i, f"{labels[i][j]}\n{val}",
                ha="center", va="center", color=color, fontsize=11,
            )
    ax.set_title("Confusion matrix (positive = unsafe)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
