import argparse
import json
import os

import torch

from src.data import prepare
from src.evaluate import (
    compute_metrics,
    majority_baseline_metrics,
    plot_confusion_matrix,
    plot_loss_curve,
    roc_auc,
    threshold_sweep,
)
from src.train import train

SEED = 42


def main():
    parser = argparse.ArgumentParser(description="Water potability screening")
    parser.add_argument("--csv", default="water_potability.csv")
    parser.add_argument("--outdir", default="outputs")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=2000)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    os.makedirs(args.outdir, exist_ok=True)

    data = prepare(args.csv, test_frac=0.20, seed=SEED)
    n_train, n_features = data.X_train.shape
    print(f"train rows: {n_train}  test rows: {data.X_test.shape[0]}  "
          f"features: {n_features}")

    model, history = train(
        data.X_train, data.y_train, n_features=n_features,
        lr=args.lr, epochs=args.epochs, seed=SEED,
    )

    with torch.no_grad():
        test_pred = model(data.X_test)
        train_pred = model(data.X_train)

    model_metrics = compute_metrics(test_pred, data.y_test)
    train_metrics = compute_metrics(train_pred, data.y_train)
    baseline_metrics = majority_baseline_metrics(data.y_test)

    print("\n=== Test-set metrics (positive class = unsafe water) ===")
    for name, m in [("Majority baseline", baseline_metrics),
                    ("Logistic model", model_metrics)]:
        print(f"{name:18s} | acc {m.accuracy:.3f} | "
              f"precision {m.precision:.3f} | recall {m.recall:.3f}")
    print(f"\nConfusion (model): TP={model_metrics.tp} FP={model_metrics.fp} "
          f"TN={model_metrics.tn} FN={model_metrics.fn}")

    test_auc = roc_auc(test_pred, data.y_test)
    sweep = threshold_sweep(
        test_pred, data.y_test, [0.5, 0.55, 0.6, 0.62, 0.65])
    print(f"Test ROC AUC: {test_auc:.3f} (0.5 = no ranking signal)")

    loss_path = os.path.join(args.outdir, "loss_curve.png")
    cm_path = os.path.join(args.outdir, "confusion_matrix.png")
    plot_loss_curve(history, loss_path)
    plot_confusion_matrix(model_metrics, cm_path)

    summary = {
        "config": {"lr": args.lr, "epochs": args.epochs, "seed": SEED,
                   "test_frac": 0.20, "threshold": 0.5,
                   "positive_class": "unsafe (original Potability=0)"},
        "counts": {"train_rows": n_train, "test_rows": data.X_test.shape[0]},
        "final_train_loss": history[-1],
        "test_auc": test_auc,
        "train_metrics": train_metrics.as_dict(),
        "test_metrics": model_metrics.as_dict(),
        "baseline_metrics": baseline_metrics.as_dict(),
        "threshold_sweep": sweep,
    }
    with open(os.path.join(args.outdir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote {loss_path}, {cm_path}, and metrics.json")


if __name__ == "__main__":
    main()
