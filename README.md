Water Potability Screening: Logistic Regression from Scratch (PyTorch)

A binary logistic regression classifier built from scratch in PyTorch, with no
`sklearn.LogisticRegression`, no high-level model API, and no optimizer object.
Every core piece (sigmoid, the linear model, the binary cross-entropy loss, and
the gradient descent update) is implemented by hand so the maths is fully
visible.

It is a proof-of-concept screening tool motivated by Lebanon's water-safety
crisis. The model is trained on a global, public dataset (Kaggle "Water
Potability"), not Lebanese data. See [Honest limitations](#honest-limitations).

Motivation

Since 2019, Lebanon's economic collapse has crippled public water treatment.
Fuel shortages stop pumping and chlorination stations, and UNICEF has warned
that the water-supply system has been on the verge of collapse for millions of
people. Households increasingly rely on unregulated wells and private tankers
of unknown quality. A cheap, fast screening step ("given routine chemical
readings, is this water likely unsafe?") could help prioritise which sources
get sent for full laboratory testing first. This repo is a from-scratch
prototype of exactly that classifier, and an honest look at what a simple
linear model can and cannot do on public data.

The pipeline

| Step | What happens | Where |
|------|--------------|-------|
| 1. Load | Read `water_potability.csv` into pandas | `src/data.py` |
| 2. Impute | Fill NaNs (ph, Sulfate, Trihalomethanes) with the training-split median | `src/data.py` |
| 3. Standardize | Zero mean, unit variance, fit on the training split only | `src/data.py` |
| 4. Split | 80 / 20 train / test, deterministic shuffle | `src/data.py` |
| 5. Model | `sigmoid`, `LinearClassifier(nn.Module)`, clamped `bce_loss` | `src/model.py` |
| 6. Train | Manual loop: forward, loss, `backward()`, hand update under `no_grad()` | `src/train.py` |
| 7. Evaluate | Accuracy, precision, recall, majority baseline, ROC AUC, threshold sweep | `src/evaluate.py` |
| 8. Plot | Loss curve and confusion matrix | `src/evaluate.py` |

Quickstart

```bash
pip install -r requirements.txt
python main.py
```

Outputs are written to `outputs/`:

- `metrics.json` holds all numbers used in the report
- `loss_curve.png` shows training BCE loss over epochs
- `confusion_matrix.png` shows the test-set confusion matrix

Optional flags: `python main.py --lr 0.1 --epochs 2000 --csv water_potability.csv`.

Dataset

Kaggle Water Potability (`water_potability.csv`): 3,276 rows, 9 numeric
features (pH, Hardness, Solids, Chloramines, Sulfate, Conductivity,
Organic_carbon, Trihalomethanes, Turbidity), and a binary target `Potability`
(1 = safe, 0 = unsafe). Missing values appear in ph (491), Sulfate (781), and
Trihalomethanes (162). Class balance is roughly 61% unsafe, 39% safe.

The original dataset is at
<https://www.kaggle.com/datasets/adityakadiwal/water-potability>.

Key design decisions

- Median (not mean) imputation. ph, Sulfate, and Trihalomethanes are skewed
  with outliers. The median is robust to those, while the mean gets dragged
  toward extreme values.
- Fit preprocessing on train only. Imputation medians and standardization
  mean/std are computed on the training split and then applied to the test
  split, so no test-set information leaks into training.
- Positive class is unsafe water. We relabel so that `y = 1` means unsafe
  (original `Potability = 0`). This makes recall the safety-critical metric: a
  false negative is unsafe water we called safe, which is the dangerous error.
- No optimizer object. Parameters are updated by hand:
  `param -= lr * param.grad` inside `torch.no_grad()`, then gradients are zeroed.

Results (seed 42, lr 0.1, 2000 epochs)

| Metric (positive = unsafe) | Majority baseline | Logistic model |
|---|---|---|
| Accuracy | 0.627 | 0.627 |
| Precision | 0.627 | 0.627 |
| Recall | 1.000 | 1.000 |
| Test ROC AUC | 0.500 (by definition) | 0.521 |

The training loop works: BCE loss falls from 0.693 and converges cleanly. But
the model does not beat the majority-class baseline, and its test ROC AUC of
about 0.52 is barely above chance. That is the honest, reproducible finding,
and it is the whole point: a model that runs is not the same as a model that
works. See `report/report.md` for why (weak, uninformative features) and what
it implies.

Honest limitations

- The data is global, not Lebanese. This is a proof of concept for a
  Lebanon-motivated tool, not a validated instrument for Lebanese water. A real
  deployment would need locally collected, lab-verified samples.
- The public features carry little signal. As shown above, a linear model
  cannot separate the classes here. This is a known property of this dataset
  and a caution against trusting accuracy without a baseline.

Repository layout

```
.
├── main.py                 end-to-end orchestration
├── src/
│   ├── data.py             load, impute, standardize, split
│   ├── model.py            sigmoid, LinearClassifier, bce_loss
│   ├── train.py            manual gradient-descent loop
│   └── evaluate.py         metrics, baseline, AUC, plots
├── outputs/                generated metrics and figures
├── report/report.md        write-up
├── VIDEO_SCRIPT.md         video script
├── water_potability.csv    dataset
├── requirements.txt
└── LICENSE
```

License

MIT, see `LICENSE`. The dataset retains its original Kaggle license.
