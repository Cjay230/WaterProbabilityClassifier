Water Potability Screening with Logistic Regression from Scratch

A PyTorch proof of concept motivated by Lebanon's water-safety crisis


1. Problem definition

Since the 2019 financial collapse, Lebanon's public water infrastructure has
been failing. Fuel and spare-part shortages repeatedly shut down pumping and
chlorination stations, and UNICEF has warned that the national water-supply
system has been close to collapse for more than four million people. Families
increasingly draw from unregulated private wells and water tankers of unknown
quality. The people most exposed are those who cannot afford bottled water,
namely low-income households, informal settlements, and refugee communities,
for whom contaminated water means gastro-intestinal disease, cholera risk
(Lebanon recorded a cholera outbreak in 2022), and long-term harm to children.

Full laboratory analysis of every source is slow and expensive. A machine
learning screening tool offers a cheap triage step: given routine chemical
readings (pH, chloramines, sulfate, turbidity, and so on), flag which samples
are likely unsafe so that limited lab capacity is spent on the sources that
most need confirmation. Screening does not replace lab testing, it prioritises
it. This project builds and honestly evaluates the simplest such classifier,
binary logistic regression, implemented from scratch.

2. Data and preprocessing

We use the public Kaggle Water Potability dataset: 3,276 samples, nine numeric
features, and a binary label `Potability` (1 = safe, 0 = unsafe). The classes
are imbalanced, at roughly 61% unsafe and 39% safe.

**Missing values.** Three columns have NaNs: `Sulfate` (781), `ph` (491), and
`Trihalomethanes` (162), roughly 15%, 15%, and 5% of rows. Dropping those rows
would discard about a third of the data, so we impute. We use the median rather
than the mean because these three variables are skewed and contain outliers.
The median is a robust centre that the mean would misrepresent by being pulled
toward extreme values. Crucially, the imputation value is computed on the
training split only and then applied to the test split, so no test-set
information leaks backward into training.

Standardization Feature magnitudes differ by orders of magnitude. `Solids`
is in the tens of thousands while `ph` is around 7. Gradient descent on the raw
scale would take steps dominated almost entirely by the large-magnitude
features, and the loss surface would be badly conditioned, so training would
crawl or diverge. We therefore rescale every feature to zero mean and unit
variance, again using statistics fit on the training split only. This is not
cosmetic. It is what lets a single shared learning rate work across all nine
features.

Split A deterministic 80/20 shuffle gives 2,621 training and 655 test
samples. All metrics below are reported on the held-out test set.

3. The model, implemented from scratch

Logistic regression models the probability of the positive class as
`p = sigma(x . w + b)`, where `sigma(z) = 1 / (1 + e^-z)` is the sigmoid, the
squashing function that maps any real score into (0, 1). We implement:

- `sigmoid(z)`, the squashing function above.
- `LinearClassifier(nn.Module)`, which holds a weight vector `w` and bias `b`
  as the only learnable parameters. `forward(X)` returns `sigmoid(X @ w + b)`.
- `bce_loss(p, y)`, binary cross-entropy,
  `L = -mean[ y*log p + (1-y)*log(1-p) ]`, with predictions clamped to
  `[1e-7, 1-1e-7]` so `log()` never receives 0 (which would give -inf or NaN
  gradients).

**Training loop (no optimizer object).** Each epoch runs full-batch gradient
descent by hand: (1) forward pass `p = model(X)`; (2) compute `L = bce_loss`;
(3) `L.backward()`, which fills `w.grad` and `b.grad` via autograd; (4) under
`torch.no_grad()`, update each parameter `param -= lr * param.grad` and then
zero the gradient for the next epoch. This is the entire learning algorithm,
written out explicitly.

**Framing the labels for safety.** We relabel so that `y = 1` means unsafe
water (original `Potability = 0`). Under this framing the positive class is the
thing we are screening for, so recall, the fraction of genuinely unsafe samples
we flag, becomes the safety-critical metric (see section 5).

4. Results

Training behaves exactly as it should. The BCE loss falls from 0.693 (the
log-2 starting point of an uninformed classifier) and converges smoothly within
about 150 epochs (Figure 1). The manual gradient-descent loop works.

The evaluation, however, is sobering (Table 1). Compared against a
majority-class baseline, which simply predicts the most common class, unsafe,
for every sample, the trained model shows no improvement:

Table 1. Test-set metrics (positive class = unsafe, threshold 0.5)**

| Metric | Majority baseline | Logistic model |
|---|---|---|
| Accuracy | 0.627 | 0.627 |
| Precision | 0.627 | 0.627 |
| Recall | 1.000 | 1.000 |
| ROC AUC | 0.500 | 0.521 |

At the default 0.5 threshold the model predicts unsafe for every test sample
(confusion matrix, Figure 2: TP = 411, FP = 244, TN = 0, FN = 0), meaning it
collapses onto the base rate. A ROC AUC of 0.52 confirms the deeper cause: the
model's probability ranking is barely better than random (0.50). A threshold
sweep (in `outputs/metrics.json`) shows that no operating point beats the
baseline's 62.7% accuracy. As we raise the threshold to force some safe
predictions, accuracy simply falls. The weak features, not the threshold, are
the limit.

![Figure 1: Training loss curve](../outputs/loss_curve.png)

*Figure 1. Training BCE loss vs. epoch. The loss decreases monotonically and
converges, confirming the from-scratch gradient-descent loop is correct.*

![Figure 2: Confusion matrix](../outputs/confusion_matrix.png)

*Figure 2. Test confusion matrix (positive = unsafe). The model flags every
sample as unsafe: no true negatives, and, trivially, no dangerous false
negatives either.*

5. Why recall, and the cost of a false negative

Accuracy alone is a misleading metric here, and this is the project's most
important lesson. Because 61% of samples are unsafe, a model that blindly
labels everything unsafe already scores 61 to 63% accuracy while learning
nothing. That is precisely what both our baseline and our trained model do.

The errors are not symmetric. With the positive class defined as unsafe:

- A false negative is truly unsafe water we call safe. Someone drinks it. This
  is the dangerous error, potentially disease or death.
- A false positive is safe water we call unsafe. The cost is only an
  unnecessary lab test or a discarded good source, an inconvenience.

Because a false negative is far costlier than a false positive, recall
(caught-unsafe divided by all-unsafe) matters more than raw accuracy for a real
screening tool. But recall cannot be read in isolation. The trivial
flag-everything baseline achieves 100% recall precisely by crying wolf on every
sample, at the price of never clearing any water as safe (0% specificity). A
useful tool needs high recall and meaningful precision, and on this dataset our
linear model delivers neither beyond the base rate.

6. Learning takeaways

1. A model that runs is not a model that works. The loss curve is textbook, yet
   the classifier is useless. Only the baseline comparison and AUC revealed
   this. Reporting "63% accuracy" alone would have been a false success.
2. Baselines are non-negotiable. The majority-class baseline turned an
   apparently passable number into an honest "no better than guessing".
3. Match the metric to the cost. Framing the positive class as unsafe made
   recall and the false-negative cost explicit, which is the right lens for a
   safety tool, even though, here, it exposed that the model adds no value.
4. Weak features cap any linear model. AUC of about 0.52 says the nine features
   are nearly independent of potability in this data. Better data or non-linear
   models (and real feature engineering) would be the next step, not more
   epochs.

7. Limitations (stated openly)

- The data is global, not Lebanese. This is a proof of concept for a
  Lebanon-motivated tool, trained on a global public dataset. It is not, and
  must not be presented as, a validated instrument for Lebanese water. A genuine
  deployment would require locally collected, laboratory-verified samples and
  likely additional microbiological features (for example E. coli counts) that
  this chemical-only dataset lacks.
- The chosen dataset has limited predictive signal. As shown, a linear
  classifier cannot separate its classes. We report this honestly rather than
  hiding it. The negative result is itself the most instructive outcome and a
  realistic reflection of how first modelling attempts often go.

( Values are written to
`outputs/metrics.json`. Seed 42, learning rate 0.1, 2000 epochs.)
