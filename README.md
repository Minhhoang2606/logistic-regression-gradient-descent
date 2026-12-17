# Logistic Regression with Gradient Descent — A Visual Guide From Scratch

A beginner-friendly, mathematically sound implementation of **Binary Logistic Regression** trained with **Gradient Descent** (Full-Batch, Mini-Batch, and Stochastic) in pure NumPy—complete with intuitive visualizations, leakage-free preprocessing, unit tests, and exact verification against `scikit-learn`.

> **Full Walkthrough Article:** Read the complete step-by-step beginner guide in [article.md](article.md).

---

## Why This Project Exists

Most introductory tutorials either treat `LogisticRegression().fit(X, y)` as a black box or jump straight to matrix calculus without explaining *why* each equation works. This repository bridges both worlds:

1. **Visual Intuition First**: Every concept—from why linear regression breaks on binary labels to how learning rates behave on a convex loss surface—is backed by annotated plots.
2. **Production-Clean Math**: Numerically stable `sigmoid` (no `exp` overflow), clipped `binary_cross_entropy` (no `log(0)` `NaN`s), averaged gradients, L2 regularization (excluding bias), and training-only standardization.
3. **Verified Correctness**: Finite-difference gradient checks and a side-by-side benchmark showing our from-scratch model converges to the exact same solution as `scikit-learn`.

---

## Visual Walkthrough

### 1. Why Sigmoid Instead of a Straight Line?
![Why Use Sigmoid Instead of a Straight Line](figures/01_why_sigmoid.png)

### 2. How Log-Loss Scores Predictions
![Log-Loss Intuition](figures/02_log_loss_intuition.png)

### 3. Gradient Descent Downhill Path & Learning Rate Effects
![Gradient Descent Contour and Learning Rate Comparison](figures/03_gd_contour_and_lr.png)

### 4. Exploratory Data Analysis (UCI Raisin Dataset)
![UCI Raisin Dataset EDA](figures/03b_raisin_eda.png)

### 5. Batch vs. Mini-Batch vs. Stochastic Gradient Descent (UCI Raisin Dataset)
![Batch vs Mini-Batch vs SGD](figures/04_batch_minibatch_sgd.png)

### 6. 2D Linear Decision Boundary & Probability Contours
![2D Decision Boundary](figures/05_decision_boundary_2d.png)

### 7. Holdout Test Diagnostics & `scikit-learn` Verification
![Test Set Evaluation Diagnostics](figures/06_evaluation_diagnostics.png)
![Learned Weights Comparison](figures/07_feature_weights_and_sklearn_check.png)

---

## Core Math at a Glance

1. **Linear Score (Logit) & Sigmoid Mapping**:
   $$z = \mathbf{w}^\top \mathbf{x} + b, \qquad \hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$$
2. **Binary Cross-Entropy (Log-Loss)**:
   $$J(\mathbf{w}, b) = -\frac{1}{N}\sum_{i=1}^{N}\Big[y_i \log(\hat{p}_i) + (1 - y_i)\log(1 - \hat{p}_i)\Big]$$
3. **Averaged Gradient Descent Updates**:
   $$\frac{\partial J}{\partial \mathbf{w}} = \frac{1}{N}\mathbf{X}^\top(\hat{\mathbf{p}} - \mathbf{y}), \qquad \frac{\partial J}{\partial b} = \frac{1}{N}\sum_{i=1}^{N}(\hat{p}_i - y_i)$$
   $$\mathbf{w} \leftarrow \mathbf{w} - \alpha \frac{\partial J}{\partial \mathbf{w}}, \qquad b \leftarrow b - \alpha \frac{\partial J}{\partial b}$$

> **Optional L2 Regularization (`l2_reg`):** By default, `LogisticRegressionGD` uses `l2_reg=0.0` (pure Logistic Regression above). When features are strongly correlated—such as `Area` and `ConvexArea` in the UCI Raisin Dataset—adding a small L2 penalty $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ to $J$ (which adds $\lambda\mathbf{w}$ to $\frac{\partial J}{\partial \mathbf{w}}$) keeps weights stable and matches `scikit-learn`'s default L2 regularization via $C = \frac{1}{N \cdot \lambda}$.

---

## Benchmark Results (UCI Raisin Dataset)

Evaluated on a stratified 80/20 split (`720` train / `180` test, `random_state=42`) with `StandardScalerScratch` fitted strictly on the training set and L2 regularization $\lambda = 10^{-3}$ (matched to `scikit-learn` $C = \frac{1}{N \cdot \lambda} \approx 1.3889$):

| Model | Accuracy | F1-Score | ROC-AUC | Log-Loss |
| :--- | :---: | :---: | :---: | :---: |
| Batch GD (100 epochs, `lr=0.25`) | 0.8667 | 0.8667 | 0.9325 | 0.3261 |
| Mini-Batch GD (`bs=32`, 100 epochs, `lr=0.05`) | 0.8667 | 0.8667 | 0.9333 | 0.3232 |
| SGD (`bs=1`, 100 epochs, `lr=0.005`) | 0.8667 | 0.8667 | 0.9347 | 0.3212 |
| **Batch GD (Converged, 4,876 epochs)** | **0.8667** | **0.8667** | **0.9349** | **0.3185** |
| **`scikit-learn` `LogisticRegression`** | **0.8667** | **0.8667** | **0.9349** | **0.3185** |

- **Parameter Agreement**: $\max |w_{\text{scratch}} - w_{\text{sklearn}}| = 2.96 \times 10^{-4}$ and $|b_{\text{scratch}} - b_{\text{sklearn}}| = 4.35 \times 10^{-6}$.
- **Confusion Matrix (`n = 180`)**: `[[78 TN, 12 FP], [12 FN, 78 TP]]` (86.7% sensitivity, 86.7% specificity).

---

## Project Structure

```text
.
├── data/
│   └── Raisin_Dataset.xlsx          # UCI Raisin Dataset (900 grains, 7 morphological features)
├── figures/                         # 8 educational and diagnostic plots
├── outputs/
│   └── metrics_summary.json         # Reproducible test metrics and weight comparison
├── src/
│   ├── __init__.py
│   ├── model.py                     # sigmoid, binary_cross_entropy, LogisticRegressionGD
│   ├── preprocessing.py             # Dataset loader, stratified split, StandardScalerScratch
│   ├── metrics.py                   # Confusion matrix, precision/recall/F1, ROC-AUC
│   └── visualizations.py            # Beginner-friendly matplotlib/seaborn plotting utilities
├── tests/
│   └── test_logistic_regression.py  # Gradient checks, stability, batching, sklearn tests
├── article.md                       # Complete beginner-friendly visual article
├── logistic_regression_gd.ipynb     # Interactive step-by-step tutorial notebook
├── main.py                          # End-to-end training, figure generation, and benchmark
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit tests (gradient checks, numerical stability, sklearn equivalence)
python -m unittest discover -s tests -v

# 3. Run the full pipeline (recreates figures/ and outputs/metrics_summary.json)
python main.py

# 4. Explore the interactive visual tutorial
jupyter notebook logistic_regression_gd.ipynb
```

---

## Dataset Citation

- [**UCI Machine Learning Repository — Raisin Dataset**](https://archive.ics.uci.edu/dataset/850/raisin): Çınar, İ., Koklu, M., & Tasdemir, Ş. (2020). *Classification of Raisin Grains Using Machine Vision and Artificial Intelligence Methods*. Gazi Journal of Engineering Sciences, 6(3), 200–209.

## License

Licensed under the [MIT License](LICENSE).
