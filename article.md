# Article Outline: Logistic Regression & Gradient Descent From Scratch (With Visual Intuition)

> **Status Tracker** (check off sections as we draft them together)
> - [x] Working Title & Hook
> - [x] Section 1: Why Classification Needs More Than a Straight Line
> - [x] Section 2: The Sigmoid Function — Turning Raw Scores Into Probabilities
> - [x] Section 3: How Do We Measure Wrongness? (Binary Cross-Entropy / Log-Loss)
> - [ ] Section 4: Gradient Descent — Walking Downhill Without Getting Lost
> - [ ] Section 5: Batch vs. Mini-Batch vs. Stochastic Gradient Descent
> - [ ] Section 6: Real-World Case Study — Classifying Raisins Without Data Leakage
> - [ ] Section 7: Evaluating Beyond Accuracy & Checking Our Math Against `scikit-learn`
> - [ ] Section 8: Common Beginner Pitfalls & Key Takeaways

---

# Logistic Regression with Gradient Descent: A Visual Guide From Scratch

*How a model turns straight-line math into calibrated probabilities, learns from its mistakes step by step, and matches `scikit-learn` to 4 decimal places.*

> **Who this is for:** Beginners in machine learning who know basic Python and high-school algebra, and want to move past calling `.fit()` as a black box. No advanced calculus required—every equation is paired with visual intuition.
>
> **Companion Code:** All modular NumPy code, unit tests, and the interactive Jupyter notebook live in [Minhhoang2606/logistic-regression-gradient-descent](https://github.com/Minhhoang2606/logistic-regression-gradient-descent).

---

## Introduction

If you have ever trained a binary classifier in `scikit-learn`, it probably looked something like this:

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression().fit(X_train, y_train)
```

Two lines of code, and out come predictions. It feels effortless—almost magical—until two nagging questions pop up:

1. **Why is a classification algorithm called "regression"?**
2. **What is actually happening inside `.fit()` when the model "learns" its weights?**

Most tutorials answer those questions in one of two extremes: they either wave their hands and keep everything behind a library call, or they drop a wall of partial derivatives with zero intuition for *why* the math looks the way it does.

In this guide, we take a visual-first path from zero to a working, production-clean classifier in pure NumPy. Rather than memorizing formulas, we will see *why* each piece exists before writing a single line of code:

- **See the intuition first:** Why a straight line fails for yes/no predictions, how a model outputs probabilities, and how it gradually learns from its mistakes.
- **Build it cleanly from scratch:** Write a clear, readable version in pure Python/NumPy—and avoid the subtle pitfalls that quietly break beginner implementations.
- **Put it to the test on real data:** Train our model to classify 900 real raisin grains, evaluate how trustworthy its predictions are, and verify that our from-scratch code matches `scikit-learn`.

Let's start with the simplest question of all: why can't we just draw a straight line and call it a day?

---

## 1. Why Linear Regression Breaks on Classification

Suppose we want to answer a simple yes-or-no question: **given how many hours a student studied, will they pass (`1`) or fail (`0`) an exam?**

Since you already know Linear Regression draws a line through data points, a natural first instinct is to fit a straight line to those `0`s and `1`s and treat its output as a probability—say, anything at or above `0.5` means "Pass," and anything below `0.5` means "Fail."

Look at what happens when we actually try that:

![Why Use Sigmoid Instead of a Straight Line](figures/01_why_sigmoid.png)

That dashed purple line runs into three immediate problems:

1. **It predicts impossible probabilities.** Probabilities must live between `0` (`0%` chance) and `1` (`100%` chance). Yet a straight line extends forever in both directions—dropping below `0` on the left and climbing past `1` on the right (the shaded pink zones).
2. **A single outlier hijacks the decision boundary and causes misclassifications.** Look at that one diligent student at `15.0` hours. Because Linear Regression minimizes the vertical distance from every point to the line, that far-right point pulls the right end of the line flatter, dragging its `0.5` cutoff to `~4.5` hours. As a result, the passing student at `4.2` hours (circled in red) falls below `0.5` and gets **misclassified as Fail**—while the Sigmoid curve stays centered at `~4.0` hours and classifies every student accurately.
3. **Certainty should level off, not climb forever.** Going from `3.5` to `4.5` hours of study makes a huge difference around the pass/fail borderline. Going from `10` to `20` hours should not push someone's chance of passing from `100%` to `200%`—once you are confident it's a Pass, the probability should smoothly flatten out near `1`.

What we really want is an **S-shaped curve** (the solid blue curve in the chart) that stays flat near `0` for low scores, rises steeply near the decision boundary, and levels off cleanly near `1` for high scores—never leaving `(0, 1)`.

That S-shaped curve is called the **Sigmoid function**, and it is the bridge from Linear Regression to Logistic Regression.

---

## 2. The Sigmoid Function — Turning Raw Scores Into Probabilities

Remember the first question from the introduction: *why is a classification algorithm called "regression"?*

Because under the hood, Logistic Regression **does** start with a regular linear equation! For a single feature $x$ (like hours studied), it first computes a raw score $z$:

$$z = w \cdot x + b$$

You can think of $z$ as an **unbounded confidence score** (often called a *logit*):
- A **large positive** $z$ means strong evidence for `1` (Pass).
- $z = 0$ means complete uncertainty (`50/50`).
- A **large negative** $z$ means strong evidence for `0` (Fail).

To turn that unbounded score $z$ into a valid probability between `0` and `1`, Logistic Regression passes $z$ through the **Sigmoid function**:

$$\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}$$

Don't worry about memorizing the formula—just plug in three simple values of $z$ to see how it behaves:

| Raw Score $z$ | Calculation $\frac{1}{1 + e^{-z}}$ | Predicted Probability $\hat{p}$ | Meaning |
| :---: | :---: | :---: | :--- |
| `-5` | $\frac{1}{1 + e^{5}} \approx \frac{1}{1 + 148.4}$ | `0.007` | Very confident it is `0` (Fail) |
| `0` | $\frac{1}{1 + e^{0}} = \frac{1}{1 + 1}$ | `0.500` | Right on the `50%` decision boundary |
| `+5` | $\frac{1}{1 + e^{-5}} \approx \frac{1}{1 + 0.0067}$ | `0.993` | Very confident it is `1` (Pass) |

Notice how cleanly the two knobs inside $z = w \cdot x + b$ shape that S-curve:
- **The weight $w$** controls how *steep* the transition is (larger $|w|$ makes the jump from `0` to `1` sharper; the sign of $w$ decides whether the curve slopes up or down).
- **The bias $b$** slides the entire curve left or right, shifting where the `50%` cutoff lands.

And when our dataset has multiple features (not just hours studied, but 7 raisin measurements $x_1, x_2, \dots, x_7$), we simply give each feature its own weight:

$$z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b = \mathbf{w}^\top \mathbf{x} + b$$

### One Practical Python Gotcha: Preventing Overflow

If you write `1 / (1 + np.exp(-z))` directly in Python, large negative scores like `z = -1000` force NumPy to compute `np.exp(1000)`, which overflows standard 64-bit floating-point numbers and triggers runtime warnings.

In [`src/model.py`](src/model.py), we avoid that cleanly by clipping extreme scores to `[-500, 500]` first (since $\sigma(-500)$ and $\sigma(500)$ are already indistinguishable from `0` and `1` at floating-point precision):

```python
import numpy as np

def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    # Clip extreme logits to avoid exp() overflow warnings in float64 arithmetic.
    z_arr = np.asarray(z, dtype=float)
    z_clipped = np.clip(z_arr, -500.0, 500.0)
    result = 1.0 / (1.0 + np.exp(-z_clipped))
    return float(result) if np.isscalar(z) else result
```

Now we have a clean way to turn any set of weights $(w, b)$ into probabilities between `0` and `1`. Next comes the heart of machine learning: **how do we score how good or bad a model's probabilities are so it can learn better weights?**

---

## 3. How Do We Measure Wrongness? (Binary Cross-Entropy / Log-Loss)

Once our Sigmoid function produces a probability $\hat{p}$, we need a **scoreboard**—a way to measure how wrong our model's predictions are so it knows which direction to improve.

Forget giant formulas for a moment and start with **one example** and a simple **`if / else` rule**:
- **If the true label is `y = 1` (Passed):** we want $\hat{p}$ close to `1`, so we score the mistake as $-\log(\hat{p})$.
- **If the true label is `y = 0` (Failed):** we want $\hat{p}$ close to `0` (meaning $1 - \hat{p}$ is close to `1`), so we score the mistake as $-\log(1 - \hat{p})$.

Why the logarithm? Look at what $-\log(\hat{p})$ does for a passing student (`y = 1`):

| Model's Predicted Probability $\hat{p}$ | Penalty $-\log(\hat{p})$ | Interpretation |
| :---: | :---: | :--- |
| `0.99` | `0.010` | Confident and right $\to$ almost zero penalty |
| `0.50` | `0.693` | Sitting on the fence $\to$ moderate penalty |
| `0.01` | `4.605` | Confident and wrong $\to$ **huge penalty!** |

You can see both cases side by side below:

![Log-Loss Intuition](figures/02_log_loss_intuition.png)

### Why Not Just Use Mean Squared Error (MSE)?

If you used Linear Regression before, you might wonder why we don't simply measure $(y - \hat{p})^2$. Two reasons:
1. **MSE barely punishes overconfident mistakes.** If `y = 1`, predicting `0.01` gives an MSE of $0.99^2 \approx 0.98$, barely worse than predicting `0.30` ($0.49$). Log-Loss, by contrast, shoots steeply upward toward $\infty$ whenever the model is confidently wrong.
2. **MSE + Sigmoid creates a bumpy surface.** Combining squared error with the S-shaped Sigmoid curve produces flat, non-convex plateaus where learning stalls. Combining **Log-Loss + Sigmoid** guarantees a single smooth, **convex bowl**—meaning there is only **one** bottom to find, with no false traps.

### Writing the `if / else` Rule as One Clean Formula

Instead of writing two separate equations for `y = 1` and `y = 0`, mathematicians use a clever multiplication switch to merge them into one line for a single sample:

$$\text{Loss} = -\Big[ y \log(\hat{p}) + (1 - y)\log(1 - \hat{p}) \Big]$$

Check both cases—it really is just our `if / else` rule in disguise:
- When `y = 1`, the `(1 - y)` factor becomes `0`, wiping out the second half and leaving $-\log(\hat{p})$.
- When `y = 0`, the `y` factor becomes `0`, wiping out the first half and leaving $-\log(1 - \hat{p})$.

To score the whole dataset of $N$ examples, we simply take the **average** across every sample:

$$J(\mathbf{w}, b) = -\frac{1}{N}\sum_{i=1}^{N}\Big[ y_i \log(\hat{p}_i) + (1 - y_i)\log(1 - \hat{p}_i) \Big]$$

This average score is called **Binary Cross-Entropy** (or **Log-Loss**).

### One Practical Python Gotcha: Avoiding `log(0) -> NaN`

In real Python code, what happens if a confident model outputs `y_proba = 1.0` for a sample whose true label is `y_true = 1`? Even though the prediction is *perfect*, NumPy evaluates `(1 - 1.0) * np.log(1 - 1.0)` = `0.0 * np.log(0.0)` = `0.0 * (-inf)`, which produces **`NaN`** in IEEE floating-point math and poisons the rest of training.

In [`src/model.py`](src/model.py), we prevent that cleanly by clipping probabilities just inside `(0, 1)` (to `[1e-15, 1 - 1e-15]`) before taking logarithms:

```python
import numpy as np

def binary_cross_entropy(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    eps: float = 1e-15,
) -> float:
    # Clip probabilities away from exact 0 and 1 to prevent log(0) -> NaN.
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(y_proba, dtype=float), eps, 1.0 - eps)
    return float(-np.mean(y_arr * np.log(p_arr) + (1.0 - y_arr) * np.log(1.0 - p_arr)))
```

Now we know how to turn weights into probabilities (Section 2) and how to score how wrong those probabilities are (Section 3). Next, let's see how the model actually **adjusts its weights step by step to walk to the bottom of that Log-Loss bowl**.

---

### Section 4: Gradient Descent — Walking Downhill Without Getting Lost
- **Core Idea**: No closed-form formula exists for Logistic Regression weights, so we step iteratively down the convex Log-Loss bowl.
- **Analogy**: Blindfolded hiker feeling the slope under their feet and taking steps proportional to the steepness.
- **The Gradient Formulas (pure Logistic Regression first — start with 1D hand-worked numbers, then show the vectorized form)**:
  $$\frac{\partial J}{\partial \mathbf{w}} = \frac{1}{N}\mathbf{X}^\top(\hat{\mathbf{p}} - \mathbf{y}), \qquad \frac{\partial J}{\partial b} = \frac{1}{N}\sum_{i=1}^{N}(\hat{p}_i - y_i)$$
  - Highlight why $(\hat{p} - y)$ makes intuitive sense: error sign tells direction, error size tells magnitude.
  - Highlight why dividing by $N$ is mandatory (keeps learning rate independent of dataset/batch size!).
- **The Learning Rate ($\alpha$) Dilemma**:
  - Too small $\to$ crawls slowly.
  - Well-tuned $\to$ smooth descent to the unique minimum.
  - Too large $\to$ overshoots the valley and oscillates!
- **Planned Visual**: `figures/03_gd_contour_and_lr.png` (2D contour path + learning-rate comparison curves).

---

### Section 5: Batch vs. Mini-Batch vs. Stochastic Gradient Descent
- **Core Idea**: Trading off gradient accuracy vs. update frequency per epoch.
- **Comparison Table**: Batch (`batch_size=None`), Mini-Batch (`batch_size=32`), and SGD (`batch_size=1`).
- **Key Educational Point**: Why comparing optimizers requires logging full-dataset loss **once per epoch** (otherwise Mini-Batch/SGD x-axes have $23\times$ or $720\times$ more points than Batch GD).
- **Implementation Pitfall**: Handling remainder batches cleanly without duplicating samples or crashing on batch size `1` (reference `src/model.py`).
- **Planned Visual**: `figures/04_batch_minibatch_sgd.png`.

---

### Section 6: Real-World Case Study — Classifying Raisins Without Data Leakage
- **Dataset Intro**: UCI Raisin Dataset (900 grains, 7 morphological features, `Kecimen` vs. `Besni`).
- **Two Rookie Traps We Avoid (`src/preprocessing.py`)**:
  1. *Sorted classes in the raw file* (`Kecimen` rows 0–449, `Besni` rows 450–899) $\to$ why we use **stratified shuffled splitting**.
  2. *Wildly different feature scales* (`Area ~ 88,000` vs. `Extent ~ 0.70`) $\to$ why we standardize using **training-set statistics only** (`StandardScalerScratch`).
- **Seeing What the Model Learned**:
  - Visualizing the linear decision boundary in 2D (`MajorAxisLength` vs. `MinorAxisLength`).
- **Planned Visual**: `figures/05_decision_boundary_2d.png`.

---

### Section 7: Evaluating Beyond Accuracy & Matching `scikit-learn`
- **Beyond Accuracy**:
  - Confusion Matrix (`78 TN, 12 FP, 12 FN, 78 TP`), Precision (`86.7%`), Recall (`86.7%`), Specificity (`86.7%`), F1 (`86.7%`).
  - ROC-AUC (`0.935`): why threshold-free ranking quality matters.
  - Probability separation histogram: seeing model confidence across classes.
- **Introducing Optional L2 Regularization & Sanity-Checking Against `scikit-learn`**:
  - Introduce L2 regularization ($\frac{\lambda}{2}\|\mathbf{w}\|_2^2$) here for the first time, motivated concretely by the Raisin dataset's strongly correlated features (`Area` and `ConvexArea`) and by `scikit-learn`'s default penalty.
  - Show how L2 regularization maps to `scikit-learn`'s $C = \frac{1}{N \cdot \lambda}$ (and why the bias term is never regularized).
  - Highlight the verified result: `86.7%` test accuracy, `0.9349` AUC, `0.3185` log-loss, and weight agreement within $2.96 \times 10^{-4}$.
- **Planned Visuals**: `figures/06_evaluation_diagnostics.png` and `figures/07_feature_weights_and_sklearn_check.png`.

---

### Section 8: Common Beginner Pitfalls & Closing Takeaways
- **Checklist of 5 Pitfalls**:
  1. Forgetting to divide the gradient by batch size $N$.
  2. Standardizing before splitting (train/test data leakage).
  3. Leaving `np.exp(-z)` and `np.log(p)` unclipped.
  4. Comparing Batch vs. Mini-Batch loss on inconsistent x-axes.
  5. Trusting accuracy alone without checking probabilities, ROC-AUC, or a library baseline.
- **Core Math Cheat Sheet**: Compact summary of all equations at the end once every symbol has been introduced visually.
- **Next Steps for Readers**: Try changing `l2_reg`, adjusting the classification threshold from `0.5`, or extending `LogisticRegressionGD` to multi-class Softmax Regression.
