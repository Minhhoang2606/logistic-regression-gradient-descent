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

In this guide, we take a visual-first path from zero to a working, production-clean classifier in pure NumPy. Our concrete goal is to classify **900 real raisin grains** from the [**UCI Raisin Dataset**](https://archive.ics.uci.edu/dataset/850/raisin) into two varieties—**Kecimen** (`0`) and **Besni** (`1`)—using 7 geometric image measurements such as area, axis lengths, and perimeter.

Along the way, we will see *why* each piece exists before writing a single line of code:

- **Understand the problem and data first:** Explore our 900 raisin samples visually to uncover scale differences, class patterns, and hidden quirks before modeling.
- **See the math intuition visually:** Why a straight line fails for yes/no predictions, how a model outputs probabilities, and how it learns step by step from its mistakes.
- **Build and verify from scratch:** Write a clean implementation in pure Python/NumPy, avoid the subtle pitfalls that quietly break beginner models, and verify that our solution matches `scikit-learn`.

Before writing a single equation, let's inspect the dataset we're trying to classify and see what it tells us.

---

## 1. Meet the Data & Exploratory Data Analysis (UCI Raisin Dataset)

The [**UCI Raisin Dataset**](https://archive.ics.uci.edu/dataset/850/raisin) is a real-world agricultural dataset containing **900 raisin grains** harvested in Turkey, photographed with a machine-vision system (Çınar et al., 2020). Each row represents one raisin grain described by **7 morphological features**, and our task is a classic binary classification problem: predict whether each grain is **Kecimen (`0`)** or **Besni (`1`)**.

Whenever we open a new dataset, the very first habit is to inspect a few sample rows and check its column types and missing values:

```python
import pandas as pd

# Load the raw Excel dataset and inspect sample rows, column types, and missing counts.
df = pd.read_excel("data/Raisin_Dataset.xlsx")
df.head()
df.info()
```

**`df.head()`** — first 5 raisin grains:

| | `Area` | `MajorAxisLength` | `MinorAxisLength` | `Eccentricity` | `ConvexArea` | `Extent` | `Perimeter` | `Class` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | 87524 | 442.246011 | 253.291155 | 0.819738 | 90546 | 0.758651 | 1184.040 | `Kecimen` |
| **1** | 75166 | 406.690687 | 243.032436 | 0.801805 | 78789 | 0.684130 | 1121.786 | `Kecimen` |
| **2** | 90856 | 442.267048 | 266.328318 | 0.798354 | 93717 | 0.637613 | 1208.575 | `Kecimen` |
| **3** | 45928 | 286.540559 | 208.760042 | 0.684989 | 47336 | 0.699599 | 844.162 | `Kecimen` |
| **4** | 79408 | 352.190770 | 290.827533 | 0.564011 | 81463 | 0.792772 | 1073.251 | `Kecimen` |

**`df.info()`** — confirming `900` non-null rows across `7` numeric features and `1` categorical target column (`Class`):

```text
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 900 entries, 0 to 899
Data columns (total 8 columns):
 #   Column           Non-Null Count  Dtype  
---  ------           --------------  -----  
 0   Area             900 non-null    int64  
 1   MajorAxisLength  900 non-null    float64
 2   MinorAxisLength  900 non-null    float64
 3   Eccentricity     900 non-null    float64
 4   ConvexArea       900 non-null    int64  
 5   Extent           900 non-null    float64
 6   Perimeter        900 non-null    float64
 7   Class            900 non-null    object 
dtypes: float64(5), int64(2), object(1)
memory usage: 56.4+ KB
```

Here is what each of those 7 features measures and how widely their scales differ:

| Feature | What It Measures | Mean | Min → Max |
| :--- | :--- | :---: | :---: |
| `Area` | Pixel area inside the raisin boundary | `87,804.13` | `25,387` → `235,047` |
| `MajorAxisLength` | Length of the longest ellipse axis | `430.93` | `225.63` → `997.29` |
| `MinorAxisLength` | Length of the shortest ellipse axis | `254.49` | `143.71` → `492.28` |
| `Eccentricity` | How elongated the ellipse is (`0` = circle, `1` = line) | `0.78` | `0.35` → `0.96` |
| `ConvexArea` | Pixel area of the smallest convex hull around the grain | `91,186.09` | `26,139` → `278,217` |
| `Extent` | Ratio of grain area to its bounding-box area | `0.70` | `0.38` → `0.84` |
| `Perimeter` | Length of the grain's outer boundary | `1,165.91` | `619.07` → `2,697.75` |

![Exploratory Data Analysis — UCI Raisin Dataset](https://raw.githubusercontent.com/Minhhoang2606/logistic-regression-gradient-descent/main/figures/03b_raisin_eda.png)

### Four EDA Takeaways That Shape Our Entire Pipeline

Looking at the numbers and the two charts above reveals four practical facts before we train anything:

1. **Balanced classes — but sorted in the raw file.** The dataset has an exact 50/50 split (`450` `Kecimen` and `450` `Besni`). However, the Excel file stores all `450` `Kecimen` rows first and all `450` `Besni` rows last. Simply slicing the first 80% without shuffling risks ordering bias, so we use a **stratified shuffled 80/20 split** (`720` training samples, `180` test samples).
2. **A 5-orders-of-magnitude scale gap.** `Area` averages nearly `88,000`, while `Extent` sits around `0.70`. Feeding unscaled features into Gradient Descent forces the optimizer to crawl along flat valleys. We standardize every feature to mean `0` and standard deviation `1`—and critically, we compute that mean and standard deviation **strictly on the training set** so test information never leaks into training.
3. **Clear visual separation between varieties.** In the left boxplot, `Besni` grains (red) consistently score higher than `Kecimen` grains (blue) on size features like `Perimeter`, `MajorAxisLength`, and `Area`, while `Extent` overlaps heavily. That tells us a linear classifier should separate the two varieties reasonably well.
4. **Strong collinearity among size measurements.** Look at the right correlation heatmap: `Area` and `ConvexArea` have a correlation of `1.00`, and `MajorAxisLength` and `Perimeter` sit at `0.98`. Keep that fact in your back pocket—later in Section 7, it explains why adding mild **L2 regularization** keeps redundant feature weights steady.

In [`src/preprocessing.py`](https://github.com/Minhhoang2606/logistic-regression-gradient-descent/blob/main/src/preprocessing.py), preparing the dataset cleanly takes just a few lines:

```python
# Load features/labels, split with stratified shuffling, and scale using training statistics only.
X, y, feature_names, class_names = load_raisin_dataset("data/Raisin_Dataset.xlsx")
X_train_raw, X_test_raw, y_train, y_test = stratified_train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScalerScratch()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)
```

Now that we know what our data looks like—and have split and standardized it cleanly—let's build the Logistic Regression algorithm itself, starting with a single real feature from our raisin dataset to see why a straight line isn't enough.

---

## 2. Why Linear Regression Breaks on Classification

Suppose we try to classify **Kecimen (`0`) vs. Besni (`1`)** using just **one feature** from Section 1: **`MajorAxisLength`** (how long each raisin is in pixels).

Since you already know Linear Regression draws a straight line through data points, a natural first instinct is to fit a straight line to those `0`s and `1`s and treat its output as a probability—say, anything at or above `0.5` means `Besni`, and anything below `0.5` means `Kecimen`.

Look at what happens when we actually run that on all **900 real raisins**:

![Why Use Sigmoid Instead of a Straight Line](https://raw.githubusercontent.com/Minhhoang2606/logistic-regression-gradient-descent/main/figures/01_why_sigmoid.png)

That dashed purple line runs into three immediate problems on our real dataset:

1. **It predicts impossible probabilities on 101 real raisins.** Probabilities must live between `0` (`0%` chance) and `1` (`100%` chance). Yet a straight line keeps sloping forever—predicting `p < 0` for **15 shorter `Kecimen` grains** and `p > 1` for **86 longer `Besni` grains** (the shaded pink zones).
2. **Extreme grains hijack the decision boundary and misclassify 28 `Besni` raisins.** Notice the extra-long `Besni` grains stretching out past `800–997` pixels on the right. Because Linear Regression minimizes vertical distance across all points, those long outliers pull the right side of the line flatter, dragging its `0.5` cutoff up to **`430.9` px** compared to Logistic Regression's **`414.5` px**. Inside that shifted gap (`414.5–430.9` px), **28 real `Besni` grains** (highlighted in red) are misclassified as `Kecimen` by OLS while Logistic Regression classifies them correctly (trading off `19` overlapping `Kecimen` grains in the same strip for a net gain of **9 fewer errors**: `86.2%` vs. `85.2%`). Notice that both models still miss the naturally overlapping grains far from the cutoff—that's expected when relying on just **1 feature out of 7**, which is why we'll combine all 7 measurements next.
3. **Certainty should level off, not climb forever.** Around `400–450` px, a small change in grain length matters a lot. Once a raisin is `800` px or `950` px long, we are already certain it is `Besni`—the probability should smoothly flatten out near `1`, not climb past `100%`.

What we really want is an **S-shaped curve** (the solid blue curve in the chart) that stays flat near `0` for shorter `Kecimen` grains, rises steeply near the `414.5` px boundary, and levels off cleanly near `1` for longer `Besni` grains—never leaving `(0, 1)`.

That S-shaped curve is called the **Sigmoid function**, and it is the bridge from Linear Regression to Logistic Regression.

---

## 3. The Sigmoid Function — Turning Raw Scores Into Probabilities

Remember the first question from the introduction: *why is a classification algorithm called "regression"?*

Because under the hood, Logistic Regression **does** start with a regular linear equation! For a single standardized feature `x` (like standardized `MajorAxisLength`), it first computes a raw score `z`:

$$z = w \cdot x + b$$

You can think of `z` as an **unbounded confidence score** (often called a *logit*):
- A **large positive** `z` means strong evidence for `1` (`Besni`).
- `z = 0` means complete uncertainty (`50/50`).
- A **large negative** `z` means strong evidence for `0` (`Kecimen`).

To turn that unbounded score `z` into a valid probability between `0` and `1`, Logistic Regression passes `z` through the **Sigmoid function**:

$$\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}$$

Don't worry about memorizing the formula—just plug in three simple values of `z` to see how it behaves:

| Raw Score `z` | Calculation `1 / (1 + e⁻ᶻ)` | Predicted Probability `p̂` | Meaning |
| :---: | :---: | :---: | :--- |
| `-5` | `1 / (1 + e⁵) ≈ 1 / (1 + 148.4)` | `0.007` | Very confident it is `0` (`Kecimen`) |
| `0` | `1 / (1 + e⁰) = 1 / (1 + 1)` | `0.500` | Right on the `50%` decision boundary |
| `+5` | `1 / (1 + e⁻⁵) ≈ 1 / (1 + 0.0067)` | `0.993` | Very confident it is `1` (`Besni`) |

Notice how cleanly the two knobs inside `z = w · x + b` shape that S-curve:
- **The weight `w`** controls how *steep* the transition is (larger `|w|` makes the jump from `0` to `1` sharper; the sign of `w` decides whether the curve slopes up or down).
- **The bias `b`** slides the entire curve left or right, shifting where the `50%` cutoff lands.

And when our dataset includes all 7 raisin measurements (`x₁, x₂, ..., x₇`), we simply give each feature its own weight:

$$z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b = \mathbf{w}^\top \mathbf{x} + b$$

### One Practical Python Gotcha: Preventing Overflow

If you write `1 / (1 + np.exp(-z))` directly in Python, large negative scores like `z = -1000` force NumPy to compute `np.exp(1000)`, which overflows standard 64-bit floating-point numbers and triggers runtime warnings.

In [`src/model.py`](https://github.com/Minhhoang2606/logistic-regression-gradient-descent/blob/main/src/model.py), we avoid that cleanly by clipping extreme scores to `[-500, 500]` first (since `σ(-500)` and `σ(500)` are already indistinguishable from `0` and `1` at floating-point precision):

```python
import numpy as np

def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    # Clip extreme logits to avoid exp() overflow warnings in float64 arithmetic.
    z_arr = np.asarray(z, dtype=float)
    z_clipped = np.clip(z_arr, -500.0, 500.0)
    result = 1.0 / (1.0 + np.exp(-z_clipped))
    return float(result) if np.isscalar(z) else result
```

Now we have a clean way to turn any set of weights `(w, b)` into probabilities between `0` and `1`. Next comes the heart of machine learning: **how do we score how good or bad a model's probabilities are so it can learn better weights?**

---

## 4. How Do We Measure Wrongness? (Binary Cross-Entropy / Log-Loss)

Once our Sigmoid function produces a probability `p̂`, we still don't know whether our current weights `(w, b)` are any good. To learn, the model needs a **loss function**—a single scoreboard number that measures how wrong its predicted probabilities are compared to the true labels across all raisins. With a clear loss score, training becomes a concrete goal: **adjust the weights to push that loss as close to `0` as possible**.

### Building the Loss Scoreboard in 3 Simple Steps

You can design the exact right loss scoreboard in three commonsense steps:

1. **Always score the probability given to the *true* variety (`p_true`).** Sigmoid gives `p̂ = P(Besni)`. Since there are only two varieties, `P(Kecimen)` must be `1 - p̂` (for example, `80%` `Besni` means `20%` `Kecimen`). So for **one raisin grain**, the probability our model gave to the **right answer** is:
   - `p̂` if the grain really is `Besni` (`y = 1`),
   - `1 - p̂` if the grain really is `Kecimen` (`y = 0`).
   We want `p_true` as close to `1.0` as possible on every grain.
2. **Take `log(...)` to turn multiplying probabilities into adding them.** By basic probability rules, how likely the model thinks *all* `900` grains are together is the **product** of their individual `p_true` values (`0.85 × 0.90 × ...`). Multiply 900 decimals together and a computer rounds `0.85⁹⁰⁰ ≈ 10⁻⁶⁴` toward `0.0`! Because `log(a × b) = log(a) + log(b)`, taking the logarithm turns that fragile product into a safe **sum** without changing which weights are best.
3. **Add a minus sign (`-`) so smaller means better.** For any probability in `(0, 1)`, `log(p_true)` is **negative** (e.g., `log(0.99) ≈ -0.01`, `log(0.01) ≈ -4.61`). Putting a `-` in front flips those numbers positive so `0` means *perfect* and bigger means *worse*—turning our goal into **minimizing** a positive loss. *(In statistics, these three steps are called **minimizing negative log-likelihood**.)*

Put those three steps together and we get a simple **`if / else` rule** for one raisin grain:
- **If the true variety is `y = 1` (`Besni`):** `p_true = p̂`, so `Loss = -log(p̂)`.
- **If the true variety is `y = 0` (`Kecimen`):** `p_true = 1 - p̂`, so `Loss = -log(1 - p̂)`.

Look at what `-log(p̂)` does numerically for a `Besni` grain (`y = 1`):

| Model's Predicted Probability `p̂` | Log-Loss `-log(p̂)` | Interpretation |
| :---: | :---: | :--- |
| `0.99` | `0.010` | Confident and right → almost zero loss |
| `0.50` | `0.693` | Sitting on the fence → moderate loss |
| `0.01` | `4.605` | Confident and wrong → **huge loss!** |

You can see both cases side by side below:

![Log-Loss Intuition](https://raw.githubusercontent.com/Minhhoang2606/logistic-regression-gradient-descent/main/figures/02_log_loss_intuition.png)

### Why Not Just Use Mean Squared Error (MSE)?

If you used Linear Regression before, you might wonder why we don't simply measure `(y - p̂)²`. Two reasons:
1. **MSE barely punishes overconfident mistakes.** If `y = 1`, predicting `0.01` gives an MSE of `0.99² ≈ 0.98`, barely worse than predicting `0.30` (`0.49`). Log-Loss, by contrast, shoots steeply upward toward `∞` whenever the model is confidently wrong.
2. **MSE + Sigmoid creates a bumpy surface.** Combining squared error with the S-shaped Sigmoid curve produces flat, non-convex plateaus where learning stalls. Combining **Log-Loss + Sigmoid** guarantees a single smooth, **convex bowl**—meaning there is only **one** bottom to find, with no false traps.

### Writing the `if / else` Rule as One Clean Formula

Instead of writing two separate equations for `y = 1` and `y = 0`, mathematicians use a clever multiplication switch to merge them into one line for a single sample:

$$\text{Loss} = -\Big[ y \log(\hat{p}) + (1 - y)\log(1 - \hat{p}) \Big]$$

Check both cases—it really is just our `if / else` rule in disguise:
- When `y = 1`, the `(1 - y)` factor becomes `0`, wiping out the second half and leaving `-log(p̂)`.
- When `y = 0`, the `y` factor becomes `0`, wiping out the first half and leaving `-log(1 - p̂)`.

To score the whole dataset of `N` examples, we simply take the **average** across every sample:

$$J(\mathbf{w}, b) = -\frac{1}{N}\sum_{i=1}^{N}\Big[ y_i \log(\hat{p}_i) + (1 - y_i)\log(1 - \hat{p}_i) \Big]$$

This average score is called **Binary Cross-Entropy** (or **Log-Loss**).

### One Practical Python Gotcha: Avoiding `log(0) -> NaN`

In real Python code, what happens if a confident model outputs `y_proba = 1.0` for a sample whose true label is `y_true = 1`? Even though the prediction is *perfect*, NumPy evaluates `(1 - 1.0) * np.log(1 - 1.0)` = `0.0 * np.log(0.0)` = `0.0 * (-inf)`, which produces **`NaN`** in IEEE floating-point math and poisons the rest of training.

In [`src/model.py`](https://github.com/Minhhoang2606/logistic-regression-gradient-descent/blob/main/src/model.py), we prevent that cleanly by clipping probabilities just inside `(0, 1)` (to `[1e-15, 1 - 1e-15]`) before taking logarithms:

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

Now we know how to turn weights into probabilities (Section 3) and how to score how wrong those probabilities are (Section 4). Next, let's see how the model actually **adjusts its weights step by step to walk to the bottom of that Log-Loss bowl**.

---

## 5. Gradient Descent — Walking Downhill Without Getting Lost

One big question remains: **how does the model actually find the best weights `(w, b)`?**

In Linear Regression, you can solve for the best line directly using a closed-form algebra equation. In Logistic Regression, because the Sigmoid function wraps our linear score inside logarithms, **no closed-form shortcut exists**. Instead, we let the model improve **one small step at a time** using **Gradient Descent**.

### The Intuition: Walking Downhill Blindfolded

Because Log-Loss + Sigmoid forms a smooth convex bowl, imagine starting anywhere on the hillside (say, `w = 0, b = 0`) while blindfolded:
1. Feel the **slope** under your feet (that's the **gradient**).
2. Take a small step **downhill** (in the opposite direction of the slope).
3. Repeat until the ground flattens out at the bottom.

### Let's Trace One Real Step by Hand (Zero Magic!)

Suppose we have **1 raisin grain** whose standardized `MajorAxisLength` is `x = 1.5` (a relatively long grain), its true variety is **`Besni` (`y = 1`)**, and our current model guesses too low: `p̂ = 0.20`.

Look at the prediction error (`predicted - actual`):

$$\text{error} = \hat{p} - y = 0.20 - 1 = -0.80$$

That negative sign tells us our guess was **too low**. Now look at how Gradient Descent nudges `b` and `w` using a step size (learning rate) of `α = 0.1`:

**Nudge the bias `b`:**

$$b_{\text{new}} = b - \alpha \cdot \text{error} = b - 0.1 \times (-0.80) = b + 0.08$$

**Nudge the weight `w`:**

$$w_{\text{new}} = w - \alpha \cdot (\text{error} \cdot x) = w - 0.1 \times (-0.80 \times 1.5) = w + 0.12$$

Look at what just happened without memorizing any calculus:
- Because we guessed **too low** (`error < 0`), subtracting a negative number pushed both `w` and `b` **up**.
- Next time we see `x = 1.5`, `z = w · x + b` will be higher, pushing `p̂` up from `0.20` toward `1.0`!
- And if we had guessed **too high** (say `p̂ = 0.80` when `y = 0`), `error = +0.80`, so subtracting it would pull `w` and `b` **down**.

### Scaling Up to All `N` Samples and Multiple Features

To update the weights using all `N` training examples at once, we just **average** those nudges across every sample:

$$\frac{\partial J}{\partial \mathbf{w}} = \frac{1}{N}\mathbf{X}^\top(\hat{\mathbf{p}} - \mathbf{y}), \qquad \frac{\partial J}{\partial b} = \frac{1}{N}\sum_{i=1}^{N}(\hat{p}_i - y_i)$$

$$\mathbf{w} \leftarrow \mathbf{w} - \alpha \frac{\partial J}{\partial \mathbf{w}}, \qquad b \leftarrow b - \alpha \frac{\partial J}{\partial b}$$

> **Why dividing by `N` is mandatory:** Averaging the gradient keeps the step size consistent whether you train on `50` rows or `50,000` rows. A very common beginner bug is omitting `/ N`, which turns `learning_rate = 0.01` into an effective step of `7.2` on a 720-row dataset and makes training bounce wildly.

In [`src/model.py`](https://github.com/Minhhoang2606/logistic-regression-gradient-descent/blob/main/src/model.py), the core gradient step (before optional regularization) is just four lines of NumPy:

```python
y_proba = sigmoid(X @ weights + bias)
errors = y_proba - y

grad_w = (X.T @ errors) / len(y)
grad_b = float(np.mean(errors))
```

### Choosing the Learning Rate (`α`)

The learning rate `α` controls how big each downhill step is, and picking it is a balancing act:

![Gradient Descent Contour and Learning Rate Comparison](https://raw.githubusercontent.com/Minhhoang2606/logistic-regression-gradient-descent/main/figures/03_gd_contour_and_lr.png)

- **Left panel:** Starting from `(w = 0, b = 0)`, Gradient Descent takes steady steps perpendicular to the contour rings straight into the bowl's minimum (`★`).
- **Right panel:**
  - **Too small (`lr = 0.05`):** Safe, but crawls slowly and wastes epochs.
  - **Well-tuned (`lr = 0.8`):** Drops smoothly to the bottom within ~15 epochs.
  - **Too large (`lr = 24.0`):** Leaps across the valley wall and **oscillates** instead of settling.

We now understand every core building block of Logistic Regression—from Sigmoid probabilities and Log-Loss to downhill Gradient Descent steps. Next, let's put our algorithm to work on the standardized **UCI Raisin Dataset** we prepared in Section 1 and see how different batch strategies behave during training.

---

## 6. Training From Scratch — Batch vs. Mini-Batch vs. SGD & Decision Boundary

We now have our `720` standardized training raisins from Section 1 and our Gradient Descent update rule from Section 5. Before calling `.fit()`, there is one practical choice to make: **how many raisins should the model look at before taking each downhill step?**

Two quick definitions make this easy:
- **Epoch:** One complete pass through all `720` training raisins.
- **Batch size:** How many raisins the model checks to compute one average gradient and take one step.

Depending on the batch size you choose, Gradient Descent comes in three classic flavors:

| Variant | `batch_size` | Updates per Epoch (`N = 720`) | Learning Rate Used | Behavior |
| :--- | :---: | :---: | :---: | :--- |
| **Batch GD** | `None` (all `720`) | `1` | `0.25` | Exact, smooth downhill path; fewer updates per epoch |
| **Mini-Batch GD** | `32` | `23` (`22 × 32 + 16`) | `0.05` | Best of both worlds: fast vectorization + frequent updates |
| **Stochastic GD (SGD)** | `1` | `720` | `0.005` | Very noisy single-sample steps; needs a smaller learning rate |

### Shuffling & Handling Remainder Batches Cleanly

In Mini-Batch GD and SGD, we shuffle the `720` training rows at the start of every epoch so the model never learns an accidental row order. Notice also that `720` is not evenly divisible by `32` (`720 = 22 × 32 + 16`), leaving a smaller remainder batch of `16` grains at the end.

In [`src/model.py`](https://github.com/Minhhoang2606/logistic-regression-gradient-descent/blob/main/src/model.py), iterating with contiguous index slices handles any remainder batch cleanly in one pass—avoiding a common bug where a remainder slice accidentally re-processes the previous full batch or crashes when a remainder has size `1`:

```python
# Shuffle once per epoch when using mini-batches or SGD, then step through contiguous slices.
if effective_batch < n_samples:
    indices = rng.permutation(n_samples)
    X_epoch, y_epoch = X_arr[indices], y_arr[indices]
else:
    X_epoch, y_epoch = X_arr, y_arr

for start in range(0, n_samples, effective_batch):
    X_batch = X_epoch[start : start + effective_batch]
    y_batch = y_epoch[start : start + effective_batch]
    _, grad_w, grad_b = self._compute_loss_and_gradients(X_batch, y_batch, weights, bias)
    weights = weights - self.learning_rate * grad_w
    bias = bias - self.learning_rate * grad_b
```

### Comparing All Three Optimizers Fairly

A common plotting mistake is comparing Batch GD (which logs `1` point per epoch) directly against SGD (which logs `720` points per epoch) on the same `"Iterations"` axis—making Batch GD look 720× shorter. To compare them apples-to-apples, we evaluate the **full-training-set loss once at the end of every epoch** on the left, and zoom in on individual batch updates on the right:

![Batch vs. Mini-Batch vs. SGD](https://raw.githubusercontent.com/Minhhoang2606/logistic-regression-gradient-descent/main/figures/04_batch_minibatch_sgd.png)

- **Left panel (Epoch-by-Epoch):** Because Mini-Batch (`23` updates/epoch) and SGD (`720` updates/epoch) adjust weights many times per pass over the data, they plunge toward the minimum in fewer epochs than Batch GD (`1` update/epoch). Over `100` epochs, all three reach nearly identical test performance (`86.7%` accuracy).
- **Right panel (Update-by-Update Noise):** Zooming into the first `100` updates makes the noise contrast unmistakable: **Batch GD** (blue) descends smoothly with zero batch jitter because every update averages all `720` grains, **Mini-Batch** (`32` grains) shows moderate jitter, and **SGD** (`1` grain) swings sharply whenever an unusual raisin appears.

### Seeing What the Model Learned: The 2D Decision Boundary

In Section 2, a single feature (`MajorAxisLength`) gave us a 1D cutoff point (`414.5` px). When we train our from-scratch model on **two** standardized features—`MajorAxisLength` and `MinorAxisLength`—we can literally *see* what Logistic Regression learns in 2D:

![2D Decision Boundary](https://raw.githubusercontent.com/Minhhoang2606/logistic-regression-gradient-descent/main/figures/05_decision_boundary_2d.png)

Notice two key geometric facts on the `180` unseen test raisins:
- **Logistic Regression always learns a straight boundary** (the dashed black line where `w₁x₁ + w₂x₂ + b = 0`, corresponding to `P(Besni) = 0.50`).
- **Smooth probability contours radiate outward from that line:** deep blue on the left (`Kecimen`), faded white right along the uncertain border (`~0.50`), and deep red on the right (`Besni`). With just these 2 features, the model already reaches **`86.7%` test accuracy**.

When we use all **7 raisin features**, the exact same geometry simply becomes a flat boundary in 7-dimensional space. Next, let's evaluate that full 7-feature model properly beyond raw accuracy, introduce L2 regularization for those collinear size measurements we spotted in Section 1, and verify our weights against `scikit-learn`.

---

## 7. Evaluating Beyond Accuracy, L2 Regularization & Matching `scikit-learn`

Once our full 7-feature model finishes training, it is tempting to print a single `accuracy` number on the test set and stop. Accuracy (`86.7%` on our `180` unseen test raisins) is a good starting point, **but it hides three crucial questions**:
1. Are mistakes balanced between both varieties, or does the model miss mostly one class?
2. How well does the model rank `Besni` above `Kecimen` across *every* possible cutoff (not just `0.5`)?
3. When the model predicts a probability like `0.92` or `0.08`, is it genuinely well-calibrated?

### Looking Beyond Accuracy on the Test Set

In [`src/metrics.py`](https://github.com/Minhhoang2606/logistic-regression-gradient-descent/blob/main/src/metrics.py), we compute a full diagnostic suite from scratch and visualize it across three panels:

![Test Set Evaluation Diagnostics](https://raw.githubusercontent.com/Minhhoang2606/logistic-regression-gradient-descent/main/figures/06_evaluation_diagnostics.png)

- **Left panel — Confusion Matrix (`n = 180`):** Our model correctly identifies `78` `Kecimen` grains (`TN`) and `78` `Besni` grains (`TP`), with exactly `12` false positives (`FP`) and `12` false negatives (`FN`). That gives completely balanced **Accuracy (`86.7%`)**, **Precision (`86.7%`)**, **Recall / Sensitivity (`86.7%`)**, **Specificity (`86.7%`)**, and **F1-Score (`86.7%`)**.
- **Center panel — ROC Curve & AUC (`0.935`):** Instead of locking in a single `0.5` cutoff, the ROC curve sweeps the threshold from `1.0` down to `0.0`. An **AUC of `0.935`** (far above the `0.500` dashed coin-flip line) has an intuitive meaning: if you pick one random `Besni` grain and one random `Kecimen` grain, there is a **`93.5%` chance** our model assigns the `Besni` grain a higher probability.
- **Right panel — Predicted Probability Distribution (`Log-Loss = 0.3185`):** Most `Kecimen` predictions cluster cleanly near `0.0–0.2` (blue) and most `Besni` predictions pile up near `0.8–1.0` (red), with very few ambiguous points near `0.5`.

### Optional L2 Regularization: Why We Need It Here

Remember the correlation heatmap from Section 1? Three size measurements—`Area`, `ConvexArea` (`r = 1.00`), and `Perimeter` (`r = 0.98`)—move almost in lockstep. When features are nearly redundant like that, unregularized Logistic Regression can assign arbitrarily huge opposing weights (`+50` on `Area`, `-49` on `ConvexArea`) that cancel each other out, making Gradient Descent crawl along a flat valley.

That is where an optional **L2 regularization penalty** (the same idea behind Ridge regression) comes in. Notice the distinction: **Log-Loss** measures *prediction errors* on the data, whereas **regularization** adds a gentle *penalty* on large weights:

$$J_{\text{reg}}(\mathbf{w}, b) = J(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$$

- Here `λ ≥ 0` (`l2_reg` in [`src/model.py`](https://github.com/Minhhoang2606/logistic-regression-gradient-descent/blob/main/src/model.py), defaulting to `0.0` for pure Logistic Regression) controls how strongly we discourage oversized weights.
- During Gradient Descent, this simply adds `+λw` to the weight gradient—nudging overly large weights slightly back toward `0` on every step.
- **Crucial detail:** we **never** penalize the bias `b`, because `b` only shifts the baseline threshold and does not measure feature sensitivity.

In our UCI Raisin benchmark, we use a mild `λ = 10⁻³`. Because `scikit-learn` defines regularization via `C` (the *inverse* of total penalty strength), our `λ` maps directly to `scikit-learn` via:

$$C = \frac{1}{N_{\text{train}} \cdot \lambda} = \frac{1}{720 \times 0.001} \approx 1.3889$$

### Verifying Our From-Scratch Math Against `scikit-learn`

Now comes the ultimate sanity check: if our gradients, averaged updates, L2 penalty, and convergence stopping are all mathematically sound, our converged Batch GD model should arrive at the **exact same solution** as `scikit-learn`'s production `LogisticRegression` solver.

Here are the verified test-set results across all five runs (`n = 180`, from [`outputs/metrics_summary.json`](https://github.com/Minhhoang2606/logistic-regression-gradient-descent/blob/main/outputs/metrics_summary.json)):

| Model | Accuracy | F1-Score | ROC-AUC | Log-Loss |
| :--- | :---: | :---: | :---: | :---: |
| Batch GD (`100` epochs, `lr=0.25`) | `0.8667` | `0.8667` | `0.9325` | `0.3261` |
| Mini-Batch GD (`bs=32`, `100` epochs, `lr=0.05`) | `0.8667` | `0.8667` | `0.9333` | `0.3232` |
| SGD (`bs=1`, `100` epochs, `lr=0.005`) | `0.8667` | `0.8667` | `0.9347` | `0.3212` |
| **Batch GD (Converged, `4,876` epochs)** | **`0.8667`** | **`0.8667`** | **`0.9349`** | **`0.3185`** |
| **`scikit-learn` `LogisticRegression` (`C=1.3889`)** | **`0.8667`** | **`0.8667`** | **`0.9349`** | **`0.3185`** |

Every test metric matches to **four decimal places**—and comparing the learned parameters side by side confirms why:

![Learned Weights Comparison](https://raw.githubusercontent.com/Minhhoang2606/logistic-regression-gradient-descent/main/figures/07_feature_weights_and_sklearn_check.png)

- **Near-identical parameters:** Across all 7 standardized weights and the bias, the largest difference is `max |w_scratch - w_sklearn| = 2.96 × 10⁻⁴` and `|b_scratch - b_sklearn| = 4.35 × 10⁻⁶`.
- **Interpreting the weights:** Because every feature was standardized first, we can compare weights directly on the same scale: `Perimeter` (`+2.49`) is the strongest positive driver pushing predictions toward `Besni`, while `MinorAxisLength` (`-0.71`) carries a negative weight once `Perimeter` and `Area` are accounted for (meaning a raisin with a large perimeter relative to its width is even more elongated and therefore more likely `Besni`).
- **Automated proof in tests:** Our unit test suite in [`tests/test_logistic_regression.py`](https://github.com/Minhhoang2606/logistic-regression-gradient-descent/blob/main/tests/test_logistic_regression.py) also checks analytical gradients against numerical finite differences (matching to `< 1e-6`), boundary stability in `sigmoid` and `binary_cross_entropy`, remainder-batch edge cases, and `scikit-learn` equivalence automatically.

We now have a complete, verified Logistic Regression implementation from scratch. In the final section, let's wrap up with a checklist of beginner pitfalls to watch out for, a compact math cheat sheet, and ideas for what to try next.

---

## 8. Common Beginner Pitfalls, Core Math Cheat Sheet & Next Steps

If you build Logistic Regression from scratch on your own datasets, keeping these five checkpoints in mind will save you hours of debugging:

### 5 Common Beginner Pitfalls to Avoid

1. **Forgetting to divide the gradient by batch size `N`.** Without `/ N`, your effective learning rate silently scales with the number of rows—turning a safe `lr = 0.01` into an unstable jump as soon as your dataset grows.
2. **Standardizing before splitting (data leakage).** Always fit your scaler (`mean` and `std`) strictly on `X_train` and apply those statistics to `X_test`. Computing statistics on the full dataset leaks test distribution information into training.
3. **Leaving `np.exp(-z)` and `np.log(p)` unclipped.** Large negative logits overflow `exp()`, and exact `0.0` or `1.0` probabilities turn `0 * log(0)` into `NaN`. Clipping logits in `sigmoid()` and probabilities in `binary_cross_entropy()` keeps training rock-solid.
4. **Comparing Batch vs. Mini-Batch loss on inconsistent x-axes.** Batch GD updates weights once per epoch, while Mini-Batch and SGD update many times per epoch. Always evaluate full-dataset loss once per epoch when comparing convergence speed.
5. **Stopping at raw accuracy.** Accuracy depends on a single `0.5` threshold and ignores how confident or well-ranked the model's probabilities are. Always inspect the Confusion Matrix, ROC-AUC, Log-Loss, and a `scikit-learn` benchmark.

---

### Core Math Cheat Sheet

Now that every single symbol has earned its place visually, here is the entire algorithm on one card:

**1. Linear Score (Logit) & Sigmoid Mapping** — turn inputs into a probability in `(0, 1)`:

$$z = \mathbf{w}^\top \mathbf{x} + b, \qquad \hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}$$

**2. Binary Cross-Entropy (Log-Loss)** — score prediction mistakes across `N` samples:

$$J(\mathbf{w}, b) = -\frac{1}{N}\sum_{i=1}^{N}\Big[y_i \log(\hat{p}_i) + (1 - y_i)\log(1 - \hat{p}_i)\Big]$$

**3. Averaged Gradient Descent Updates** — walk downhill step by step:

$$\frac{\partial J}{\partial \mathbf{w}} = \frac{1}{N}\mathbf{X}^\top(\hat{\mathbf{p}} - \mathbf{y}), \qquad \frac{\partial J}{\partial b} = \frac{1}{N}\sum_{i=1}^{N}(\hat{p}_i - y_i)$$

$$\mathbf{w} \leftarrow \mathbf{w} - \alpha \frac{\partial J}{\partial \mathbf{w}}, \qquad b \leftarrow b - \alpha \frac{\partial J}{\partial b}$$

**4. Optional L2 Regularization Add-On** — stabilize correlated features (never penalizing `b`):

$$J_{\text{reg}}(\mathbf{w}, b) = J(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2 \quad\Longrightarrow\quad \frac{\partial J_{\text{reg}}}{\partial \mathbf{w}} = \frac{\partial J}{\partial \mathbf{w}} + \lambda\mathbf{w}, \qquad C_{\text{sklearn}} = \frac{1}{N \cdot \lambda}$$

---

### Where to Go Next

Want to experiment further with the [companion repository](https://github.com/Minhhoang2606/logistic-regression-gradient-descent)? Try three quick hands-on extensions:
- **Test regularization strength:** Compare `l2_reg = 0.0`, `1e-3`, `0.1`, and `1.0` on the Raisin dataset and watch how the redundant weights on `Area`, `ConvexArea`, and `Perimeter` shrink together.
- **Move the decision threshold:** Instead of `threshold = 0.5`, try `0.3` or `0.7` in `model.predict(X_test, threshold=...)` and observe the direct tradeoff between Recall (`Besni` caught) and Precision.
- **Level up to multi-class classification:** Replace the 2-class Sigmoid with **Softmax** and extend `binary_cross_entropy` to **Categorical Cross-Entropy** to classify 3+ categories using the exact same Gradient Descent loop.

### Dataset Citation

- [**UCI Machine Learning Repository — Raisin Dataset**](https://archive.ics.uci.edu/dataset/850/raisin): Çınar, İ., Koklu, M., & Tasdemir, Ş. (2020). *Classification of Raisin Grains Using Machine Vision and Artificial Intelligence Methods*. Gazi Journal of Engineering Sciences, 6(3), 200–209.

### Source Code

- **GitHub Repository:** [Minhhoang2606/logistic-regression-gradient-descent](https://github.com/Minhhoang2606/logistic-regression-gradient-descent) (includes the modular `src/` implementation, interactive `logistic_regression_gd.ipynb` notebook, generated figures, and unit tests).
