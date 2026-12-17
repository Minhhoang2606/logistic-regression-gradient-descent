"""Beginner-friendly explanatory and diagnostic visualizations for Logistic Regression."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.metrics import auc_score, confusion_matrix_binary, roc_curve_scratch
from src.model import LogisticRegressionGD, binary_cross_entropy, sigmoid
from src.preprocessing import load_raisin_dataset


def set_plot_style() -> None:
    """Configure a clean, readable matplotlib/seaborn visual theme."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#dddddd",
        }
    )


def _save_or_close(fig: plt.Figure, save_path: str | Path | None, show: bool) -> None:
    """Save figure to disk if requested and clean up matplotlib state."""
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_why_sigmoid(
    save_path: str | Path | None = "figures/01_why_sigmoid.png",
    show: bool = False,
    data_path: str | Path = "data/Raisin_Dataset.xlsx",
) -> None:
    """Illustrate why Linear Regression fails for binary classification using real Raisin data."""
    set_plot_style()

    # Use MajorAxisLength across all 900 real raisins (0 = Kecimen, 1 = Besni).
    X, y, feature_names, class_names = load_raisin_dataset(data_path)
    x = X[:, 1]
    y_float = y.astype(float)

    # Fit ordinary least squares line directly on raw MajorAxisLength.
    slope, intercept = np.polyfit(x, y_float, 1)
    x_grid = np.linspace(200.0, 1020.0, 400)
    ols_grid = slope * x_grid + intercept

    # Fit 1D Logistic Regression on standardized MajorAxisLength, then map back to pixels.
    x_mean, x_std = x.mean(), x.std()
    X_std = ((x - x_mean) / x_std).reshape(-1, 1)
    clf = LogisticRegressionGD(learning_rate=0.5, epochs=2000, tol=1e-9).fit(X_std, y_float)
    sig_grid = clf.predict_proba(((x_grid - x_mean) / x_std).reshape(-1, 1))

    # Compute 50% decision boundaries and exact OLS failure counts on the real dataset.
    sig_cut = float(x_mean - (clf.bias_ / clf.weights_[0]) * x_std)
    ols_cut = float((0.5 - intercept) / slope)
    ols_pts = slope * x + intercept
    sig_pts = clf.predict_proba(X_std)
    n_under0 = int(np.sum(ols_pts < 0.0))
    n_over1 = int(np.sum(ols_pts > 1.0))
    disagree_mask = (ols_pts < 0.5) & (sig_pts >= 0.5) & (y == 1)
    n_disagree = int(np.sum(disagree_mask))

    # Add slight seeded vertical jitter so dense overlapping points remain legible.
    rng = np.random.default_rng(42)
    y_jitter = y_float + rng.uniform(-0.025, 0.025, size=len(y))

    fig, ax = plt.subplots(figsize=(10.0, 5.4))
    ax.scatter(
        x[y == 0],
        y_jitter[y == 0],
        color="#d95f02",
        s=22,
        alpha=0.35,
        zorder=3,
        label=f"{class_names[0]} (y = 0)",
        edgecolors="none",
    )
    ax.scatter(
        x[y == 1],
        y_jitter[y == 1],
        color="#1b9e77",
        s=22,
        alpha=0.35,
        zorder=3,
        label=f"{class_names[1]} (y = 1)",
        edgecolors="none",
    )
    ax.scatter(
        x[disagree_mask],
        y_jitter[disagree_mask],
        color="#e41a1c",
        s=36,
        alpha=0.95,
        zorder=5,
        label=f"OLS wrong, Logistic right (n={n_disagree})",
        edgecolors="white",
        linewidths=0.6,
    )

    ax.plot(x_grid, ols_grid, "--", color="#7570b3", lw=2.3, zorder=4, label="Linear Regression (OLS)")
    ax.plot(x_grid, sig_grid, color="#1f78b4", lw=2.8, zorder=4, label="Logistic Regression (Sigmoid)")

    ax.axhline(0.5, color="#555555", linestyle=":", lw=1.3, label="Decision Threshold (p = 0.5)")
    ax.axvline(sig_cut, color="#1f78b4", linestyle=":", lw=1.5, alpha=0.9)
    ax.axvline(ols_cut, color="#7570b3", linestyle=":", lw=1.5, alpha=0.9)
    ax.axvspan(sig_cut, ols_cut, color="#e41a1c", alpha=0.14)
    ax.axhspan(-0.30, 0.0, color="#fde0dd", alpha=0.35)
    ax.axhspan(1.0, 1.45, color="#fde0dd", alpha=0.35)

    # Annotate invalid OLS probability regions, shifted cutoffs, and misclassified Besni grains.
    x_over = float((1.18 - intercept) / slope)
    ax.annotate(
        f"{n_over1} raisins predicted p > 1\n(invalid probabilities)",
        xy=(x_over, 1.18),
        xytext=(500.0, 1.21),
        arrowprops={"arrowstyle": "->", "color": "#7570b3", "lw": 1.3},
        fontsize=8.8,
        color="#4a4480",
        fontweight="bold",
    )
    x_under = float((-0.11 - intercept) / slope)
    ax.annotate(
        f"{n_under0} raisins predicted p < 0",
        xy=(x_under, -0.11),
        xytext=(315.0, -0.17),
        arrowprops={"arrowstyle": "->", "color": "#7570b3", "lw": 1.3},
        fontsize=8.8,
        color="#4a4480",
        fontweight="bold",
    )
    ax.annotate(
        f"{n_disagree} Besni grains missed by OLS\n(correct in Logistic Regression)",
        xy=(423.0, 1.01),
        xytext=(215.0, 0.80),
        arrowprops={"arrowstyle": "->", "color": "#e41a1c", "lw": 1.4},
        fontsize=8.8,
        color="#b2182b",
        fontweight="bold",
    )
    ax.annotate(
        f"Sigmoid cutoff: {sig_cut:.1f} px",
        xy=(sig_cut, 0.5),
        xytext=(215.0, 0.58),
        arrowprops={"arrowstyle": "->", "color": "#1f78b4", "lw": 1.2},
        fontsize=8.5,
        color="#1f78b4",
        fontweight="bold",
    )
    ax.annotate(
        f"OLS cutoff shifted: {ols_cut:.1f} px",
        xy=(ols_cut, 0.5),
        xytext=(515.0, 0.36),
        arrowprops={"arrowstyle": "->", "color": "#7570b3", "lw": 1.2},
        fontsize=8.5,
        color="#4a4480",
        fontweight="bold",
    )

    ax.set_title(
        "Why Use Sigmoid Instead of a Straight Line?\n"
        f"(UCI Raisin Dataset, n = 900 | Feature: {feature_names[1]})"
    )
    ax.set_xlabel(f"{feature_names[1]} (pixels)")
    ax.set_ylabel("Predicted Probability / Variety")
    ax.set_ylim(-0.24, 1.38)
    ax.set_xlim(200.0, 1020.0)
    ax.legend(loc="lower right", fontsize=8.3)
    fig.tight_layout()
    _save_or_close(fig, save_path, show)


def plot_log_loss_intuition(
    save_path: str | Path | None = "figures/02_log_loss_intuition.png",
    show: bool = False,
) -> None:
    """Visualize how Binary Cross-Entropy penalizes confident wrong predictions."""
    set_plot_style()
    p = np.linspace(0.005, 0.995, 400)
    loss_y1 = -np.log(p)
    loss_y0 = -np.log(1.0 - p)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)

    # Panel 1: True class is y = 1.
    axes[0].plot(p, loss_y1, color="#1b9e77", lw=2.8)
    axes[0].set_title("When True Label is y = 1\nLoss = -log(p)")
    axes[0].set_xlabel("Predicted Probability p = P(y = 1)")
    axes[0].set_ylabel("Log-Loss")
    axes[0].annotate(
        "Confident & Wrong\n(p -> 0): Loss explodes!",
        xy=(0.03, -np.log(0.03)),
        xytext=(0.22, 4.1),
        arrowprops={"arrowstyle": "->", "color": "#b2182b", "lw": 1.4},
        fontsize=9,
        color="#b2182b",
        fontweight="bold",
    )
    axes[0].annotate(
        "Confident & Right\n(p -> 1): Loss ~ 0",
        xy=(0.95, -np.log(0.95)),
        xytext=(0.48, 1.1),
        arrowprops={"arrowstyle": "->", "color": "#1b9e77", "lw": 1.4},
        fontsize=9,
        color="#11664c",
        fontweight="bold",
    )

    # Panel 2: True class is y = 0.
    axes[1].plot(p, loss_y0, color="#d95f02", lw=2.8)
    axes[1].set_title("When True Label is y = 0\nLoss = -log(1 - p)")
    axes[1].set_xlabel("Predicted Probability p = P(y = 1)")
    axes[1].annotate(
        "Confident & Right\n(p -> 0): Loss ~ 0",
        xy=(0.05, -np.log(0.95)),
        xytext=(0.12, 1.1),
        arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 1.4},
        fontsize=9,
        color="#9c4300",
        fontweight="bold",
    )
    axes[1].annotate(
        "Confident & Wrong\n(p -> 1): Loss explodes!",
        xy=(0.97, -np.log(0.03)),
        xytext=(0.35, 4.1),
        arrowprops={"arrowstyle": "->", "color": "#b2182b", "lw": 1.4},
        fontsize=9,
        color="#b2182b",
        fontweight="bold",
    )

    fig.suptitle("How Binary Cross-Entropy (Log-Loss) Scores Predictions", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save_or_close(fig, save_path, show)


def plot_gd_contour_and_lr(
    save_path: str | Path | None = "figures/03_gd_contour_and_lr.png",
    show: bool = False,
) -> None:
    """Show Gradient Descent walking downhill on a convex contour and the effect of learning rate."""
    set_plot_style()

    # Slightly overlapping 1D synthetic problem with mild L2 gives a clean closed bowl minimum.
    rng = np.random.default_rng(7)
    x_neg = rng.normal(-0.85, 0.85, size=50)
    x_pos = rng.normal(0.85, 0.85, size=50)
    X_1d = np.concatenate([x_neg, x_pos]).reshape(-1, 1)
    y_1d = np.concatenate([np.zeros(50), np.ones(50)])
    l2_demo = 0.02

    # Build a 2D regularized log-loss surface over (weight w1, bias b).
    w_vals = np.linspace(-0.5, 4.0, 120)
    b_vals = np.linspace(-2.0, 2.0, 120)
    W, B = np.meshgrid(w_vals, b_vals)
    Z = np.zeros_like(W)
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            probs = sigmoid(X_1d[:, 0] * W[i, j] + B[i, j])
            Z[i, j] = binary_cross_entropy(y_1d, probs) + 0.5 * l2_demo * (W[i, j] ** 2)

    # Track trajectory for a well-behaved learning rate.
    traj_model = LogisticRegressionGD(learning_rate=1.0, epochs=25, l2_reg=l2_demo, tol=None).fit(X_1d, y_1d)
    w_hist = np.array([w[0] for w in traj_model.weight_history_])
    b_hist = np.array(traj_model.bias_history_)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left panel: Contour + step arrows covering the entire grid cleanly.
    levels = np.linspace(Z.min(), float(np.percentile(Z, 98)), 20)
    cf = axes[0].contourf(W, B, Z, levels=levels, cmap="Blues_r", alpha=0.85, extend="both")
    axes[0].contour(W, B, Z, levels=levels, colors="white", linewidths=0.5, alpha=0.6)
    fig.colorbar(cf, ax=axes[0], label="Regularized Log-Loss")

    axes[0].plot(w_hist, b_hist, "o-", color="#ff7f00", markersize=4, lw=1.8, label="GD Path (lr = 1.0)")
    axes[0].scatter(w_hist[0], b_hist[0], color="#e41a1c", s=80, zorder=5, label="Start (w=0, b=0)")
    axes[0].scatter(w_hist[-1], b_hist[-1], color="#4daf4a", marker="*", s=180, zorder=6, label="Converged")
    axes[0].set_title("Gradient Descent Marching Downhill\n(Convex Log-Loss Surface)")
    axes[0].set_xlabel("Weight ($w_1$)")
    axes[0].set_ylabel("Bias ($b$)")
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Right panel: Learning rate comparison (too small, well-tuned, too large / oscillating).
    lr_configs = [
        (0.05, "Too Small (lr = 0.05) — Slow", "#377eb8", "-"),
        (0.8, "Well-Tuned (lr = 0.8) — Smooth", "#1b9e77", "-"),
        (24.0, "Too Large (lr = 24.0) — Oscillates", "#e41a1c", "--"),
    ]
    for lr, label, color, ls in lr_configs:
        m = LogisticRegressionGD(learning_rate=lr, epochs=30, l2_reg=l2_demo, tol=None).fit(X_1d, y_1d)
        axes[1].plot(range(1, len(m.loss_history_) + 1), m.loss_history_, label=label, color=color, ls=ls, lw=2.2)

    axes[1].set_title("Effect of Learning Rate on Convergence")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Training Log-Loss")
    axes[1].legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    _save_or_close(fig, save_path, show)


def plot_batch_minibatch_sgd(
    models: dict[str, LogisticRegressionGD],
    save_path: str | Path | None = "figures/04_batch_minibatch_sgd.png",
    show: bool = False,
) -> None:
    """Compare Full-Batch GD, Mini-Batch GD, and SGD on epoch-level and step-level loss."""
    set_plot_style()
    palette = {
        "Batch GD": "#1f78b4",
        "Mini-Batch GD (bs=32)": "#1b9e77",
        "SGD (bs=1)": "#d95f02",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # Left panel: Full training set loss measured once per epoch (fair comparison).
    for name, model in models.items():
        epochs = np.arange(1, len(model.loss_history_) + 1)
        axes[0].plot(epochs, model.loss_history_, label=name, color=palette.get(name), lw=2.2)

    axes[0].set_title("Full-Dataset Loss per Epoch\n(Consistent X-Axis Across Optimizers)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training Log-Loss")
    axes[0].legend(fontsize=9)

    # Right panel: Per-update step loss across all three optimizers over the first 100 updates.
    step_styles = {
        "Batch GD": {"lw": 2.2, "alpha": 0.95, "zorder": 4},
        "Mini-Batch GD (bs=32)": {"lw": 1.5, "alpha": 0.85, "zorder": 3},
        "SGD (bs=1)": {"lw": 1.3, "alpha": 0.45, "zorder": 2},
    }
    for name in ("Batch GD", "Mini-Batch GD (bs=32)", "SGD (bs=1)"):
        if name in models:
            steps = models[name].step_loss_history_[:100]
            style = step_styles[name]
            axes[1].plot(
                range(1, len(steps) + 1),
                steps,
                label=name,
                color=palette[name],
                **style,
            )

    axes[1].set_title("Batch-Level Loss Noise (First 100 Updates)\nSmaller Batches = Noisier Gradient Steps")
    axes[1].set_xlabel("Parameter Update Step")
    axes[1].set_ylabel("Current Batch Log-Loss")
    axes[1].legend(fontsize=9)

    fig.tight_layout()
    _save_or_close(fig, save_path, show)


def plot_decision_boundary_2d(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    class_names: dict[int, str],
    feature_pair: tuple[int, int] = (1, 2),
    save_path: str | Path | None = "figures/05_decision_boundary_2d.png",
    show: bool = False,
) -> None:
    """Plot a 2D logistic probability heatmap and linear decision boundary on two Raisin features."""
    set_plot_style()
    idx_a, idx_b = feature_pair

    clf_2d = LogisticRegressionGD(learning_rate=0.2, epochs=600, l2_reg=1e-3, tol=1e-7)
    clf_2d.fit(X_train_scaled[:, [idx_a, idx_b]], y_train)

    X_test_2d = X_test_scaled[:, [idx_a, idx_b]]
    x_min, x_max = X_test_2d[:, 0].min() - 0.6, X_test_2d[:, 0].max() + 0.6
    y_min, y_max = X_test_2d[:, 1].min() - 0.6, X_test_2d[:, 1].max() + 0.6

    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
    grid_probs = clf_2d.predict_proba(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    contour = ax.contourf(xx, yy, grid_probs, levels=np.linspace(0, 1, 21), cmap="RdBu_r", alpha=0.75)
    fig.colorbar(contour, ax=ax, label=f"Predicted P({class_names[1]})")

    # Draw the exact p = 0.5 linear decision boundary where w1*x1 + w2*x2 + b = 0.
    ax.contour(xx, yy, grid_probs, levels=[0.5], colors=["#111111"], linestyles="--", linewidths=2.2)

    colors = {0: "#2166ac", 1: "#b2182b"}
    for cls_id in (0, 1):
        mask = y_test == cls_id
        ax.scatter(
            X_test_2d[mask, 0],
            X_test_2d[mask, 1],
            c=colors[cls_id],
            label=f"{class_names[cls_id]} (y={cls_id})",
            s=45,
            edgecolors="white",
            linewidth=0.7,
            alpha=0.92,
        )

    test_acc = float(np.mean(clf_2d.predict(X_test_2d) == y_test))
    ax.set_title(
        f"2D Logistic Decision Boundary (Test Accuracy with 2 Features: {test_acc:.1%})\n"
        "Dashed Line = 50% Probability Boundary (z = w·x + b = 0)"
    )
    ax.set_xlabel(f"{feature_names[idx_a]} (Standardized)")
    ax.set_ylabel(f"{feature_names[idx_b]} (Standardized)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save_or_close(fig, save_path, show)


def plot_evaluation_diagnostics(
    y_test: np.ndarray,
    y_test_proba: np.ndarray,
    class_names: dict[int, str],
    save_path: str | Path | None = "figures/06_evaluation_diagnostics.png",
    show: bool = False,
) -> None:
    """Create a 3-panel test evaluation dashboard: Confusion Matrix, ROC Curve, and Probabilities."""
    set_plot_style()
    y_pred = (y_test_proba >= 0.5).astype(int)
    cm = confusion_matrix_binary(y_test, y_pred)
    fpr, tpr, _ = roc_curve_scratch(y_test, y_test_proba)
    roc_auc = auc_score(fpr, tpr)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # Panel 1: Confusion Matrix with raw counts and row percentages.
    total = cm.sum()
    quad_names = [["TN", "FP"], ["FN", "TP"]]
    annot = np.empty_like(cm, dtype=object)
    for r in range(2):
        for c in range(2):
            annot[r, c] = f"{quad_names[r][c]}: {cm[r, c]}\n({cm[r, c] / total:.1%})"

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=[class_names[0], class_names[1]],
        yticklabels=[class_names[0], class_names[1]],
        ax=axes[0],
        annot_kws={"size": 10.5, "weight": "bold"},
    )
    axes[0].set_title("Test Confusion Matrix")
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("True Class")

    # Panel 2: ROC Curve.
    axes[1].plot(fpr, tpr, color="#1f78b4", lw=2.5, label=f"Logistic GD (AUC = {roc_auc:.3f})")
    axes[1].plot([0, 1], [0, 1], "--", color="#888888", lw=1.4, label="Random Guess (AUC = 0.500)")
    axes[1].set_title("ROC Curve (All Thresholds)")
    axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].legend(loc="lower right", fontsize=9)

    # Panel 3: Probability separation histogram by true class.
    bins = np.linspace(0, 1, 21)
    axes[2].hist(
        y_test_proba[y_test == 0],
        bins=bins,
        alpha=0.65,
        color="#2166ac",
        label=f"True {class_names[0]} (0)",
        edgecolor="white",
    )
    axes[2].hist(
        y_test_proba[y_test == 1],
        bins=bins,
        alpha=0.65,
        color="#b2182b",
        label=f"True {class_names[1]} (1)",
        edgecolor="white",
    )
    axes[2].axvline(0.5, color="#111111", linestyle="--", lw=2.0, label="Threshold = 0.5")
    axes[2].set_title("Predicted Probability Distribution")
    axes[2].set_xlabel(f"Predicted P({class_names[1]})")
    axes[2].set_ylabel("Test Sample Count")
    axes[2].legend(loc="upper center", fontsize=8.5)

    fig.suptitle("Test Set Evaluation Diagnostics (UCI Raisin Dataset, n = 180)", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save_or_close(fig, save_path, show)


def plot_feature_weights_and_sklearn_check(
    feature_names: list[str],
    scratch_weights: np.ndarray,
    scratch_bias: float,
    sklearn_weights: np.ndarray,
    sklearn_bias: float,
    save_path: str | Path | None = "figures/07_feature_weights_and_sklearn_check.png",
    show: bool = False,
) -> None:
    """Compare learned standardized coefficients against scikit-learn to verify correctness."""
    set_plot_style()
    labels = feature_names + ["Bias (Intercept)"]
    w_scratch = np.append(scratch_weights, scratch_bias)
    w_sklearn = np.append(sklearn_weights, sklearn_bias)

    y_pos = np.arange(len(labels))
    height = 0.36
    max_diff = float(np.max(np.abs(w_scratch - w_sklearn)))

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.barh(y_pos + height / 2, w_scratch, height=height, color="#1b9e77", label="From-Scratch Gradient Descent")
    ax.barh(y_pos - height / 2, w_sklearn, height=height, color="#7570b3", label="scikit-learn LogisticRegression")
    ax.axvline(0.0, color="#444444", lw=1.0)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized Weight Value (Positive -> Higher P(Besni))")
    ax.set_title(
        f"Learned Model Weights: From-Scratch vs. scikit-learn\n"
        f"(Matched L2 Regularization | Max Absolute Difference = {max_diff:.2e})"
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save_or_close(fig, save_path, show)


def plot_raisin_eda(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    class_names: dict[int, str],
    save_path: str | Path | None = "figures/03b_raisin_eda.png",
    show: bool = False,
) -> None:
    """Visualize class-wise feature distributions and feature correlations for EDA."""
    set_plot_style()

    # Standardize only for visual comparison on one axis (raw scales span 0.7 to 88,000).
    X_arr = np.asarray(X, dtype=float)
    X_vis = (X_arr - X_arr.mean(axis=0)) / X_arr.std(axis=0)
    df_vis = pd.DataFrame(X_vis, columns=feature_names)
    df_vis["Class"] = [class_names[int(label)] for label in y]
    melted = df_vis.melt(id_vars="Class", var_name="Feature", value_name="Standardized Value")

    corr = np.corrcoef(X_arr, rowvar=False)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left panel: Grouped horizontal boxplots comparing Kecimen vs. Besni feature distributions.
    sns.boxplot(
        data=melted,
        y="Feature",
        x="Standardized Value",
        hue="Class",
        palette={class_names[0]: "#2166ac", class_names[1]: "#b2182b"},
        showfliers=False,
        width=0.62,
        ax=axes[0],
    )
    axes[0].axvline(0.0, color="#666666", linestyle=":", lw=1.1)
    axes[0].set_title("Feature Separation by Raisin Variety\n(Standardized for Scale Comparison; Outliers Hidden)")
    axes[0].set_xlabel("Standard Deviations from Dataset Mean")
    axes[0].set_ylabel("")
    axes[0].legend(title="Variety", loc="lower right", fontsize=9)

    # Right panel: Correlation heatmap highlighting collinear geometric measurements.
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        xticklabels=feature_names,
        yticklabels=feature_names,
        square=True,
        cbar_kws={"shrink": 0.82, "label": "Pearson r"},
        annot_kws={"size": 8.5},
        ax=axes[1],
    )
    axes[1].set_title("Feature Correlation Matrix\n(Strong Collinearity Among Size Features)")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].tick_params(axis="y", rotation=0)

    fig.suptitle(
        "Exploratory Data Analysis — UCI Raisin Dataset (n = 900: 450 Kecimen, 450 Besni)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    _save_or_close(fig, save_path, show)
