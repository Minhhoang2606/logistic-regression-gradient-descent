"""End-to-end training, evaluation, visualization, and scikit-learn benchmark runner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.metrics import classification_metrics
from src.model import LogisticRegressionGD
from src.preprocessing import (
    StandardScalerScratch,
    load_raisin_dataset,
    stratified_train_test_split,
)
from src.visualizations import (
    plot_batch_minibatch_sgd,
    plot_decision_boundary_2d,
    plot_evaluation_diagnostics,
    plot_feature_weights_and_sklearn_check,
    plot_gd_contour_and_lr,
    plot_log_loss_intuition,
    plot_raisin_eda,
    plot_why_sigmoid,
)


def run_pipeline(
    data_path: str | Path = "data/Raisin_Dataset.xlsx",
    figures_dir: str | Path = "figures",
    outputs_dir: str | Path = "outputs",
) -> dict:
    """Execute data splitting, scaling, model training, benchmarking, and plotting."""
    X, y, feature_names, class_names = load_raisin_dataset(data_path)
    X_train_raw, X_test_raw, y_train, y_test = stratified_train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Fit feature scaler strictly on the training set to avoid train/test leakage.
    scaler = StandardScalerScratch()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    # Use mild L2 regularization (lambda = 1e-3) to stabilize collinear morphological features
    # and match scikit-learn's inverse penalty C = 1 / (N * lambda).
    l2_reg = 1e-3
    n_train = len(y_train)
    sklearn_c = 1.0 / (n_train * l2_reg)

    # Train three optimization variants for comparison over 100 epochs (tol=None for curves),
    # plus a fully converged Batch GD model for final evaluation and sklearn equivalence.
    batch_curve_model = LogisticRegressionGD(
        learning_rate=0.25, epochs=100, batch_size=None, l2_reg=l2_reg, tol=None, random_state=42
    ).fit(X_train, y_train)

    minibatch_model = LogisticRegressionGD(
        learning_rate=0.05, epochs=100, batch_size=32, l2_reg=l2_reg, tol=None, random_state=42
    ).fit(X_train, y_train)

    sgd_model = LogisticRegressionGD(
        learning_rate=0.005, epochs=100, batch_size=1, l2_reg=l2_reg, tol=None, random_state=42
    ).fit(X_train, y_train)

    converged_batch_model = LogisticRegressionGD(
        learning_rate=1.5, epochs=25000, batch_size=None, l2_reg=l2_reg, tol=1e-13, random_state=42
    ).fit(X_train, y_train)

    sklearn_model = LogisticRegression(C=sklearn_c, max_iter=5000, tol=1e-12)
    sklearn_model.fit(X_train, y_train)

    # Evaluate all models on the held-out test set.
    results = {
        "dataset": {
            "total_samples": int(len(y)),
            "train_samples": int(len(y_train)),
            "test_samples": int(len(y_test)),
            "features": feature_names,
            "class_names": class_names,
            "l2_reg": l2_reg,
            "sklearn_C": sklearn_c,
        },
        "models": {
            "Batch GD (100 epochs)": classification_metrics(
                y_test, batch_curve_model.predict_proba(X_test)
            ),
            "Mini-Batch GD (bs=32, 100 epochs)": classification_metrics(
                y_test, minibatch_model.predict_proba(X_test)
            ),
            "SGD (bs=1, 100 epochs)": classification_metrics(
                y_test, sgd_model.predict_proba(X_test)
            ),
            "Batch GD (Converged)": classification_metrics(
                y_test, converged_batch_model.predict_proba(X_test)
            ),
            "scikit-learn LogisticRegression": classification_metrics(
                y_test, sklearn_model.predict_proba(X_test)[:, 1]
            ),
        },
        "weight_comparison": {
            "scratch_weights": converged_batch_model.weights_.tolist(),
            "scratch_bias": float(converged_batch_model.bias_),
            "sklearn_weights": sklearn_model.coef_[0].tolist(),
            "sklearn_bias": float(sklearn_model.intercept_[0]),
            "max_abs_weight_diff": float(
                np.max(np.abs(converged_batch_model.weights_ - sklearn_model.coef_[0]))
            ),
            "abs_bias_diff": float(
                abs(converged_batch_model.bias_ - float(sklearn_model.intercept_[0]))
            ),
            "converged_epochs": converged_batch_model.n_iter_,
        },
    }

    # Generate all beginner-friendly conceptual and diagnostic plots.
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_why_sigmoid(fig_dir / "01_why_sigmoid.png")
    plot_log_loss_intuition(fig_dir / "02_log_loss_intuition.png")
    plot_gd_contour_and_lr(fig_dir / "03_gd_contour_and_lr.png")
    plot_raisin_eda(X, y, feature_names, class_names, fig_dir / "03b_raisin_eda.png")
    plot_batch_minibatch_sgd(
        {
            "Batch GD": batch_curve_model,
            "Mini-Batch GD (bs=32)": minibatch_model,
            "SGD (bs=1)": sgd_model,
        },
        fig_dir / "04_batch_minibatch_sgd.png",
    )
    plot_decision_boundary_2d(
        X_train,
        y_train,
        X_test,
        y_test,
        feature_names,
        class_names,
        feature_pair=(1, 2),
        save_path=fig_dir / "05_decision_boundary_2d.png",
    )
    plot_evaluation_diagnostics(
        y_test,
        converged_batch_model.predict_proba(X_test),
        class_names,
        fig_dir / "06_evaluation_diagnostics.png",
    )
    plot_feature_weights_and_sklearn_check(
        feature_names,
        converged_batch_model.weights_,
        converged_batch_model.bias_,
        sklearn_model.coef_[0],
        float(sklearn_model.intercept_[0]),
        fig_dir / "07_feature_weights_and_sklearn_check.png",
    )

    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    summary = run_pipeline()
    print("=== Test Set Results (UCI Raisin Dataset, n=180) ===")
    header = f"{'Model':<35} {'Acc':>7} {'F1':>7} {'AUC':>7} {'LogLoss':>9}"
    print(header)
    print("-" * len(header))
    for name, m in summary["models"].items():
        print(
            f"{name:<35} {m['accuracy']:>7.4f} {m['f1']:>7.4f} "
            f"{m['roc_auc']:>7.4f} {m['log_loss']:>9.4f}"
        )
    wc = summary["weight_comparison"]
    print(
        f"\nConverged in {wc['converged_epochs']} epochs | "
        f"Max |w_scratch - w_sklearn| = {wc['max_abs_weight_diff']:.2e} | "
        f"|b_scratch - b_sklearn| = {wc['abs_bias_diff']:.2e}"
    )
