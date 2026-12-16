"""Unit tests verifying numerical stability, gradients, batching, and sklearn equivalence."""

import unittest
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.metrics import auc_score, classification_metrics, confusion_matrix_binary, roc_curve_scratch
from src.model import LogisticRegressionGD, binary_cross_entropy, sigmoid
from src.preprocessing import StandardScalerScratch, stratified_train_test_split


class TestLogisticRegressionGD(unittest.TestCase):
    """Test suite for from-scratch Logistic Regression and supporting utilities."""

    def test_sigmoid_extreme_values_without_warnings(self) -> None:
        """Sigmoid must stay finite in [0, 1] without overflow warnings on extreme logits."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = sigmoid(np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0]))

        self.assertEqual(len(caught), 0)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertAlmostEqual(out[2], 0.5, places=12)
        self.assertTrue(np.all((out >= 0.0) & (out <= 1.0)))

    def test_binary_cross_entropy_boundary_clipping(self) -> None:
        """Binary cross-entropy must not return NaN or inf when probabilities hit 0.0 or 1.0."""
        y_true = np.array([0, 1, 0, 1])
        y_proba = np.array([0.0, 1.0, 1.0, 0.0])
        loss = binary_cross_entropy(y_true, y_proba)
        self.assertTrue(np.isfinite(loss))
        self.assertGreater(loss, 0.0)

    def test_analytical_gradients_match_finite_differences(self) -> None:
        """Verify analytical weight and bias gradients against central finite differences."""
        rng = np.random.default_rng(123)
        X = rng.normal(size=(25, 4))
        y = rng.integers(0, 2, size=25).astype(float)
        weights = rng.normal(size=4)
        bias = 0.35

        for l2_reg in (0.0, 0.1):
            model = LogisticRegressionGD(l2_reg=l2_reg)
            _, grad_w, grad_b = model._compute_loss_and_gradients(X, y, weights, bias)

            eps = 1e-6
            num_grad_w = np.zeros_like(weights)
            for j in range(len(weights)):
                w_plus = weights.copy()
                w_minus = weights.copy()
                w_plus[j] += eps
                w_minus[j] -= eps
                loss_plus, _, _ = model._compute_loss_and_gradients(X, y, w_plus, bias)
                loss_minus, _, _ = model._compute_loss_and_gradients(X, y, w_minus, bias)
                num_grad_w[j] = (loss_plus - loss_minus) / (2.0 * eps)

            loss_b_plus, _, _ = model._compute_loss_and_gradients(X, y, weights, bias + eps)
            loss_b_minus, _, _ = model._compute_loss_and_gradients(X, y, weights, bias - eps)
            num_grad_b = (loss_b_plus - loss_b_minus) / (2.0 * eps)

            np.testing.assert_allclose(grad_w, num_grad_w, atol=1e-6)
            self.assertAlmostEqual(grad_b, num_grad_b, places=6)

    def test_minibatch_remainder_of_size_one_does_not_fail(self) -> None:
        """Mini-batch GD must handle non-divisible sizes including remainder batch size 1."""
        rng = np.random.default_rng(9)
        X = rng.normal(size=(11, 3))
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1])

        model = LogisticRegressionGD(learning_rate=0.1, epochs=15, batch_size=5, tol=None, random_state=9)
        model.fit(X, y)

        # 11 samples with batch_size=5 -> 3 updates per epoch -> 45 total step updates.
        self.assertEqual(len(model.step_loss_history_), 45)
        self.assertEqual(len(model.loss_history_), 15)
        self.assertEqual(model.predict_proba(X).shape, (11,))

    def test_convergence_matches_sklearn_logistic_regression(self) -> None:
        """Converged Batch GD must match scikit-learn weights and predictions under matched L2."""
        rng = np.random.default_rng(42)
        X = rng.normal(size=(200, 4))
        true_w = np.array([1.5, -2.0, 0.8, -0.4])
        logits = X @ true_w + 0.3
        y = (rng.uniform(size=200) < sigmoid(logits)).astype(int)

        X_train, X_test, y_train, y_test = stratified_train_test_split(X, y, test_size=0.25, random_state=42)
        scaler = StandardScalerScratch()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        l2_reg = 1e-3
        sklearn_c = 1.0 / (len(y_train) * l2_reg)

        scratch = LogisticRegressionGD(
            learning_rate=0.5, epochs=6000, batch_size=None, l2_reg=l2_reg, tol=1e-10
        ).fit(X_train_s, y_train)
        sk_model = LogisticRegression(C=sklearn_c, max_iter=6000, tol=1e-10).fit(X_train_s, y_train)

        np.testing.assert_allclose(scratch.weights_, sk_model.coef_[0], atol=1e-3)
        self.assertAlmostEqual(scratch.bias_, float(sk_model.intercept_[0]), places=3)
        np.testing.assert_array_equal(scratch.predict(X_test_s), sk_model.predict(X_test_s))

    def test_standard_scaler_zero_variance_and_train_only_stats(self) -> None:
        """StandardScalerScratch must guard constant columns and retain training statistics."""
        X_train = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
        X_test = np.array([[7.0, 5.0]])

        scaler = StandardScalerScratch()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        self.assertTrue(np.all(np.isfinite(X_train_s)))
        np.testing.assert_allclose(X_train_s[:, 1], 0.0)
        np.testing.assert_allclose(X_test_s[:, 1], 0.0)
        self.assertGreater(X_test_s[0, 0], 0.0)

    def test_seeded_reproducibility_minibatch(self) -> None:
        """Identical random_state must yield bitwise-identical mini-batch weights."""
        rng = np.random.default_rng(0)
        X = rng.normal(size=(50, 3))
        y = rng.integers(0, 2, size=50)

        m1 = LogisticRegressionGD(learning_rate=0.05, epochs=20, batch_size=8, random_state=77).fit(X, y)
        m2 = LogisticRegressionGD(learning_rate=0.05, epochs=20, batch_size=8, random_state=77).fit(X, y)

        np.testing.assert_array_equal(m1.weights_, m2.weights_)
        self.assertEqual(m1.bias_, m2.bias_)

    def test_metrics_edge_cases(self) -> None:
        """Verify confusion matrix, ROC-AUC, and zero-division safety in metrics."""
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.1, 0.4, 0.6, 0.9])
        metrics = classification_metrics(y_true, y_proba)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["confusion_matrix"], [[2, 0], [0, 2]])

        # All negative predictions must not divide by zero in precision/F1.
        all_zero_metrics = classification_metrics(y_true, np.array([0.1, 0.2, 0.3, 0.4]))
        self.assertEqual(all_zero_metrics["precision"], 0.0)
        self.assertEqual(all_zero_metrics["f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
