"""Numerically stable Logistic Regression implemented from scratch with Gradient Descent."""

from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    """Compute the logistic sigmoid function safely without floating-point overflow.

    Parameters
    ----------
    z : array-like or float
        Linear scores (logits) of any shape.

    Returns
    -------
    np.ndarray or float
        Probabilities strictly mapped into (0, 1) (up to float64 precision).
    """
    # Clip extreme logits to avoid exp() overflow warnings in float64 arithmetic.
    z_arr = np.asarray(z, dtype=float)
    z_clipped = np.clip(z_arr, -500.0, 500.0)
    result = 1.0 / (1.0 + np.exp(-z_clipped))
    return float(result) if np.isscalar(z) else result


def binary_cross_entropy(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    eps: float = 1e-15,
) -> float:
    """Compute mean binary cross-entropy (log-loss) with probability clipping.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Binary ground-truth labels in {0, 1}.
    y_proba : array-like of shape (n_samples,)
        Predicted probabilities for class 1.
    eps : float, default=1e-15
        Small boundary margin to prevent log(0) -> -inf / NaN.

    Returns
    -------
    float
        Mean binary cross-entropy across all samples.
    """
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(y_proba, dtype=float), eps, 1.0 - eps)
    return float(-np.mean(y_arr * np.log(p_arr) + (1.0 - y_arr) * np.log(1.0 - p_arr)))


class LogisticRegressionGD:
    """Binary Logistic Regression trained via Batch, Mini-Batch, or Stochastic Gradient Descent.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Step size controlling how far weights move opposite the gradient each update.
    epochs : int, default=500
        Maximum number of full passes over the training dataset.
    batch_size : int or None, default=None
        Number of samples per gradient update.
        - None: Full-batch Gradient Descent (uses all training samples per step).
        - 1 < batch_size < n_samples: Mini-batch Gradient Descent.
        - 1: Stochastic Gradient Descent (SGD).
    l2_reg : float, default=0.0
        L2 regularization strength (lambda). Penalizes large weights (excluding bias)
        using 0.5 * l2_reg * ||w||^2. Matches scikit-learn C = 1 / (N * l2_reg).
    tol : float or None, default=1e-6
        Early-stopping tolerance. Training stops when the full-set gradient norm falls
        below tol, or (in full-batch mode) when consecutive epoch loss changes by < tol.
        Pass None to always run the full number of epochs.
    random_state : int or None, default=42
        Random seed used for reproducible mini-batch shuffling.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        epochs: int = 500,
        batch_size: int | None = None,
        l2_reg: float = 0.0,
        tol: float | None = 1e-6,
        random_state: int | None = 42,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if epochs <= 0:
            raise ValueError("epochs must be a positive integer.")
        if batch_size is not None and batch_size <= 0:
            raise ValueError("batch_size must be a positive integer or None.")
        if l2_reg < 0:
            raise ValueError("l2_reg must be non-negative.")

        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.batch_size = batch_size
        self.l2_reg = float(l2_reg)
        self.tol = tol
        self.random_state = random_state

        # Fitted parameters and optimization diagnostics populated during fit().
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.loss_history_: list[float] = []
        self.step_loss_history_: list[float] = []
        self.grad_norm_history_: list[float] = []
        self.weight_history_: list[np.ndarray] = []
        self.bias_history_: list[float] = []
        self.n_iter_: int = 0

    def _compute_loss_and_gradients(
        self,
        X: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        bias: float,
    ) -> tuple[float, np.ndarray, float]:
        """Evaluate regularized log-loss and averaged gradients for a batch of samples."""
        n_samples = X.shape[0]
        y_proba = sigmoid(X @ weights + bias)
        errors = y_proba - y

        # Average gradients over the batch so learning_rate stays scale-invariant.
        # L2 regularization is applied only to feature weights, never to the bias term.
        grad_w = (X.T @ errors) / n_samples + self.l2_reg * weights
        grad_b = float(np.mean(errors))

        bce = binary_cross_entropy(y, y_proba)
        reg_term = 0.5 * self.l2_reg * float(np.dot(weights, weights))
        return bce + reg_term, grad_w, grad_b

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegressionGD:
        """Fit logistic regression weights and bias on training features and binary labels."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)

        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix X, got shape {X_arr.shape}.")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")
        if not np.all(np.isin(y_arr, [0.0, 1.0])):
            raise ValueError("y must contain only binary labels 0 and 1.")

        n_samples, n_features = X_arr.shape
        effective_batch = n_samples if self.batch_size is None else min(self.batch_size, n_samples)
        rng = np.random.default_rng(self.random_state)

        # Initialize parameters at zero (convex objective guarantees a unique global minimum).
        weights = np.zeros(n_features, dtype=float)
        bias = 0.0

        self.loss_history_ = []
        self.step_loss_history_ = []
        self.grad_norm_history_ = []
        self.weight_history_ = [weights.copy()]
        self.bias_history_ = [bias]
        self.n_iter_ = 0

        prev_loss: float | None = None

        for epoch in range(self.epochs):
            if effective_batch < n_samples:
                indices = rng.permutation(n_samples)
                X_epoch = X_arr[indices]
                y_epoch = y_arr[indices]
            else:
                X_epoch = X_arr
                y_epoch = y_arr

            # Iterate in contiguous slices so remainder batches are handled cleanly once.
            for start in range(0, n_samples, effective_batch):
                end = start + effective_batch
                X_batch = X_epoch[start:end]
                y_batch = y_epoch[start:end]

                step_loss, grad_w, grad_b = self._compute_loss_and_gradients(
                    X_batch, y_batch, weights, bias
                )
                weights = weights - self.learning_rate * grad_w
                bias = bias - self.learning_rate * grad_b
                self.step_loss_history_.append(step_loss)

            # Record full-training-set loss and gradient norm once per epoch for fair comparison.
            epoch_loss, full_grad_w, full_grad_b = self._compute_loss_and_gradients(
                X_arr, y_arr, weights, bias
            )
            grad_norm = float(np.sqrt(np.dot(full_grad_w, full_grad_w) + full_grad_b**2))

            self.loss_history_.append(epoch_loss)
            self.grad_norm_history_.append(grad_norm)
            self.weight_history_.append(weights.copy())
            self.bias_history_.append(bias)
            self.n_iter_ = epoch + 1

            if self.tol is not None:
                if grad_norm < self.tol:
                    break
                if (
                    self.batch_size is None
                    and prev_loss is not None
                    and abs(prev_loss - epoch_loss) < self.tol
                ):
                    break
            prev_loss = epoch_loss

        self.weights_ = weights
        self.bias_ = bias
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probability of class 1 for each row in X."""
        if self.weights_ is None:
            raise RuntimeError("Model must be fitted before calling predict_proba.")
        X_arr = np.asarray(X, dtype=float)
        return np.asarray(sigmoid(X_arr @ self.weights_ + self.bias_), dtype=float)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary class labels {0, 1} using the specified probability threshold."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must lie between 0.0 and 1.0.")
        return (self.predict_proba(X) >= threshold).astype(int)
