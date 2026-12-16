"""Dataset loading, stratified splitting, and leakage-free feature scaling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_raisin_dataset(
    filepath: str | Path = "data/Raisin_Dataset.xlsx",
) -> tuple[np.ndarray, np.ndarray, list[str], dict[int, str]]:
    """Load the UCI Raisin dataset and encode target classes cleanly.

    Parameters
    ----------
    filepath : str or Path
        Path to the Excel dataset file.

    Returns
    -------
    X : np.ndarray of shape (900, 7)
        Numeric morphological feature matrix.
    y : np.ndarray of shape (900,)
        Binary target vector where 0 = Kecimen and 1 = Besni.
    feature_names : list[str]
        Names of the 7 input features.
    class_names : dict[int, str]
        Mapping from encoded integer labels back to human-readable class names.
    """
    df = pd.read_excel(filepath)
    class_map = {"Kecimen": 0, "Besni": 1}
    class_names = {0: "Kecimen", 1: "Besni"}

    feature_names = [col for col in df.columns if col != "Class"]
    X = df[feature_names].to_numpy(dtype=float)
    y = df["Class"].map(class_map).to_numpy(dtype=int)
    return X, y, feature_names, class_names


def stratified_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle and split arrays into train/test sets while preserving class proportions.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Feature matrix.
    y : np.ndarray of shape (n_samples,)
        Discrete target labels.
    test_size : float, default=0.2
        Fraction of each class reserved for the test split (0 < test_size < 1).
    random_state : int or None, default=42
        Random seed ensuring reproducible shuffling within and across classes.

    Returns
    -------
    X_train, X_test, y_train, y_test : tuple of np.ndarray
        Stratified and shuffled training and test splits.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1.")

    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    rng = np.random.default_rng(random_state)

    train_indices: list[np.ndarray] = []
    test_indices: list[np.ndarray] = []

    # Sample proportionally within each class so class balance is identical in both splits.
    for cls in np.unique(y_arr):
        cls_idx = np.where(y_arr == cls)[0]
        rng.shuffle(cls_idx)
        n_test = max(1, int(round(len(cls_idx) * test_size)))
        test_indices.append(cls_idx[:n_test])
        train_indices.append(cls_idx[n_test:])

    train_idx = np.concatenate(train_indices)
    test_idx = np.concatenate(test_indices)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    return X_arr[train_idx], X_arr[test_idx], y_arr[train_idx], y_arr[test_idx]


class StandardScalerScratch:
    """Zero-mean, unit-variance feature scaler fitted strictly on training data."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> StandardScalerScratch:
        """Compute per-feature mean and population standard deviation from training data."""
        X_arr = np.asarray(X, dtype=float)
        self.mean_ = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0, ddof=0)
        # Guard against constant (zero-variance) columns to prevent division by zero.
        self.scale_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Standardize features using training mean and standard deviation."""
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScalerScratch must be fitted before transform.")
        X_arr = np.asarray(X, dtype=float)
        return (X_arr - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit scaling statistics on X and return the standardized array."""
        return self.fit(X).transform(X)
