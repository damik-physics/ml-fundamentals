from typing import Tuple

import numpy as np
from sklearn.preprocessing import OneHotEncoder

def flatten_images(X: np.ndarray) -> np.ndarray:
    """Ensure 2D shape of feature matrix (n_samples, n_features)."""
    return X.reshape(X.shape[0], -1)

def scale_pixels(X: np.ndarray, min_val: float = 0.0, max_val: float = 1.0 ) -> np.ndarray:
    """Scale pixel values to interval [min_val, max_val]."""
    X = X.astype(float)
    X_min, X_max = X.min(), X.max()
    return (X - X_min) / (X_max - X_min) * (max_val - min_val) + min_val

def one_hot_encode(y: np.ndarray, n_categories: int) -> np.ndarray:
    """Convert integer labels to one-hot encoding."""
    encoder = OneHotEncoder(categories=[range(n_categories)], sparse_output=False, dtype=int)
    return encoder.fit_transform(y.reshape(-1, 1))