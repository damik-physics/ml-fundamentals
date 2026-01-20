from typing import Tuple

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

def load_mnist(
        *,
        as_float: bool = True, 
        normalize: bool = True, 
        random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load the MNIST dataset.

    Parameters
    ----------
    as_float: bool 
        Whether to cast data to float. 
    normalize: bool
        Whether to scale pixel values to [0, 1].
    random_state: int
        Random seed (unused here, passed to splits later).

    Returns
    ------- 
    X : np.ndarray of shape (n_samples, n_features)
        Flattened image data. 
    y : np.ndarray of shape (n_samples,)
        Digit labels 0-9.
    """

    dataset = fetch_openml('mnist_784', version=1, as_frame=False, parser="liac-arff")

    X, y = dataset.data, dataset.target
    
    if as_float: 
        X = X.astype(float)

    if normalize:
        X /= 255.0
    
    return X, y


def make_even_odd_labels(y: np.ndarray) -> np.ndarray:
    """
    Convert digit labels to binary even vs odd labels.

    Even digits -> 1
    Odd digits  -> 0

    Parameters
    ----------
    y : np.ndarray of shape (n_samples,)
        Original digit labels.
    
    Returns
    -------
    y_binary : np.ndarray of shape (n_samples,)
        Binary labels. 
    """

    y = y.astype(int)

    y_binary = np.where(y % 2 == 0, 1, 0)

    return y_binary

def split_data(
        X: np.ndarray,
        y: np.ndarray,
        *,
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42,
        stratify: str = True,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Split data into train, validation, and test sets.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Labels.
    test_size : float
        Fraction reserved for test set.
    val_size : float
        Fraction reserved for validation set (relative to full dataset).
    random_state : int
        Random seed.
    stratify: bool
        Whether to stratify splits by label.
        
    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
    """

    if stratify: 
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_size, random_state=random_state, stratify=y_train)
    else: 
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_size, random_state=random_state)

    return X_train, X_val, X_test, y_train, y_val, y_test``