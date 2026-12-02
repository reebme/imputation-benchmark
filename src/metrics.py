"""Error metrics for imputation evaluation."""

import numpy as np


def RMSE(X_true, X_imp):
    if X_true.shape != X_imp.shape:
        raise ValueError(f"Comparing true matrix of shape {X_true.shape} with imputed matrix of shape {X_imp.shape}.")
    return np.sqrt(np.mean((X_true - X_imp)**2))


def MSE(X_true, X_imp):
    if X_true.shape != X_imp.shape:
        raise ValueError(f"Comparing true matrix of shape {X_true.shape} with imputed matrix of shape {X_imp.shape}.")
    return np.mean((X_true - X_imp)**2)
