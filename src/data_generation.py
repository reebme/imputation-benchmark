"""Data generation and analysis helpers for the 2D covariance demo."""

from typing import Optional

import numpy as np


def equicorr_mvn(
    n: int,
    d: int,
    rho: float,
    sigmas: Optional[np.ndarray] = None,
    mu: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generates n x d matrix X.
    X ~ N_d(mu, Sigma)
    Returns a tuple (X: (n, d), mu: (d,), Sigma: (d, d))

    mu = [0, ..., 0]^T if not specified
    mu shape is (d,)
    
    Sigma is an equicorrelation matrix.
    Sigma = D @ R @ D, where D are scales and R correlations.
    R shape is (d, d), it has unit variances and correlations equal rho.
    D = diag(sigmas),
    sigmas shape is (d,), sigmas represent marginal standard deviations.
    Sigma_{ii} = [DRD]_{ii} = sigmas^2_iR_{ii} = sigmas^2_i
    """
    if d < 1:
        raise ValueError(f"d = {d} must be greater or equal 1.")
    if n < 0:
        raise ValueError(f"n = {n} must be greater or equal 0.")
        
    # Positive definite condition for Sigma
    if d > 1 and not (-1/(d-1) < rho < 1):
        raise ValueError(f"rho = {rho} is not in the positive-definite range ({-1/(d-1)}, 1).")

    # mean of the multivariate normal distribution
    mu = np.zeros(d) if mu is None else np.asarray(mu)

    if mu.shape != (d,) or not np.all(np.isfinite(mu)):
        raise ValueError(f"mu must be a finite vector of shape ({d},).")

    sigmas = np.ones(d) if sigmas is None else np.asarray(sigmas)
    
    if sigmas.shape != (d,) or not np.all(np.isfinite(sigmas)):
        raise ValueError(f"sigmas must be a finite vector of shape ({d},).")

    if np.any(sigmas <= 0):
        raise ValueError("sigmas must contain strictly positive values.")
    
    rng = np.random.default_rng() if rng is None else rng

    # covariance matrix of the multivariate normal distribution
    I_d = np.eye(d)
    R = (1 - rho) * I_d + rho * np.ones((d, d))
    
    D = np.diag(sigmas)
    Sigma = D @ R @ D
    
    X = rng.multivariate_normal(mu, Sigma, n)

    return X, mu, Sigma

def col_nanmean(X: np.ndarray):
    row_nan_mask = np.isnan(X).any(axis=1)
    return np.mean(X[~row_nan_mask], axis=0)

def nancov(X: np.ndarray):
    row_nan_mask = np.isnan(X).any(axis=1)
    return np.cov(X[~row_nan_mask], rowvar=False)


def coord_cond_distr(
    Y: np.ndarray,
    mus: np.ndarray,
    Sigma: np.ndarray
):
    """
    Calculates the conditional distribution
    of missing coordinated given the existing coordinate values
    
    Y: m x d matrix with missingness,
        observations are in rows,
        each row has to follow the same missingness pattern
    mus: (d, ) or (d, 1) vector of means
    Sigma: (d, d) covariance matrix
    """
    if Y.size == 0:
        raise ValueError("Empty input matrix Y provided.")

    # mask checking if Y is a vector
    is_vector = Y.ndim == 1 or (Y.ndim == 2 and 1 in Y.shape)
        
    # choose missing coordinate indices
    nan_mask = np.isnan(Y)
    
    # all observations must have a consistent missingness pattern
    # if more than one observation provided
    if (
        not is_vector
        # and Y has a consistent missingness pattern across rows
        # broadcast comparison of the first row against all rows
        and not np.all(nan_mask == nan_mask[0])
    ):
        raise ValueError("Inconsistent missingness pattern in the input matrix.")

    # the mask ultimately chooses a vector coordinates,
    # it is a per observation missing mask
    if not is_vector:
        nan_mask = nan_mask[0]

    # make mask's shape consistent (d,)
    nan_mask = nan_mask.ravel()

    if not nan_mask.any():
        raise ValueError("No missing values to estimate.")

    if nan_mask.all():
        raise ValueError("No observed values to condition on.")

    mus = mus.ravel()
    # recover dimension of a observation
    d = mus.size

    if d == 1:
        raise ValueError("Conditioning existing values looses meaning for d == 1.")

    I_d = np.eye(d)
    # existing values selector matrix
    A = I_d[~nan_mask]
    # missing values selector matrix
    B = I_d[nan_mask]

    mu_A = A @ mus
    mu_B = B @ mus

    Sigma_AA = A @ Sigma @ A.T
    Sigma_AB = A @ Sigma @ B.T
    Sigma_BA = Sigma_AB.T
    Sigma_BB = B @ Sigma @ B.T
    
    K = np.linalg.solve(Sigma_AA.T, Sigma_BA.T).T

    if is_vector:
        Y_obs = Y.ravel()[~nan_mask]
    else:
        Y_obs = Y[:, ~nan_mask]

    mu_cond = mu_B + (Y_obs - mu_A) @ K.T
    Sigma_cond = Sigma_BB - K@Sigma_AB

    return mu_cond, Sigma_cond


def apply_mcar(
    X: np.ndarray,
    cols: list[int], # or other iterable?
    p: Optional[float]=None,
    n_missing: Optional[int] = None,
    rng: Optional[np.random.Generator] = None
):
    """
    Apply MCAR missingness with probability p
    on a block of columns with indexes cols.
    """
    if max(cols) >= X.shape[1]:
        raise ValueError(f"{max(cols)} column index out of bounds.")
    # cols = np.asarray(cols)

    X_mcar = X.copy()
    
    rng = np.random.default_rng() if rng is None else rng

    if p is not None:
        missing_rows = rng.binomial(1, p, X.shape[0]).astype(bool)
        missing_rows_idx = np.flatnonzero(missing_rows)
    elif n_missing is not None:
        missing_rows_idx = np.sort(rng.choice(X.shape[0], size=n_missing, replace=False))
    else:
        raise ValueError("Either p or n_missing has to be provided.")
    
    X_mcar[np.ix_(missing_rows_idx, cols)] = np.nan

    return X_mcar, missing_rows_idx


def perc_of_repeated_neighbors(NN_x, NN_y):
    """
    Each row or NN_x and NN_y holds indices of nearest neighbors for each row.
    It is assumed NN_x and NN_y have the same no of rows
    and each row in each array corresponds to the same data point.
    
    The function for each row calculates the amount of nearest neighbors from NN_x
    which are in the NN_y.
    """
    # broadcast each transposed row of NN_x along each row of NN_y
    # True in a column means index from NN_x row is in the corresponding NN_y row
    if NN_x.shape[0] != NN_y.shape[0]:
        raise ValueError("Input arrays have to have equal number of rows.")
        
    exist = NN_x[:, :, None] == NN_y[:, None, :]
    counts = exist.any(axis=-1).sum(axis=-1)
    percs = 100 * counts / NN_x.shape[1]

    return percs
