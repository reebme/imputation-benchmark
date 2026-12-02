"""Repeated imputation experiments and result collection."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .data_generation import (
    equicorr_mvn,
    apply_mcar,
    col_nanmean,
    nancov,
    coord_cond_distr,
)
from .metrics import MSE, RMSE
from .plotting import align_vector_directions

def run_imputation_experiment(T, n, d, rho, sigmas, p, missing_cols_idx):
    # imputation names
    imps = ["truth", "umean", "cmean", "stoch"]

    # full imputation names
    imp_names = [
        "Complete data",
        "Unconditional mean",
        "Conditional mean",
        "Stochastic imputation",
    ]
    titles = dict(zip(imps, imp_names))

    # results
    rows = []
    RMSE_columns = dict(zip(imps, ["RMSE_" + imp for imp in imps]))
    cov_columns = dict(zip(imps, ["cov_" + imp for imp in imps]))
    ss_cov_columns = dict(zip(imps, ["cov_ss_" + imp for imp in imps]))
    eigvals_cols = dict(zip(imps, ["eigvals_" + imp for imp in imps]))
    eigvecs_cols = dict(zip(imps, ["eigvecs_" + imp for imp in imps]))
    ss_eigvals_cols = dict(zip(imps, ["eigvals_ss_" + imp for imp in imps]))
    ss_eigvecs_cols = dict(zip(imps, ["eigvecs_ss_" + imp for imp in imps]))

    for t in range(T):
        rng = np.random.default_rng()

        ### generate data sample with missingness ###

        X, mu_X, Sigma_X = equicorr_mvn(n, d, rho, sigmas=sigmas, rng=rng)
        X_mcar, missing_rows_idx = apply_mcar(X, missing_cols_idx, p, rng)

        # check missingness in the columns selected for MCAR
        sample_p = np.isnan(X_mcar[:, missing_cols_idx]).mean()
        if not np.allclose(sample_p, p, atol=1e-1):
            raise ValueError(
                f"Trial {t + 1}: observed missingness rate {sample_p:.1%} "
                f"is outside the tolerance for the target rate of {p:.1%}."
            )
            
        ### impute ###

        missing_grid = np.ix_(missing_rows_idx, missing_cols_idx)
    
        # unconditional mean
        X_mcar_sample_mus = col_nanmean(X_mcar)
        X_imp_umean = X_mcar.copy()
        X_imp_umean[missing_grid] = X_mcar_sample_mus[missing_cols_idx]

        # conditional mean
        X_mcar_sample_cov = nancov(X_mcar)
        imp_cond_means, imp_cond_Sigma = coord_cond_distr(
            X_mcar[missing_rows_idx], X_mcar_sample_mus, X_mcar_sample_cov
        )
        X_imp_cmean = X_mcar.copy()
        X_imp_cmean[missing_grid] = imp_cond_means

        # stochastic
        res_mus = np.zeros(missing_cols_idx.size)
        X_imp_stoch = X_mcar.copy()
        X_imp_stoch[missing_grid] = imp_cond_means + rng.multivariate_normal(
            res_mus, imp_cond_Sigma, missing_rows_idx.size
        )

        datasets = [X, X_imp_umean, X_imp_cmean, X_imp_stoch]
        datasets = dict(zip(imps, datasets))

        ### calculate ###

        true_eigvals, true_eigvecs = np.linalg.eigh(Sigma_X)

        res = {}
        for imp, ds in datasets.items():
            res[RMSE_columns[imp]] = RMSE(X[missing_grid], ds[missing_grid])

            ds_cov = nancov(ds)
            res[cov_columns[imp]] = ds_cov
            res[eigvals_cols[imp]], res[eigvecs_cols[imp]] = np.linalg.eigh(ds_cov)
            # align vector directions with the true eigenvalues
            res[eigvecs_cols[imp]] = align_vector_directions(true_eigvecs, res[eigvecs_cols[imp]])

            ss_ds_cov = nancov(StandardScaler().fit_transform(ds))
            res[ss_cov_columns[imp]] = ss_ds_cov
            res[ss_eigvals_cols[imp]], res[ss_eigvecs_cols[imp]] = np.linalg.eigh(ss_ds_cov)

        rows.append(res)

    column_groups = (
        RMSE_columns, cov_columns, ss_cov_columns,
        eigvals_cols, eigvecs_cols, ss_eigvals_cols, ss_eigvecs_cols,
    )
    cols = [name for group in column_groups for name in group.values()]
    
    results = pd.DataFrame(rows, columns=cols)
    results.drop(columns=["RMSE_truth"], inplace=True)

    if T == 1:
        return datasets, missing_rows_idx, results, mu_X, Sigma_X
    # mu_X and Sigma_X are the true values which never change
    # and are not subject to randomness
    return results, mu_X, Sigma_X


def run_size_experiment(T, n, d, rho, sigmas, no_missing, missing_cols_idx):
    # imputation names
    imps = ["truth", "umean", "cmean", "stoch"]

    # full imputation names
    imp_names = [
        "Complete data",
        "Unconditional mean",
        "Conditional mean",
        "Stochastic imputation",
    ]
    titles = dict(zip(imps, imp_names))

    # results
    rows = []
    MSE_columns = dict(zip(imps, ["MSE_" + imp for imp in imps]))
    
    for t in range(T):
        ### generate data sample with missingness ###
        rng = np.random.default_rng()
        seed = rng.bit_generator.seed_seq.entropy

        X, mu_X, Sigma_X = equicorr_mvn(n, d, rho, sigmas=sigmas, rng=rng)
        X_mcar, missing_rows_idx = apply_mcar(X, missing_cols_idx, n_missing=no_missing, rng=rng)
            
        ### impute ###

        missing_grid = np.ix_(missing_rows_idx, missing_cols_idx)
    
        # unconditional mean
        X_mcar_sample_mus = col_nanmean(X_mcar)
        X_imp_umean = X_mcar.copy()
        X_imp_umean[missing_grid] = X_mcar_sample_mus[missing_cols_idx]

        # conditional mean
        X_mcar_sample_cov = nancov(X_mcar)
        imp_cond_means, imp_cond_Sigma = coord_cond_distr(
            X_mcar[missing_rows_idx], X_mcar_sample_mus, X_mcar_sample_cov
        )
        X_imp_cmean = X_mcar.copy()
        X_imp_cmean[missing_grid] = imp_cond_means

        # stochastic
        res_mus = np.zeros(missing_cols_idx.size)
        X_imp_stoch = X_mcar.copy()
        X_imp_stoch[missing_grid] = imp_cond_means + rng.multivariate_normal(
            res_mus, imp_cond_Sigma, missing_rows_idx.size
        )

        datasets = [X, X_imp_umean, X_imp_cmean, X_imp_stoch]
        datasets = dict(zip(imps, datasets))

        ### calculate ###

        res = {}
        for imp, ds in datasets.items():
            res["seed"] = str(seed) #str because it's 128b
            res[MSE_columns[imp]] = MSE(X[missing_grid], ds[missing_grid])

        rows.append(res)

    cols = [name for name in MSE_columns.values()]
    results = pd.DataFrame(rows, columns=cols)
    results.drop(columns=["MSE_truth"], inplace=True)

    return results, mu_X, Sigma_X
