"""Theoretical error curves for bivariate imputation."""

import numpy as np


# a factory for MSE curves based on true values
def mse_curves_bivariate(sigma_sq):
    return {
        "MSE_umean": lambda rho: np.full_like(rho, sigma_sq),
        "MSE_cmean": lambda rho: sigma_sq * (1 - rho**2),
        "MSE_stoch": lambda rho: 2 * sigma_sq * (1 - rho**2),
    }


def rmse_curves_bivariate(curves, old_name="MSE", new_name="RMSE"):
    def wrap_f(f):
        return lambda rho: np.sqrt(f(rho))
    return{col_name.replace(old_name, new_name): wrap_f(curve) for col_name, curve in curves.items()}


# a factory for MSE curves adjusted for sample size
def mse_curves_bivariate_sample_adjusted(sigma_sq):
    # valud for O_size > 3
    u_mean_sam_fact = lambda O_size: 1 + 1/O_size
    c_mean_sam_fact = lambda O_size: u_mean_sam_fact(O_size) * ((O_size - 2)/(O_size - 3))
    stoch_sam_fact = lambda O_size: c_mean_sam_fact(O_size) + (O_size - 2)/(O_size - 1)
    return {
        "MSE_umean": lambda rho, O_size: np.full_like(rho, sigma_sq * u_mean_sam_fact(O_size)),
        "MSE_cmean": lambda rho, O_size: sigma_sq * (1 - rho**2) * c_mean_sam_fact(O_size),
        "MSE_stoch": lambda rho, O_size: sigma_sq * (1 - rho**2) * stoch_sam_fact(O_size),
    }
