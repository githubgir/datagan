"""Factor correlation matrix estimation and correlated-normal sampling.

The factor correlation matrix Σ is estimated from the rank-residuals panel W
(shape: n_obs × n_float_cols) using Ledoit-Wolf shrinkage for regularisation.
At simulation time the pre-computed Cholesky factor L is used to draw
correlated Gaussian innovations efficiently.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf, OAS

from datagan.utils import safe_cholesky, corr_from_cov


def fit_factor_correlation(
    w_panel: pd.DataFrame,
    float_cols: list[str],
    method: str = "pearson",
    shrinkage: str = "ledoit_wolf",
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the factor correlation matrix from the rank-residual panel W.

    Parameters
    ----------
    w_panel:
        Panel of rank-residuals, MultiIndex (date, stock_id) × float_cols.
    float_cols:
        Ordered list of float column names (determines row/column order of output).
    method:
        Correlation estimation method. Only "pearson" is used in v1.
        (Pearson on already-Gaussian rank-residuals is appropriate.)
    shrinkage:
        "ledoit_wolf" (default): sklearn LedoitWolf regularisation.
        "oas"                  : Oracle Approximating Shrinkage.
        "none"                 : plain sample correlation.

    Returns
    -------
    corr_matrix : np.ndarray, shape (n_float_cols, n_float_cols)
    cholesky_L  : np.ndarray, shape (n_float_cols, n_float_cols)
        Lower-triangular Cholesky factor of corr_matrix.
    """
    data = w_panel[float_cols].values.astype(float)

    # Listwise deletion: drop rows that have any NaN across all columns
    valid_rows = ~np.isnan(data).any(axis=1)
    data_clean = data[valid_rows]

    n_obs, n_cols = data_clean.shape

    if n_obs < n_cols + 1:
        # Not enough observations: fall back to identity
        corr = np.eye(n_cols)
        return corr, np.eye(n_cols)

    if shrinkage == "ledoit_wolf":
        estimator = LedoitWolf(assume_centered=False)
        estimator.fit(data_clean)
        cov = estimator.covariance_
    elif shrinkage == "oas":
        estimator = OAS(assume_centered=False)
        estimator.fit(data_clean)
        cov = estimator.covariance_
    else:
        # Plain sample covariance
        cov = np.cov(data_clean.T)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])

    corr = corr_from_cov(cov)

    # Clip to [-1, 1] to neutralise floating-point issues
    np.clip(corr, -1.0, 1.0, out=corr)
    np.fill_diagonal(corr, 1.0)

    cholesky_L = safe_cholesky(corr)
    return corr, cholesky_L


def sample_correlated_normals(
    cholesky_L: np.ndarray,
    n_stocks: int,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw *n_stocks* samples from N(0, Σ) using a pre-computed Cholesky factor.

    Parameters
    ----------
    cholesky_L:
        Lower-triangular Cholesky factor L such that L @ L.T = Σ.
    n_stocks:
        Number of independent draws (one per synthetic stock).
    rng:
        Random number generator.

    Returns
    -------
    np.ndarray, shape (n_stocks, n_factors)
        Each row is an independent draw from N(0, Σ).
    """
    n_factors = cholesky_L.shape[0]
    z = rng.standard_normal((n_factors, n_stocks))   # (n_factors, n_stocks)
    # x = L @ z → (n_factors, n_stocks); transpose to (n_stocks, n_factors)
    return (cholesky_L @ z).T
