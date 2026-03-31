"""fit() — entry point for fitting a ModelSpec from a panel DataFrame.

Two modes are supported:
  "copula"      Gaussian copula with empirical marginals + AR(1) dynamics (default).
  "passthrough" Store the raw DataFrame; simulate() will bootstrap from it.
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import pandas as pd

from datagan._version import __version__
from datagan.spec import ModelSpec
from datagan.utils import validate_input_df, infer_column_types
from datagan.marginals import fit_marginal, to_gaussian
from datagan.dynamics import fit_cross_sectional_dynamics
from datagan.correlation import fit_factor_correlation
from datagan.missing import fit_missing
from datagan.categorical import fit_categorical


def fit(
    df: pd.DataFrame,
    *,
    mode: Literal["copula", "passthrough"] = "copula",
    float_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    n_quantile_knots: int = 200,
    ar1_min_obs: int = 10,
    corr_shrinkage: Literal["ledoit_wolf", "oas", "none"] = "ledoit_wolf",
    missing_threshold: float = 0.005,
    random_state: int | np.random.Generator | None = None,
) -> ModelSpec:
    """Fit a ModelSpec from a MultiIndex (date, stock_id) panel DataFrame.

    Parameters
    ----------
    df:
        Input panel data.  Must have a 2-level MultiIndex where level 0 is the
        date dimension and level 1 is the stock_id dimension.
    mode:
        "copula"      — fit Gaussian copula model (default).
        "passthrough" — store raw data; simulate() will bootstrap rows.
    float_cols:
        Explicit list of columns to treat as continuous factors.
        If None, inferred from dtype (all numeric columns not in categorical_cols).
    categorical_cols:
        Explicit list of columns to treat as categorical.
        If None, inferred from dtype (object / category columns).
    n_quantile_knots:
        Number of knot points to store per empirical CDF (copula mode only).
    ar1_min_obs:
        Minimum non-NaN consecutive pairs required to fit AR(1).
        Columns below this threshold fall back to phi=0.
    corr_shrinkage:
        Shrinkage method for the factor correlation matrix.
        "ledoit_wolf" (default) | "oas" | "none".
    missing_threshold:
        Per-column missing rates below this value are stored as 0.0.
    random_state:
        Seed or Generator for reproducibility.

    Returns
    -------
    ModelSpec
        Fully populated spec ready for simulate() or serialization.

    Raises
    ------
    ValueError
        If df does not have a valid 2-level MultiIndex, or if float_cols and
        categorical_cols overlap, or if mode is unknown.
    """
    if mode not in ("copula", "passthrough"):
        raise ValueError(f"Unknown mode {mode!r}. Choose 'copula' or 'passthrough'.")

    # ------------------------------------------------------------------
    # Phase 0: Validation and column classification
    # ------------------------------------------------------------------
    validate_input_df(df)
    float_cols_final, categorical_cols_final = infer_column_types(
        df, float_cols, categorical_cols
    )

    dates = df.index.get_level_values(0).unique().sort_values()
    stocks = df.index.get_level_values(1).unique()
    n_dates = len(dates)
    n_stocks = len(stocks)
    dates_fit = [str(d)[:10] for d in dates]  # ISO date strings

    # ------------------------------------------------------------------
    # Passthrough mode — store raw data and return early
    # ------------------------------------------------------------------
    if mode == "passthrough":
        return _fit_passthrough(
            df,
            float_cols_final,
            categorical_cols_final,
            n_dates,
            n_stocks,
            dates_fit,
        )

    # ------------------------------------------------------------------
    # Phase 1: Marginal CDF fitting (per float column)
    # ------------------------------------------------------------------
    marginals = {}
    for col in float_cols_final:
        m = fit_marginal(df[col].values, n_knots=n_quantile_knots)
        m.col = col
        marginals[col] = m

    # ------------------------------------------------------------------
    # Phase 2: Quantile normalization to Gaussian space
    # ------------------------------------------------------------------
    z_data = {}
    for col in float_cols_final:
        z_data[col] = to_gaussian(df[col].values, marginals[col])
    z_df = pd.DataFrame(z_data, index=df.index)

    # ------------------------------------------------------------------
    # Phase 3: Cross-sectional dynamics per float column
    # ------------------------------------------------------------------
    dynamics = {}
    for col in float_cols_final:
        dyn = fit_cross_sectional_dynamics(z_df, col, min_obs=ar1_min_obs)
        dynamics[col] = dyn

    # ------------------------------------------------------------------
    # Phase 4: Factor correlation matrix from rank-residuals W
    # ------------------------------------------------------------------
    # Reconstruct rank-residuals for all columns together
    if float_cols_final:
        w_data = {}
        for col in float_cols_final:
            mu_t = z_df[col].groupby(level=0).mean()
            sig_t = z_df[col].groupby(level=0).std().clip(lower=1e-6)
            sig_t = sig_t.fillna(1.0)
            mu_b = z_df.index.get_level_values(0).map(mu_t)
            sig_b = z_df.index.get_level_values(0).map(sig_t)
            w_data[col] = (z_df[col].values - mu_b.values) / sig_b.values
        w_df = pd.DataFrame(w_data, index=df.index)

        corr_matrix, cholesky_L = fit_factor_correlation(
            w_df, float_cols_final, shrinkage=corr_shrinkage
        )
        factor_corr = corr_matrix.tolist()
        cholesky_L_list = cholesky_L.tolist()
    else:
        factor_corr = []
        cholesky_L_list = []

    # ------------------------------------------------------------------
    # Phase 5: Missing value rates
    # ------------------------------------------------------------------
    missing = fit_missing(df, float_cols_final, threshold=missing_threshold)

    # ------------------------------------------------------------------
    # Phase 6: Categorical columns
    # ------------------------------------------------------------------
    categoricals = {}
    for col in categorical_cols_final:
        categoricals[col] = fit_categorical(df[col], col)

    # ------------------------------------------------------------------
    # Phase 7: Assemble ModelSpec
    # ------------------------------------------------------------------
    return ModelSpec(
        version=__version__,
        mode="copula",
        n_stocks_fit=n_stocks,
        n_dates_fit=n_dates,
        dates_fit=dates_fit,
        float_cols=float_cols_final,
        categorical_cols=categorical_cols_final,
        marginals=marginals,
        dynamics=dynamics,
        factor_corr=factor_corr,
        float_col_order=float_cols_final,
        cholesky_L=cholesky_L_list,
        missing=missing,
        categoricals=categoricals,
    )


def _fit_passthrough(
    df: pd.DataFrame,
    float_cols: list[str],
    categorical_cols: list[str],
    n_dates: int,
    n_stocks: int,
    dates_fit: list[str],
) -> ModelSpec:
    """Build a passthrough ModelSpec that stores the raw DataFrame."""
    # Store as a records-friendly dict for JSON serialisation.
    # Dates and stock IDs are stored separately; values are in column-major form.
    idx0 = [str(d)[:10] for d in df.index.get_level_values(0)]
    idx1 = [str(s) for s in df.index.get_level_values(1)]
    col_data = {}
    for col in df.columns:
        vals = df[col].tolist()
        # JSON can't serialise NaN → replace with None
        col_data[col] = [None if (isinstance(v, float) and np.isnan(v)) else v for v in vals]

    passthrough_data = {
        "index_date": idx0,
        "index_stock": idx1,
        "columns": df.columns.tolist(),
        "data": col_data,
        "float_cols": float_cols,
        "categorical_cols": categorical_cols,
    }
    return ModelSpec(
        version=__version__,
        mode="passthrough",
        n_stocks_fit=n_stocks,
        n_dates_fit=n_dates,
        dates_fit=dates_fit,
        float_cols=float_cols,
        categorical_cols=categorical_cols,
        passthrough_data=passthrough_data,
    )
