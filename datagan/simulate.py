"""simulate() — generate a synthetic panel DataFrame from a fitted ModelSpec.

Dispatches on ModelSpec.mode:
  "copula"      — Gaussian copula path (main v1 approach).
  "passthrough" — bootstrap from stored raw data with optional Gaussian jitter.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from datagan.spec import ModelSpec
from datagan.marginals import from_gaussian
from datagan.dynamics import simulate_cross_sectional_dynamics, simulate_ar1
from datagan.correlation import sample_correlated_normals
from datagan.missing import apply_missing
from datagan.categorical import simulate_categorical
from datagan.utils import build_multiindex, safe_cholesky


def simulate(
    spec: ModelSpec,
    n_dates: int,
    n_stocks: int,
    *,
    dispersion_scale: dict[str, float] | None = None,
    jitter_scale: dict[str, float] | None = None,
    random_state: int | np.random.Generator | None = None,
    date_freq: str = "MS",
    start_date: str | pd.Timestamp | None = None,
    burnin: int = 50,
) -> pd.DataFrame:
    """Generate a synthetic panel DataFrame from a fitted ModelSpec.

    Parameters
    ----------
    spec:
        A ModelSpec produced by fit().
    n_dates:
        Number of time periods to generate.
    n_stocks:
        Number of synthetic stocks (fresh identities; no correspondence to training stocks).
    dispersion_scale:
        (copula mode) Per-column multiplicative scaling of σ_f(t).
        Keys are column names; values are positive floats.
        1.0 = reproduce fitted dispersion.  >1.0 = wider cross-section.  <1.0 = narrower.
        Unspecified columns default to 1.0.
    jitter_scale:
        (passthrough mode) Per-column Gaussian noise std added to float values after
        bootstrapping.  0.0 = exact resampling (default).
    random_state:
        Seed or Generator for reproducibility.
    date_freq:
        Pandas offset alias for the generated date index (default "MS" = month start).
    start_date:
        First date in the generated index.
        Defaults to spec.dates_fit[-1] + 1 period (out-of-sample by default).
    burnin:
        (copula mode) AR(1) burn-in steps discarded before collecting output.

    Returns
    -------
    pd.DataFrame
        MultiIndex (date, stock_id) DataFrame matching the column structure of the
        training data.  stock_id values are synthetic integers 0..n_stocks-1.

    Raises
    ------
    ValueError
        If dispersion_scale or jitter_scale contain unknown column names.
    ValueError
        If any dispersion_scale value is ≤ 0.
    """
    rng = np.random.default_rng(random_state)

    _validate_scale_dict(dispersion_scale, spec.float_cols, "dispersion_scale")
    _validate_scale_dict(jitter_scale, spec.float_cols, "jitter_scale")

    start_date = _resolve_start_date(spec, start_date, date_freq)
    dates = pd.date_range(start=start_date, periods=n_dates, freq=date_freq)
    index = build_multiindex(dates, n_stocks)

    if spec.mode == "passthrough":
        return _simulate_passthrough(spec, n_dates, n_stocks, dates, index, jitter_scale, rng)
    else:
        return _simulate_copula(spec, n_dates, n_stocks, dates, index, dispersion_scale, rng, burnin)


# ---------------------------------------------------------------------------
# Copula path
# ---------------------------------------------------------------------------

def _simulate_copula(
    spec: ModelSpec,
    n_dates: int,
    n_stocks: int,
    dates: pd.DatetimeIndex,
    index: pd.MultiIndex,
    dispersion_scale: dict[str, float] | None,
    rng: np.random.Generator,
    burnin: int,
) -> pd.DataFrame:
    """Main Gaussian copula simulation path."""
    disp = dispersion_scale or {}
    float_cols = spec.float_cols
    n_factors = len(float_cols)

    # --- Reconstruct Cholesky factor ---
    if spec.cholesky_L:
        cholesky_L = np.asarray(spec.cholesky_L, dtype=float)
    elif spec.factor_corr:
        corr = np.asarray(spec.factor_corr, dtype=float)
        cholesky_L = safe_cholesky(corr)
    else:
        cholesky_L = np.eye(max(n_factors, 1))

    # --- Phase 1: Simulate μ_f(t) and σ_f(t) paths for all float columns ---
    mu_paths = np.zeros((n_dates, n_factors))
    sigma_paths = np.zeros((n_dates, n_factors))

    for j, col in enumerate(float_cols):
        dyn = spec.dynamics[col]
        mu_path, sigma_path = simulate_cross_sectional_dynamics(
            dyn, n_dates, rng=rng, burnin=burnin
        )
        scale = disp.get(col, 1.0)
        sigma_path = sigma_path * scale
        sigma_path = np.clip(sigma_path, 1e-6, None)
        mu_paths[:, j] = mu_path
        sigma_paths[:, j] = sigma_path

    # --- Phase 2: Simulate rank-residuals W ---
    # W[t, s, j] follows AR(1) per factor with factor-correlated innovations
    rho_w = np.array([spec.dynamics[col].rho_w for col in float_cols])  # (n_factors,)
    innovation_scale = np.sqrt(np.clip(1.0 - rho_w ** 2, 0.0, 1.0))    # (n_factors,)

    # Initialise W[0] ~ N(0, Σ)
    W_prev = sample_correlated_normals(cholesky_L, n_stocks, rng=rng)   # (n_stocks, n_factors)
    W = np.empty((n_dates, n_stocks, n_factors))
    W[0] = W_prev

    for t in range(1, n_dates):
        eps = sample_correlated_normals(cholesky_L, n_stocks, rng=rng)  # (n_stocks, n_factors)
        # AR(1) step per factor (broadcasting over stocks)
        W[t] = rho_w[None, :] * W[t - 1] + innovation_scale[None, :] * eps

    # --- Phase 3: Reconstruct Z and back-transform ---
    result_arrays: dict[str, Any] = {}
    for j, col in enumerate(float_cols):
        # Z shape: (n_dates, n_stocks)
        z_col = mu_paths[:, j, None] + sigma_paths[:, j, None] * W[:, :, j]
        factor_values = from_gaussian(z_col.ravel(), spec.marginals[col])
        result_arrays[col] = factor_values

    # --- Phase 4: Categorical columns ---
    for col in spec.categorical_cols:
        cat_series = simulate_categorical(
            spec.categoricals[col], n_stocks, n_dates, rng=rng, temporal_constant=True
        )
        result_arrays[col] = cat_series.values

    # --- Phase 5: Assemble DataFrame ---
    all_cols = spec.float_cols + spec.categorical_cols
    df_out = pd.DataFrame(
        {col: result_arrays[col] for col in all_cols if col in result_arrays},
        index=index,
    )

    # Restore original column order
    orig_order = [c for c in (spec.float_cols + spec.categorical_cols) if c in df_out.columns]
    df_out = df_out[orig_order]

    # --- Phase 6: Reintroduce missing values (float columns) ---
    df_out = apply_missing(df_out, spec.missing, rng=rng)

    return df_out


# ---------------------------------------------------------------------------
# Passthrough path
# ---------------------------------------------------------------------------

def _simulate_passthrough(
    spec: ModelSpec,
    n_dates: int,
    n_stocks: int,
    dates: pd.DatetimeIndex,
    index: pd.MultiIndex,
    jitter_scale: dict[str, float] | None,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Bootstrap rows from the stored raw DataFrame with optional Gaussian jitter."""
    pt = spec.passthrough_data
    if pt is None:
        raise ValueError("ModelSpec.passthrough_data is None; cannot simulate in passthrough mode.")

    # Reconstruct stored DataFrame
    stored_dates = pt["index_date"]
    stored_stocks = pt["index_stock"]
    stored_index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(stored_dates), stored_stocks], names=["date", "stock_id"]
    )
    stored_df = pd.DataFrame(pt["data"], index=stored_index)

    # Convert None → NaN for float columns
    for col in pt.get("float_cols", []):
        if col in stored_df.columns:
            stored_df[col] = pd.to_numeric(stored_df[col], errors="coerce")

    unique_dates = stored_df.index.get_level_values(0).unique()
    unique_stocks = stored_df.index.get_level_values(1).unique()

    n_stored_dates = len(unique_dates)
    n_stored_stocks = len(unique_stocks)

    # Sample n_stocks real stocks (with replacement) and n_dates real dates (with replacement)
    sampled_stock_idx = rng.choice(n_stored_stocks, size=n_stocks, replace=True)
    sampled_date_idx = rng.choice(n_stored_dates, size=n_dates, replace=True)

    sampled_stocks = unique_stocks[sampled_stock_idx]
    sampled_dates_orig = unique_dates[sampled_date_idx]

    rows = []
    for orig_date in sampled_dates_orig:
        date_data = stored_df.xs(orig_date, level=0)
        for orig_stock in sampled_stocks:
            if orig_stock in date_data.index:
                rows.append(date_data.loc[orig_stock].values)
            else:
                rows.append([np.nan] * len(stored_df.columns))

    df_out = pd.DataFrame(rows, index=index, columns=stored_df.columns)

    # Apply jitter to float columns
    jitter = jitter_scale or {}
    for col in pt.get("float_cols", []):
        if col not in df_out.columns:
            continue
        scale = jitter.get(col, 0.0)
        if scale > 0.0:
            noise = rng.normal(0, scale, size=len(df_out))
            valid = ~df_out[col].isna()
            df_out.loc[valid, col] = df_out.loc[valid, col] + noise[valid]

    return df_out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_start_date(
    spec: ModelSpec,
    start_date: str | pd.Timestamp | None,
    date_freq: str,
) -> pd.Timestamp:
    if start_date is not None:
        return pd.Timestamp(start_date)
    if spec.dates_fit:
        last = pd.Timestamp(spec.dates_fit[-1])
        # Advance by one period beyond the last training date
        try:
            return last + pd.tseries.frequencies.to_offset(date_freq)
        except Exception:
            return last + pd.DateOffset(months=1)
    return pd.Timestamp("2000-01-01")


def _validate_scale_dict(
    scale: dict[str, float] | None,
    valid_cols: list[str],
    param_name: str,
) -> None:
    if scale is None:
        return
    unknown = set(scale.keys()) - set(valid_cols)
    if unknown:
        raise ValueError(
            f"{param_name} contains unknown column names: {sorted(unknown)}. "
            f"Valid float columns: {sorted(valid_cols)}"
        )
    # dispersion_scale must be > 0; jitter_scale must be >= 0
    min_val = 0.0 if param_name == "jitter_scale" else 0.0
    bad_vals = {k: v for k, v in scale.items() if v < 0 or (param_name == "dispersion_scale" and v <= 0)}
    if bad_vals:
        msg = "must be >= 0" if param_name == "jitter_scale" else "must be > 0"
        raise ValueError(
            f"{param_name} values {msg}. Got: {bad_vals}"
        )
