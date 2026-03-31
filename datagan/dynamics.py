"""AR(1) fitting and simulation for cross-sectional mean, dispersion, and rank-residual autocorr.

For each float column the model decomposes the Gaussian-transformed panel as:

    Z[t, s] = μ_f(t) + σ_f(t) · W[t, s]

where:
  - μ_f(t)  : cross-sectional mean across stocks at date t  (AR(1) on linear scale)
  - σ_f(t)  : cross-sectional std  across stocks at date t  (AR(1) on log scale)
  - W[t, s] : rank-residual ≈ N(0, 1);  AR(1) in W space captures temporal autocorrelation
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from datagan.spec import AR1Spec, CrossSectionalDynamicsSpec

# AR(1) phi is clipped to this range to guarantee stationarity
_PHI_CLIP = 0.999


def fit_ar1(ts: np.ndarray, min_obs: int = 10) -> AR1Spec:
    """Fit an AR(1) model to a 1-D time series with possible NaNs.

    Uses OLS on consecutive (x_{t-1}, x_t) pairs where both are non-NaN.

    Falls back to phi=0, intercept=nanmean(ts) if fewer than *min_obs*
    valid consecutive pairs are available.
    """
    ts = np.asarray(ts, dtype=float)
    x_lag = ts[:-1]
    x_cur = ts[1:]
    valid = ~(np.isnan(x_lag) | np.isnan(x_cur))

    if valid.sum() < min_obs:
        mean_val = float(np.nanmean(ts)) if not np.all(np.isnan(ts)) else 0.0
        return AR1Spec(phi=0.0, intercept=mean_val, sigma_innov=float(np.nanstd(ts)) or 1e-6)

    xl = x_lag[valid]
    xc = x_cur[valid]

    # OLS: [intercept, phi] via least-squares
    A = np.column_stack([np.ones(len(xl)), xl])
    coeffs, _, _, _ = np.linalg.lstsq(A, xc, rcond=None)
    intercept, phi = float(coeffs[0]), float(coeffs[1])

    # Clip phi for stationarity
    phi = float(np.clip(phi, -_PHI_CLIP, _PHI_CLIP))

    residuals = xc - (intercept + phi * xl)
    sigma_innov = float(np.std(residuals)) or 1e-6

    return AR1Spec(phi=phi, intercept=intercept, sigma_innov=sigma_innov)


def simulate_ar1(
    spec: AR1Spec,
    n_steps: int,
    *,
    rng: np.random.Generator,
    x0: float | None = None,
    burnin: int = 0,
) -> np.ndarray:
    """Simulate an AR(1) process: x[t] = intercept + phi * x[t-1] + sigma_innov * eps.

    Parameters
    ----------
    spec:    Fitted AR1Spec.
    n_steps: Number of output steps (after discarding burnin).
    rng:     Random number generator.
    x0:      Initial value; defaults to unconditional mean = intercept / (1 - phi).
    burnin:  Steps to discard before collecting output.
    """
    phi = spec.phi
    intercept = spec.intercept
    sigma = spec.sigma_innov

    unconditional_mean = intercept / (1.0 - phi) if abs(phi) < 1.0 else intercept
    x = unconditional_mean if x0 is None else x0

    total = n_steps + burnin
    out = np.empty(total)
    eps = rng.standard_normal(total)
    for i in range(total):
        x = intercept + phi * x + sigma * eps[i]
        out[i] = x
    return out[burnin:]


def fit_cross_sectional_dynamics(
    z_panel: pd.DataFrame,
    col: str,
    min_obs: int = 10,
) -> CrossSectionalDynamicsSpec:
    """Fit μ_f(t), σ_f(t) AR(1) processes and rank-residual autocorrelation ρ_w.

    Parameters
    ----------
    z_panel:
        Gaussian-transformed panel with a 2-level MultiIndex (date, stock_id).
        Column *col* is used.
    col:
        Column name to process.
    min_obs:
        Minimum observations for AR(1) fit fallback.

    Returns
    -------
    CrossSectionalDynamicsSpec
    """
    series = z_panel[col]

    # --- Cross-sectional mean and std per date ---
    mu_t = series.groupby(level=0).mean()    # index = date
    sig_t = series.groupby(level=0).std()    # index = date

    # Replace zero/NaN std with a small positive value before log
    sig_t = sig_t.ffill().bfill().fillna(1.0)
    sig_t = sig_t.clip(lower=1e-6)

    # --- AR(1) on μ and log(σ) ---
    mu_ar1 = fit_ar1(mu_t.values, min_obs=min_obs)
    log_sigma_ar1 = fit_ar1(np.log(sig_t.values), min_obs=min_obs)

    # --- Rank-residuals W = (Z - μ(t)) / σ(t) ---
    mu_broadcast = series.index.get_level_values(0).map(mu_t)
    sig_broadcast = series.index.get_level_values(0).map(sig_t)
    w_series = (series - mu_broadcast.values) / sig_broadcast.values

    # --- Per-stock lag-1 autocorrelation of W ---
    rho_list: list[float] = []
    w_by_stock = w_series.groupby(level=1)  # group by stock_id
    for _, stock_w in w_by_stock:
        stock_w = stock_w.dropna().values
        if len(stock_w) < max(min_obs, 3):
            continue
        # Lag-1 autocorrelation
        rho = float(np.corrcoef(stock_w[:-1], stock_w[1:])[0, 1])
        if np.isfinite(rho):
            rho_list.append(rho)

    rho_w = float(np.mean(rho_list)) if rho_list else 0.0
    rho_w = float(np.clip(rho_w, -_PHI_CLIP, _PHI_CLIP))

    return CrossSectionalDynamicsSpec(
        col=col,
        mu_ar1=mu_ar1,
        log_sigma_ar1=log_sigma_ar1,
        rho_w=rho_w,
    )


def simulate_cross_sectional_dynamics(
    spec: CrossSectionalDynamicsSpec,
    n_dates: int,
    *,
    rng: np.random.Generator,
    burnin: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate μ_f(t) and σ_f(t) paths for one column.

    Returns
    -------
    mu_path    : shape (n_dates,)
    sigma_path : shape (n_dates,)  — always positive (exponentiated log-scale AR(1))
    """
    mu_path = simulate_ar1(spec.mu_ar1, n_dates, rng=rng, burnin=burnin)
    log_sigma_path = simulate_ar1(spec.log_sigma_ar1, n_dates, rng=rng, burnin=burnin)
    sigma_path = np.exp(log_sigma_path)
    sigma_path = np.clip(sigma_path, 1e-6, None)
    return mu_path, sigma_path
