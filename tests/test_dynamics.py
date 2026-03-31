"""Tests for AR(1) fitting and simulation, and cross-sectional dynamics."""

import numpy as np
import pytest

from datagan.dynamics import fit_ar1, simulate_ar1, fit_cross_sectional_dynamics
from datagan.spec import AR1Spec


def make_ar1_series(phi, intercept, sigma, n, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    x[0] = intercept / (1 - phi) if abs(phi) < 1 else 0.0
    for t in range(1, n):
        x[t] = intercept + phi * x[t - 1] + sigma * rng.standard_normal()
    return x


def test_ar1_fit_recovers_phi():
    """Fitted phi should be within 0.1 of true phi for a long series."""
    ts = make_ar1_series(phi=0.7, intercept=0.1, sigma=0.5, n=2000)
    spec = fit_ar1(ts)
    assert abs(spec.phi - 0.7) < 0.10


def test_ar1_fit_recovers_intercept():
    ts = make_ar1_series(phi=0.5, intercept=2.0, sigma=0.3, n=2000)
    spec = fit_ar1(ts)
    # Intercept from OLS should be close
    assert abs(spec.intercept - 2.0) < 0.5


def test_ar1_fit_stationarity_clip():
    """phi should be clipped to (-0.999, 0.999) even for explosive series."""
    ts = make_ar1_series(phi=0.999, intercept=0.0, sigma=0.1, n=500)
    spec = fit_ar1(ts)
    assert abs(spec.phi) <= 0.999


def test_ar1_fit_fallback_on_few_obs():
    """Short series falls back to phi=0."""
    ts = np.array([1.0, 2.0, np.nan, np.nan, np.nan])
    spec = fit_ar1(ts, min_obs=10)
    assert spec.phi == 0.0


def test_ar1_fit_handles_nan():
    ts = make_ar1_series(phi=0.6, intercept=0.0, sigma=0.5, n=500)
    ts[::10] = np.nan  # introduce 10% NaN
    spec = fit_ar1(ts)
    assert np.isfinite(spec.phi)
    assert abs(spec.phi) <= 0.999


def test_simulate_ar1_length():
    spec = AR1Spec(phi=0.8, intercept=0.05, sigma_innov=0.3)
    rng = np.random.default_rng(5)
    out = simulate_ar1(spec, n_steps=120, rng=rng)
    assert len(out) == 120


def test_simulate_ar1_stationarity():
    """Long simulation mean should be close to unconditional mean."""
    phi, intercept, sigma = 0.8, 1.0, 0.5
    spec = AR1Spec(phi=phi, intercept=intercept, sigma_innov=sigma)
    rng = np.random.default_rng(6)
    out = simulate_ar1(spec, n_steps=5000, rng=rng, burnin=100)
    unconditional_mean = intercept / (1 - phi)
    assert abs(out.mean() - unconditional_mean) < 0.15


def test_simulate_ar1_burnin():
    """Burn-in should be discarded; output length equals n_steps."""
    spec = AR1Spec(phi=0.9, intercept=0.0, sigma_innov=1.0)
    rng = np.random.default_rng(7)
    out = simulate_ar1(spec, n_steps=50, rng=rng, burnin=200)
    assert len(out) == 50


def test_cross_sectional_dynamics_fit(small_panel_df):
    """Cross-sectional dynamics fit should run and return valid spec."""
    import pandas as pd
    from datagan.marginals import fit_marginal, to_gaussian

    col = "value"
    m = fit_marginal(small_panel_df[col].values, n_knots=100)
    m.col = col
    z = to_gaussian(small_panel_df[col].values, m)
    z_df = pd.DataFrame({col: z}, index=small_panel_df.index)

    dyn = fit_cross_sectional_dynamics(z_df, col)
    assert -1.0 <= dyn.rho_w <= 1.0
    assert abs(dyn.mu_ar1.phi) <= 0.999
    assert abs(dyn.log_sigma_ar1.phi) <= 0.999
    assert dyn.log_sigma_ar1.sigma_innov > 0
