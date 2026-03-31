"""Tests for factor correlation matrix estimation and sampling."""

import numpy as np
import pandas as pd
import pytest

from datagan.correlation import fit_factor_correlation, sample_correlated_normals
from datagan.utils import safe_cholesky


def make_correlated_panel(corr, n_obs=2000, seed=10):
    """Generate a panel with known factor correlations."""
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(corr)
    z = rng.standard_normal((n_obs, len(corr)))
    data = z @ L.T
    cols = [f"f{i}" for i in range(len(corr))]
    df = pd.DataFrame(data, columns=cols)
    return df, cols


def test_fit_factor_correlation_identity():
    """Independent columns should produce near-identity correlation matrix."""
    rng = np.random.default_rng(11)
    n_cols = 5
    n_obs = 3000
    data = pd.DataFrame(rng.standard_normal((n_obs, n_cols)),
                        columns=[f"f{i}" for i in range(n_cols)])
    # Need MultiIndex for the function
    idx = pd.MultiIndex.from_product(
        [range(100), range(30)], names=["date", "stock_id"]
    )
    data.index = idx
    corr, L = fit_factor_correlation(data, [f"f{i}" for i in range(n_cols)])
    np.testing.assert_allclose(np.diag(corr), np.ones(n_cols))
    # Off-diagonal should be close to 0
    off_diag = corr[np.triu_indices(n_cols, k=1)]
    assert np.all(np.abs(off_diag) < 0.15)


def test_fit_factor_correlation_known_structure():
    """Should recover approximate correlation structure."""
    true_corr = np.array([[1.0, 0.7, 0.3],
                          [0.7, 1.0, 0.5],
                          [0.3, 0.5, 1.0]])
    df, cols = make_correlated_panel(true_corr, n_obs=5000)
    # Wrap in MultiIndex
    idx = pd.MultiIndex.from_product(
        [range(500), range(10)], names=["date", "stock_id"]
    )
    df.index = idx
    corr, L = fit_factor_correlation(df, cols, shrinkage="none")
    np.testing.assert_allclose(corr, true_corr, atol=0.08)


def test_cholesky_is_lower_triangular():
    corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    L = safe_cholesky(corr)
    assert L[0, 1] == pytest.approx(0.0, abs=1e-10)  # upper triangle is zero


def test_sample_correlated_normals_shape():
    corr = np.array([[1.0, 0.6], [0.6, 1.0]])
    L = safe_cholesky(corr)
    rng = np.random.default_rng(12)
    samples = sample_correlated_normals(L, n_stocks=500, rng=rng)
    assert samples.shape == (500, 2)


def test_sample_correlated_normals_covariance():
    """Sample covariance should approximate the target correlation for large n."""
    corr = np.array([[1.0, 0.8], [0.8, 1.0]])
    L = safe_cholesky(corr)
    rng = np.random.default_rng(13)
    samples = sample_correlated_normals(L, n_stocks=10000, rng=rng)
    est_corr = np.corrcoef(samples.T)
    np.testing.assert_allclose(est_corr, corr, atol=0.05)


def test_safe_cholesky_near_singular():
    """safe_cholesky should succeed on a near-singular matrix via jitter."""
    # Almost singular: eigenvalues very close to 0
    corr = np.array([[1.0, 0.9999], [0.9999, 1.0]])
    L = safe_cholesky(corr)
    reconstructed = L @ L.T
    np.testing.assert_allclose(reconstructed, corr, atol=1e-3)
