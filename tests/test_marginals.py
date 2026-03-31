"""Tests for empirical CDF fitting and quantile normalization."""

import numpy as np
import pytest
from scipy.stats import kstest, norm

from datagan.marginals import fit_marginal, to_gaussian, from_gaussian
from datagan.spec import MarginalSpec


@pytest.fixture
def lognormal_marginal():
    rng = np.random.default_rng(1)
    values = rng.lognormal(mean=0, sigma=0.5, size=2000)
    m = fit_marginal(values, n_knots=200)
    m.col = "value"
    return m, values


def test_fit_marginal_knot_count():
    rng = np.random.default_rng(2)
    values = rng.normal(size=500)
    m = fit_marginal(values, n_knots=100)
    assert len(m.quantile_x) == 100
    assert len(m.quantile_y) == 100


def test_fit_marginal_quantile_y_range():
    rng = np.random.default_rng(3)
    values = rng.exponential(size=1000)
    m = fit_marginal(values, n_knots=50)
    assert all(0 < q < 1 for q in m.quantile_y)
    assert m.quantile_y[0] < m.quantile_y[-1]


def test_to_gaussian_is_approximately_normal(lognormal_marginal):
    m, values = lognormal_marginal
    z = to_gaussian(values, m)
    # Remove NaN (none expected here)
    z = z[~np.isnan(z)]
    # KS test against standard normal
    stat, pvalue = kstest(z, "norm")
    assert pvalue > 0.01, f"KS p-value too low: {pvalue:.4f}"


def test_roundtrip_recovers_values(lognormal_marginal):
    m, values = lognormal_marginal
    z = to_gaussian(values, m)
    recovered = from_gaussian(z, m)
    # Interior values (within stored quantile range) should round-trip closely.
    # Tail values beyond the quantile grid are clipped by design.
    valid = ~np.isnan(z)
    qx = np.asarray(m.quantile_x)
    interior = valid & (values >= qx[0]) & (values <= qx[-1])
    np.testing.assert_allclose(recovered[interior], values[interior], rtol=0.05)
    # Overall: at least 98% of values should round-trip within 10%
    all_valid = recovered[valid]
    orig_valid = values[valid]
    rel_err = np.abs(all_valid - orig_valid) / (np.abs(orig_valid) + 1e-10)
    frac_ok = (rel_err < 0.10).mean()
    assert frac_ok >= 0.98, f"Only {frac_ok:.1%} of values round-tripped within 10%"


def test_nan_propagation():
    rng = np.random.default_rng(4)
    values = rng.normal(size=200)
    m = fit_marginal(values, n_knots=100)
    m.col = "x"
    values_with_nan = values.copy()
    values_with_nan[[5, 10, 99]] = np.nan

    z = to_gaussian(values_with_nan, m)
    assert np.isnan(z[5])
    assert np.isnan(z[10])
    assert np.isnan(z[99])
    assert not np.isnan(z[0])

    recovered = from_gaussian(z, m)
    assert np.isnan(recovered[5])
    assert np.isnan(recovered[10])


def test_constant_column():
    """A constant column should not raise; output should be near-constant."""
    values = np.full(100, 3.14)
    m = fit_marginal(values, n_knots=50)
    m.col = "const"
    z = to_gaussian(values, m)
    # All z values should be finite (not inf/nan)
    assert np.all(np.isfinite(z))


def test_all_nan_column():
    values = np.full(100, np.nan)
    m = fit_marginal(values, n_knots=50)
    m.col = "allnan"
    z = to_gaussian(values, m)
    assert np.all(np.isnan(z))


def test_from_gaussian_clips_to_range(lognormal_marginal):
    m, _ = lognormal_marginal
    z_extreme = np.array([-100.0, 0.0, 100.0])
    recovered = from_gaussian(z_extreme, m)
    # Should not produce inf or nan
    assert np.all(np.isfinite(recovered))
    # Should be clipped to observed range
    x = np.asarray(m.quantile_x)
    assert recovered[0] >= x[0] - 1e-10
    assert recovered[2] <= x[-1] + 1e-10
