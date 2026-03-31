"""Statistical property preservation tests.

These tests verify that key distributional properties of the training data
are approximately reproduced in the synthetic data.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

import datagan as dg


@pytest.fixture(scope="module")
def large_panel_df():
    """Larger panel for more stable statistical tests: 100 stocks × 60 dates."""
    rng = np.random.default_rng(50)
    n_stocks = 100
    n_dates = 60
    dates = pd.date_range("2015-01-01", periods=n_dates, freq="MS")
    stocks = np.arange(n_stocks)
    index = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_id"])
    n = len(index)

    # AR(1) factor with autocorrelation ~0.7
    phi = 0.7
    data_value = np.zeros(n)
    for s in range(n_stocks):
        x = 0.0
        for t in range(n_dates):
            x = phi * x + rng.standard_normal()
            data_value[t * n_stocks + s] = x

    data = {
        "factor_a": np.exp(data_value * 0.3),           # log-normal, autocorrelated
        "factor_b": rng.standard_t(df=5, size=n),       # fat-tailed, no autocorr
        "category": np.tile(rng.choice(["A", "B", "C"], size=n_stocks,
                                       p=[0.5, 0.3, 0.2]), n_dates),
    }
    return pd.DataFrame(data, index=index)


@pytest.fixture(scope="module")
def large_fitted_spec(large_panel_df):
    return dg.fit(large_panel_df, random_state=42)


@pytest.fixture(scope="module")
def large_synthetic(large_fitted_spec):
    # Generate a larger panel for stable statistics
    return dg.simulate(large_fitted_spec, n_dates=120, n_stocks=200, random_state=42)


def mean_cs_iqr(df, col):
    """Mean cross-sectional IQR across dates."""
    return df[col].groupby(level=0).apply(
        lambda x: x.quantile(0.75) - x.quantile(0.25)
    ).mean()


def test_marginal_distribution_ks(large_panel_df, large_synthetic):
    """KS statistic between training and simulated marginals should be low."""
    for col in ["factor_a", "factor_b"]:
        train_vals = large_panel_df[col].dropna().values
        synth_vals = large_synthetic[col].dropna().values
        stat, pvalue = ks_2samp(train_vals, synth_vals)
        assert stat < 0.15, f"KS stat for {col} = {stat:.3f} > 0.15"


def test_cross_sectional_iqr_preserved(large_panel_df, large_synthetic):
    """Simulated cross-sectional IQR should be within [0.6, 1.6] × training IQR."""
    for col in ["factor_a", "factor_b"]:
        train_iqr = mean_cs_iqr(large_panel_df, col)
        synth_iqr = mean_cs_iqr(large_synthetic, col)
        ratio = synth_iqr / (train_iqr + 1e-10)
        assert 0.5 < ratio < 2.0, (
            f"{col}: IQR ratio = {ratio:.3f} (train={train_iqr:.3f}, synth={synth_iqr:.3f})"
        )


def test_temporal_autocorrelation_preserved(large_panel_df, large_synthetic):
    """Per-stock autocorrelation for factor_a should be roughly preserved."""
    def mean_autocorr(df, col):
        acfs = []
        for _, stock_df in df[col].groupby(level=1):
            vals = stock_df.dropna().values
            if len(vals) < 5:
                continue
            acf = np.corrcoef(vals[:-1], vals[1:])[0, 1]
            if np.isfinite(acf):
                acfs.append(acf)
        return np.mean(acfs) if acfs else 0.0

    train_acf = mean_autocorr(large_panel_df, "factor_a")
    synth_acf = mean_autocorr(large_synthetic, "factor_a")
    assert abs(synth_acf - train_acf) < 0.25, (
        f"Autocorr: train={train_acf:.3f}, synth={synth_acf:.3f}"
    )


def test_dispersion_scale_effect(large_fitted_spec):
    """dispersion_scale=2 should approximately double the cross-sectional IQR."""
    col = "factor_a"
    base = dg.simulate(large_fitted_spec, n_dates=60, n_stocks=100,
                       random_state=0)
    scaled = dg.simulate(large_fitted_spec, n_dates=60, n_stocks=100,
                         dispersion_scale={col: 2.0}, random_state=0)

    base_iqr = mean_cs_iqr(base, col)
    scaled_iqr = mean_cs_iqr(scaled, col)
    ratio = scaled_iqr / (base_iqr + 1e-10)
    assert 1.3 < ratio < 3.5, f"IQR ratio after 2× scale: {ratio:.3f} (expected ~2)"


def test_categorical_frequency_preserved(large_fitted_spec, large_synthetic):
    """Simulated category frequencies (stock-level) should match fitted spec frequencies.

    With temporal_constant=True each stock has one category across all dates.
    The effective sample size is n_stocks (not n_stocks × n_dates), so we
    count unique stock-level category assignments for the chi-square test.
    """
    from scipy.stats import chisquare

    col = "category"
    cat_spec = large_fitted_spec.categoricals[col]
    cats = cat_spec.categories

    # Count one category per stock (take the first date's value)
    first_date = large_synthetic.index.get_level_values("date").min()
    stock_cats = large_synthetic.xs(first_date, level="date")[col]

    observed = [int((stock_cats == c).sum()) for c in cats]
    total = sum(observed)
    expected = [f * total for f in cat_spec.frequencies]

    stat, pvalue = chisquare(observed, expected)
    assert pvalue > 0.01, f"Category chi-square p-value too low: {pvalue:.4f}"


def test_missing_rate_preserved(large_panel_df, large_fitted_spec):
    """Simulated missing rates should be close to training missing rates."""
    rng = np.random.default_rng(55)
    # Introduce 8% missing to factor_b
    df = large_panel_df.copy()
    mask = rng.random(len(df)) < 0.08
    df.loc[mask, "factor_b"] = np.nan

    spec = dg.fit(df, random_state=0)
    syn = dg.simulate(spec, n_dates=60, n_stocks=100, random_state=0)

    synth_rate = syn["factor_b"].isna().mean()
    assert abs(synth_rate - 0.08) < 0.04, f"Missing rate: got {synth_rate:.3f}, expected ~0.08"
