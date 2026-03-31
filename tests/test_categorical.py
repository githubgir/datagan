"""Tests for categorical column fitting and simulation."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chisquare

from datagan.categorical import fit_categorical, simulate_categorical


@pytest.fixture
def country_series():
    rng = np.random.default_rng(30)
    cats = rng.choice(["US", "UK", "JP", "DE"], size=500, p=[0.4, 0.3, 0.2, 0.1])
    return pd.Series(cats, dtype="object")


def test_fit_categorical_frequencies_sum_to_one(country_series):
    spec = fit_categorical(country_series, "country")
    assert sum(spec.frequencies) == pytest.approx(1.0, abs=1e-9)


def test_fit_categorical_categories(country_series):
    spec = fit_categorical(country_series, "country")
    assert set(spec.categories) == {"DE", "JP", "UK", "US"}


def test_fit_categorical_missing_rate():
    rng = np.random.default_rng(31)
    vals = rng.choice(["A", "B", "C"], size=200)
    s = pd.Series(vals)
    s.iloc[:20] = None  # 10% missing
    spec = fit_categorical(s, "cat")
    assert abs(spec.missing_rate - 0.10) < 0.02


def test_simulate_categorical_temporal_constant():
    """Each stock should have one consistent category across all dates."""
    rng_data = np.random.default_rng(32)
    s = pd.Series(rng_data.choice(["A", "B", "C"], size=300))
    spec = fit_categorical(s, "cat")
    rng = np.random.default_rng(33)

    n_stocks, n_dates = 50, 24
    result = simulate_categorical(spec, n_stocks, n_dates, rng=rng, temporal_constant=True)
    assert len(result) == n_stocks * n_dates

    # Reshape to (n_dates, n_stocks) and check each column is constant
    arr = result.to_numpy().reshape(n_dates, n_stocks)
    for s_idx in range(n_stocks):
        stock_vals = arr[:, s_idx]
        non_nan = stock_vals[stock_vals != None]
        if len(non_nan) > 0:
            assert len(set(non_nan)) == 1, f"Stock {s_idx} has varying categories"


def test_simulate_categorical_frequency_distribution():
    """Simulated category distribution should match fitted frequencies."""
    rng_data = np.random.default_rng(34)
    true_probs = [0.5, 0.3, 0.2]
    vals = rng_data.choice(["X", "Y", "Z"], size=1000, p=true_probs)
    s = pd.Series(vals)
    spec = fit_categorical(s, "cat")
    rng = np.random.default_rng(35)

    # Large simulation for stable chi-square test
    result = simulate_categorical(spec, n_stocks=200, n_dates=100, rng=rng,
                                  temporal_constant=False)
    counts = result.value_counts()
    total = counts.sum()
    # Compare against fitted spec frequencies (not true probs; with 20k samples the
    # chi-square test has high power to detect the small sampling gap between the
    # two, so we compare against what the model actually learned).
    cats = spec.categories  # sorted: ["X", "Y", "Z"]
    expected = [spec.frequencies[cats.index(c)] * total for c in cats]
    observed = [counts.get(c, 0) for c in cats]
    stat, pval = chisquare(observed, expected)
    assert pval > 0.01, f"Chi-square p-value too low: {pval:.4f}"


def test_simulate_categorical_returns_categorical_dtype():
    rng_data = np.random.default_rng(36)
    s = pd.Series(rng_data.choice(["P", "Q"], size=100))
    spec = fit_categorical(s, "x")
    rng = np.random.default_rng(37)
    result = simulate_categorical(spec, n_stocks=10, n_dates=5, rng=rng)
    assert hasattr(result.dtype, "categories"), "Expected CategoricalDtype"
