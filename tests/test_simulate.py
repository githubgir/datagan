"""End-to-end tests for the simulate() function."""

import numpy as np
import pandas as pd
import pytest

import datagan as dg


def test_simulate_returns_dataframe(fitted_spec):
    syn = dg.simulate(fitted_spec, n_dates=12, n_stocks=20, random_state=0)
    assert isinstance(syn, pd.DataFrame)


def test_simulate_shape(fitted_spec):
    n_dates, n_stocks = 12, 20
    syn = dg.simulate(fitted_spec, n_dates=n_dates, n_stocks=n_stocks, random_state=1)
    assert syn.shape == (n_dates * n_stocks, len(fitted_spec.float_cols) + len(fitted_spec.categorical_cols))


def test_simulate_multiindex(fitted_spec):
    syn = dg.simulate(fitted_spec, n_dates=6, n_stocks=10, random_state=2)
    assert isinstance(syn.index, pd.MultiIndex)
    assert syn.index.nlevels == 2
    assert syn.index.names == ["date", "stock_id"]


def test_simulate_stock_ids_are_integers(fitted_spec):
    syn = dg.simulate(fitted_spec, n_dates=6, n_stocks=10, random_state=3)
    stock_ids = syn.index.get_level_values("stock_id").unique()
    assert set(stock_ids) == set(range(10))


def test_simulate_date_range(fitted_spec):
    syn = dg.simulate(fitted_spec, n_dates=6, n_stocks=5, date_freq="MS", random_state=4)
    dates = syn.index.get_level_values("date").unique()
    assert len(dates) == 6
    # Dates should be evenly spaced (monthly)
    diffs = pd.Series(dates).diff().dropna()
    assert all(d.days > 25 for d in diffs)


def test_simulate_custom_start_date(fitted_spec):
    syn = dg.simulate(fitted_spec, n_dates=3, n_stocks=5,
                      start_date="2030-01-01", random_state=5)
    first_date = syn.index.get_level_values("date").min()
    assert first_date == pd.Timestamp("2030-01-01")


def test_simulate_float_columns_exist(fitted_spec):
    syn = dg.simulate(fitted_spec, n_dates=6, n_stocks=10, random_state=6)
    for col in fitted_spec.float_cols:
        assert col in syn.columns


def test_simulate_categorical_columns_exist(fitted_spec):
    syn = dg.simulate(fitted_spec, n_dates=6, n_stocks=10, random_state=7)
    for col in fitted_spec.categorical_cols:
        assert col in syn.columns


def test_simulate_categorical_values_in_training_set(fitted_spec, small_panel_df):
    syn = dg.simulate(fitted_spec, n_dates=6, n_stocks=10, random_state=8)
    for col in fitted_spec.categorical_cols:
        training_cats = set(small_panel_df[col].dropna().unique())
        syn_cats = set(syn[col].dropna().unique())
        assert syn_cats.issubset(training_cats), f"Unexpected categories in {col}: {syn_cats - training_cats}"


def test_simulate_dispersion_scale_increases_spread(fitted_spec):
    """dispersion_scale > 1 should increase cross-sectional IQR."""
    col = "value"
    n_dates, n_stocks = 24, 100

    syn_normal = dg.simulate(fitted_spec, n_dates=n_dates, n_stocks=n_stocks,
                              random_state=9)
    syn_wide = dg.simulate(fitted_spec, n_dates=n_dates, n_stocks=n_stocks,
                           dispersion_scale={col: 3.0}, random_state=9)

    def mean_cs_iqr(df, c):
        return df[c].groupby(level=0).apply(lambda x: x.quantile(0.75) - x.quantile(0.25)).mean()

    iqr_normal = mean_cs_iqr(syn_normal, col)
    iqr_wide = mean_cs_iqr(syn_wide, col)
    assert iqr_wide > iqr_normal * 1.5, f"Wide IQR {iqr_wide:.3f} should be much > normal {iqr_normal:.3f}"


def test_simulate_dispersion_scale_decreases_spread(fitted_spec):
    col = "value"
    n_dates, n_stocks = 24, 100

    syn_normal = dg.simulate(fitted_spec, n_dates=n_dates, n_stocks=n_stocks, random_state=10)
    syn_narrow = dg.simulate(fitted_spec, n_dates=n_dates, n_stocks=n_stocks,
                             dispersion_scale={col: 0.2}, random_state=10)

    def mean_cs_iqr(df, c):
        return df[c].groupby(level=0).apply(lambda x: x.quantile(0.75) - x.quantile(0.25)).mean()

    iqr_normal = mean_cs_iqr(syn_normal, col)
    iqr_narrow = mean_cs_iqr(syn_narrow, col)
    assert iqr_narrow < iqr_normal * 0.8


def test_simulate_invalid_dispersion_scale_column(fitted_spec):
    with pytest.raises(ValueError, match="unknown column"):
        dg.simulate(fitted_spec, n_dates=6, n_stocks=10, dispersion_scale={"nonexistent": 1.5})


def test_simulate_invalid_dispersion_scale_value(fitted_spec):
    col = fitted_spec.float_cols[0]
    with pytest.raises(ValueError, match="> 0"):
        dg.simulate(fitted_spec, n_dates=6, n_stocks=10, dispersion_scale={col: 0.0})


def test_simulate_passthrough_mode(fitted_spec_passthrough):
    syn = dg.simulate(fitted_spec_passthrough, n_dates=12, n_stocks=20, random_state=11)
    assert isinstance(syn, pd.DataFrame)
    assert syn.shape[0] == 12 * 20


def test_simulate_passthrough_jitter(fitted_spec_passthrough):
    """Jitter > 0 should produce slightly different results than jitter=0."""
    col = "value"
    syn1 = dg.simulate(fitted_spec_passthrough, n_dates=12, n_stocks=20,
                       jitter_scale={col: 0.0}, random_state=12)
    syn2 = dg.simulate(fitted_spec_passthrough, n_dates=12, n_stocks=20,
                       jitter_scale={col: 0.5}, random_state=12)
    # With the same seed the row resampling is identical, but float values differ after jitter
    assert not syn1[col].equals(syn2[col])


def test_simulate_reproducibility(fitted_spec):
    syn1 = dg.simulate(fitted_spec, n_dates=6, n_stocks=10, random_state=99)
    syn2 = dg.simulate(fitted_spec, n_dates=6, n_stocks=10, random_state=99)
    pd.testing.assert_frame_equal(syn1, syn2)
