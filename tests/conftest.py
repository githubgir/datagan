"""Shared test fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import datagan as dg


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(42)


@pytest.fixture(scope="session")
def small_panel_df():
    """30 stocks × 24 monthly dates × 5 float cols + 2 categorical cols.

    Float distributions are intentionally non-Gaussian (log-normal, skewed)
    with some missing values.
    """
    rng = np.random.default_rng(0)
    n_stocks = 30
    n_dates = 24
    dates = pd.date_range("2010-01-01", periods=n_dates, freq="MS")
    stocks = np.arange(n_stocks)
    index = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_id"])
    n = len(index)

    data = {
        "value":    np.exp(rng.normal(0, 0.5, n)),          # log-normal
        "momentum": rng.normal(0, 1, n),                    # Gaussian
        "size":     rng.exponential(1, n),                  # exponential (right-skewed)
        "bp":       rng.standard_t(df=4, size=n),           # fat-tailed
        "vol":      np.abs(rng.normal(0, 0.3, n)),          # half-normal
    }
    # Introduce ~10% missing for 'bp' and ~5% for 'vol'
    mask_bp = rng.random(n) < 0.10
    data["bp"][mask_bp] = np.nan
    mask_vol = rng.random(n) < 0.05
    data["vol"][mask_vol] = np.nan

    # Categorical columns
    countries = rng.choice(["US", "UK", "JP", "DE"], size=n_stocks, p=[0.4, 0.25, 0.2, 0.15])
    sectors = rng.choice(["Tech", "Finance", "Health", "Energy"], size=n_stocks)
    # Tile so each stock keeps its country/sector across dates
    data["country"] = np.tile(countries, n_dates)
    data["sector"] = np.tile(sectors, n_dates)

    return pd.DataFrame(data, index=index)


@pytest.fixture(scope="session")
def fitted_spec(small_panel_df):
    return dg.fit(small_panel_df, random_state=42)


@pytest.fixture(scope="session")
def fitted_spec_passthrough(small_panel_df):
    return dg.fit(small_panel_df, mode="passthrough")
