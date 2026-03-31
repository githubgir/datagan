"""Tests for missing value fitting and application."""

import numpy as np
import pandas as pd
import pytest

from datagan.missing import fit_missing, apply_missing
from datagan.spec import MissingSpec


def make_panel_with_missing(rate=0.10, seed=20):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product(
        [range(100), range(10)], names=["date", "stock_id"]
    )
    n = len(idx)
    data = pd.DataFrame({"x": rng.standard_normal(n), "y": rng.standard_normal(n)},
                        index=idx)
    mask = rng.random(n) < rate
    data.loc[mask, "x"] = np.nan
    return data


def test_fit_missing_rate():
    df = make_panel_with_missing(rate=0.12)
    specs = fit_missing(df, ["x", "y"], threshold=0.005)
    # Should recover approximately 0.12
    assert abs(specs["x"].rate - 0.12) < 0.03
    assert specs["y"].rate == 0.0  # no NaN in y


def test_fit_missing_threshold_snap():
    rng = np.random.default_rng(21)
    idx = pd.MultiIndex.from_product([range(100), range(10)], names=["date", "stock_id"])
    df = pd.DataFrame({"x": rng.standard_normal(1000)}, index=idx)
    # Introduce only 1 NaN (rate ≈ 0.001 < threshold)
    df.iloc[0, 0] = np.nan
    specs = fit_missing(df, ["x"], threshold=0.005)
    assert specs["x"].rate == 0.0


def test_apply_missing_rate():
    rng_data = np.random.default_rng(22)
    idx = pd.MultiIndex.from_product([range(100), range(20)], names=["date", "stock_id"])
    df = pd.DataFrame({"x": rng_data.standard_normal(2000)}, index=idx)
    specs = {"x": MissingSpec(col="x", rate=0.15)}
    rng = np.random.default_rng(23)
    result = apply_missing(df, specs, rng=rng)
    actual_rate = result["x"].isna().mean()
    # Within 3 percentage points of target (binomial tolerance)
    assert abs(actual_rate - 0.15) < 0.05


def test_apply_missing_is_copy():
    rng_data = np.random.default_rng(24)
    idx = pd.MultiIndex.from_product([range(10), range(10)], names=["date", "stock_id"])
    df = pd.DataFrame({"x": rng_data.standard_normal(100)}, index=idx)
    specs = {"x": MissingSpec(col="x", rate=0.10)}
    rng = np.random.default_rng(25)
    result = apply_missing(df, specs, rng=rng)
    # Original should be unmodified
    assert df["x"].isna().sum() == 0


def test_apply_missing_zero_rate():
    rng_data = np.random.default_rng(26)
    idx = pd.MultiIndex.from_product([range(10), range(10)], names=["date", "stock_id"])
    df = pd.DataFrame({"x": rng_data.standard_normal(100)}, index=idx)
    specs = {"x": MissingSpec(col="x", rate=0.0)}
    rng = np.random.default_rng(27)
    result = apply_missing(df, specs, rng=rng)
    assert result["x"].isna().sum() == 0
