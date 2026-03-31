"""End-to-end tests for the fit() function."""

import numpy as np
import pandas as pd
import pytest

import datagan as dg
from datagan.spec import ModelSpec


def test_fit_returns_model_spec(small_panel_df):
    spec = dg.fit(small_panel_df, random_state=0)
    assert isinstance(spec, ModelSpec)


def test_fit_float_cols_populated(small_panel_df, fitted_spec):
    assert set(fitted_spec.float_cols) == {"value", "momentum", "size", "bp", "vol"}


def test_fit_categorical_cols_populated(small_panel_df, fitted_spec):
    assert set(fitted_spec.categorical_cols) == {"country", "sector"}


def test_fit_marginals_for_all_float_cols(fitted_spec):
    for col in fitted_spec.float_cols:
        assert col in fitted_spec.marginals
        m = fitted_spec.marginals[col]
        assert len(m.quantile_x) > 0
        assert len(m.quantile_x) == len(m.quantile_y)


def test_fit_dynamics_for_all_float_cols(fitted_spec):
    for col in fitted_spec.float_cols:
        assert col in fitted_spec.dynamics
        d = fitted_spec.dynamics[col]
        assert abs(d.mu_ar1.phi) <= 0.999
        assert abs(d.log_sigma_ar1.phi) <= 0.999
        assert -1.0 <= d.rho_w <= 1.0


def test_fit_factor_corr_shape(fitted_spec):
    n = len(fitted_spec.float_cols)
    assert len(fitted_spec.factor_corr) == n
    assert all(len(row) == n for row in fitted_spec.factor_corr)
    # Diagonal should be 1
    for i in range(n):
        assert fitted_spec.factor_corr[i][i] == pytest.approx(1.0, abs=1e-6)


def test_fit_missing_rates(fitted_spec):
    assert "bp" in fitted_spec.missing
    assert "vol" in fitted_spec.missing
    # bp has ~10% missing; vol has ~5% missing
    assert fitted_spec.missing["bp"].rate > 0.0
    assert fitted_spec.missing["vol"].rate > 0.0


def test_fit_categoricals(fitted_spec):
    for col in ["country", "sector"]:
        assert col in fitted_spec.categoricals
        spec = fitted_spec.categoricals[col]
        assert abs(sum(spec.frequencies) - 1.0) < 1e-9
        assert len(spec.categories) > 0


def test_fit_version_set(fitted_spec):
    assert fitted_spec.version != ""


def test_fit_n_dates_n_stocks(small_panel_df, fitted_spec):
    n_dates = small_panel_df.index.get_level_values(0).nunique()
    n_stocks = small_panel_df.index.get_level_values(1).nunique()
    assert fitted_spec.n_dates_fit == n_dates
    assert fitted_spec.n_stocks_fit == n_stocks


def test_fit_explicit_column_assignment(small_panel_df):
    spec = dg.fit(
        small_panel_df,
        float_cols=["value", "momentum"],
        categorical_cols=["country"],
        random_state=1,
    )
    assert spec.float_cols == ["value", "momentum"]
    assert spec.categorical_cols == ["country"]


def test_fit_invalid_multiindex():
    df = pd.DataFrame({"x": [1, 2, 3]})
    with pytest.raises(ValueError, match="MultiIndex"):
        dg.fit(df)


def test_fit_overlapping_columns(small_panel_df):
    with pytest.raises(ValueError, match="both"):
        dg.fit(small_panel_df, float_cols=["value"], categorical_cols=["value"])


def test_fit_passthrough_mode(small_panel_df):
    spec = dg.fit(small_panel_df, mode="passthrough")
    assert spec.mode == "passthrough"
    assert spec.passthrough_data is not None
    assert "data" in spec.passthrough_data


def test_fit_unknown_mode(small_panel_df):
    with pytest.raises(ValueError, match="Unknown mode"):
        dg.fit(small_panel_df, mode="magic")
