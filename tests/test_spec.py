"""Tests for ModelSpec serialization (JSON and pickle round-trips)."""

import json
import pickle
import tempfile
from pathlib import Path

import pytest
import datagan as dg


def test_json_roundtrip(fitted_spec, tmp_path):
    path = tmp_path / "spec.json"
    dg.to_json(fitted_spec, path)
    spec2 = dg.from_json(path)

    assert spec2.version == fitted_spec.version
    assert spec2.mode == fitted_spec.mode
    assert spec2.float_cols == fitted_spec.float_cols
    assert spec2.categorical_cols == fitted_spec.categorical_cols
    assert spec2.n_stocks_fit == fitted_spec.n_stocks_fit
    assert spec2.n_dates_fit == fitted_spec.n_dates_fit
    assert spec2.dates_fit == fitted_spec.dates_fit
    assert spec2.float_col_order == fitted_spec.float_col_order


def test_json_roundtrip_marginals(fitted_spec, tmp_path):
    path = tmp_path / "spec.json"
    dg.to_json(fitted_spec, path)
    spec2 = dg.from_json(path)

    for col in fitted_spec.float_cols:
        assert col in spec2.marginals
        assert spec2.marginals[col].quantile_x == pytest.approx(
            fitted_spec.marginals[col].quantile_x, rel=1e-6
        )
        assert spec2.marginals[col].quantile_y == pytest.approx(
            fitted_spec.marginals[col].quantile_y, rel=1e-6
        )


def test_json_roundtrip_dynamics(fitted_spec, tmp_path):
    path = tmp_path / "spec.json"
    dg.to_json(fitted_spec, path)
    spec2 = dg.from_json(path)

    for col in fitted_spec.float_cols:
        d1 = fitted_spec.dynamics[col]
        d2 = spec2.dynamics[col]
        assert d2.rho_w == pytest.approx(d1.rho_w, abs=1e-10)
        assert d2.mu_ar1.phi == pytest.approx(d1.mu_ar1.phi, abs=1e-10)
        assert d2.log_sigma_ar1.phi == pytest.approx(d1.log_sigma_ar1.phi, abs=1e-10)


def test_json_roundtrip_factor_corr(fitted_spec, tmp_path):
    path = tmp_path / "spec.json"
    dg.to_json(fitted_spec, path)
    spec2 = dg.from_json(path)
    import numpy as np
    np.testing.assert_allclose(spec2.factor_corr, fitted_spec.factor_corr, atol=1e-10)


def test_to_dict_from_dict_roundtrip(fitted_spec):
    d = dg.to_dict(fitted_spec)
    assert isinstance(d, dict)
    spec2 = dg.from_dict(d)
    assert spec2.float_cols == fitted_spec.float_cols
    assert spec2.categorical_cols == fitted_spec.categorical_cols


def test_pickle_roundtrip(fitted_spec):
    blob = pickle.dumps(fitted_spec)
    spec2 = pickle.loads(blob)
    assert spec2.float_cols == fitted_spec.float_cols
    assert spec2.n_dates_fit == fitted_spec.n_dates_fit


def test_json_is_valid_json(fitted_spec, tmp_path):
    path = tmp_path / "spec.json"
    dg.to_json(fitted_spec, path)
    # Should parse without error
    with open(path) as f:
        data = json.load(f)
    assert "version" in data
    assert "mode" in data


def test_passthrough_json_roundtrip(fitted_spec_passthrough, tmp_path):
    path = tmp_path / "spec_pt.json"
    dg.to_json(fitted_spec_passthrough, path)
    spec2 = dg.from_json(path)
    assert spec2.mode == "passthrough"
    assert spec2.passthrough_data is not None
    assert spec2.float_cols == fitted_spec_passthrough.float_cols
