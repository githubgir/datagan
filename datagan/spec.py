"""ModelSpec — the serializable data contract between fit() and simulate().

All fields are JSON-compatible (lists instead of numpy arrays).
Use to_json / from_json for file I/O; pickle also works natively on the dataclass.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Literal


# ---------------------------------------------------------------------------
# Nested specs
# ---------------------------------------------------------------------------

@dataclass
class AR1Spec:
    """Parameters of a fitted AR(1) process: x[t] = intercept + phi*x[t-1] + sigma_innov*eps."""
    phi: float           # AR(1) coefficient, clipped to (-0.999, 0.999)
    intercept: float     # fitted intercept
    sigma_innov: float   # innovation std-dev (std of residuals)


@dataclass
class MarginalSpec:
    """Empirical CDF for one continuous column stored as a quantile grid."""
    col: str
    quantile_x: list[float]   # factor values at n_knots evenly-spaced quantile levels
    quantile_y: list[float]   # corresponding uniform quantile levels in (0, 1)
    # Mapping: ECDF(quantile_x[i]) ≈ quantile_y[i]


@dataclass
class CrossSectionalDynamicsSpec:
    """Per-column dynamics: cross-sectional mean/dispersion AR(1) + rank-residual autocorr."""
    col: str
    mu_ar1: AR1Spec            # AR(1) for cross-sectional mean μ_f(t)
    log_sigma_ar1: AR1Spec     # AR(1) for log(σ_f(t))  — log-scale prevents σ ≤ 0
    rho_w: float               # pooled per-stock lag-1 autocorrelation of rank-residuals W


@dataclass
class MissingSpec:
    """Unconditional missing rate for one continuous column."""
    col: str
    rate: float   # fraction of cells that are NaN; 0.0 means treat as fully observed


@dataclass
class CategoricalSpec:
    """Frequency distribution for one categorical column."""
    col: str
    categories: list[str]     # category labels (sorted for stability)
    frequencies: list[float]  # probability mass; sums to 1.0
    missing_rate: float       # fraction of cells that are NaN


# ---------------------------------------------------------------------------
# Top-level ModelSpec
# ---------------------------------------------------------------------------

@dataclass
class ModelSpec:
    """Complete statistical model fitted from a panel DataFrame.

    Modes
    -----
    "copula"
        Gaussian copula with empirical marginals + AR(1) dynamics.
        All ``marginals``, ``dynamics``, ``factor_corr`` etc. are populated.

    "passthrough"
        Raw-data resampling baseline.  Only ``passthrough_data`` is populated;
        all copula fields are empty.  simulate() bootstraps rows and optionally
        adds Gaussian jitter.

    v2 GAN (future)
        ``mode="gan"`` will dispatch simulate() to a neural-network generator.
        The field ``gan_weights_path`` will point to serialised model weights.
        All v1 fields remain valid as fallback.
        See docs/v2_gan_design.md for the full architecture plan.
    """

    # --- Identity ---
    version: str
    mode: Literal["copula", "passthrough"] = "copula"
    n_stocks_fit: int = 0
    n_dates_fit: int = 0
    dates_fit: list[str] = field(default_factory=list)   # ISO-format date strings

    # --- Column inventory ---
    float_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)

    # --- Per-column marginal specs (copula mode, float only) ---
    marginals: dict[str, MarginalSpec] = field(default_factory=dict)

    # --- Per-column cross-sectional dynamics (copula mode) ---
    dynamics: dict[str, CrossSectionalDynamicsSpec] = field(default_factory=dict)

    # --- Factor correlation (copula mode, float columns only) ---
    factor_corr: list[list[float]] = field(default_factory=list)   # (n_float_cols × n_float_cols)
    float_col_order: list[str] = field(default_factory=list)        # row/col order for factor_corr
    cholesky_L: list[list[float]] = field(default_factory=list)     # lower-triangular Cholesky

    # --- Missing value specs (copula mode, float columns) ---
    missing: dict[str, MissingSpec] = field(default_factory=dict)

    # --- Categorical specs ---
    categoricals: dict[str, CategoricalSpec] = field(default_factory=dict)

    # --- Passthrough mode ---
    passthrough_data: dict[str, Any] | None = None
    # Stores the raw DataFrame as:
    # {"index": [[date_str, stock_id], ...], "columns": [...], "data": [[row values], ...]}

    # --- v2 GAN hook (not yet implemented) ---
    gan_weights_path: str | None = None   # future: path to serialised GAN weights


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def _spec_to_dict(obj: Any) -> Any:
    """Recursively convert dataclass instances to plain dicts / primitives."""
    if isinstance(obj, (AR1Spec, MarginalSpec, CrossSectionalDynamicsSpec,
                        MissingSpec, CategoricalSpec, ModelSpec)):
        return {k: _spec_to_dict(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _spec_to_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_spec_to_dict(v) for v in obj]
    return obj


def to_dict(spec: ModelSpec) -> dict[str, Any]:
    """Convert ModelSpec to a plain Python dict (JSON-safe)."""
    return _spec_to_dict(spec)


def from_dict(d: dict[str, Any]) -> ModelSpec:
    """Reconstruct ModelSpec from a plain dict (e.g. loaded from JSON)."""
    def _ar1(x: dict) -> AR1Spec:
        return AR1Spec(phi=x["phi"], intercept=x["intercept"], sigma_innov=x["sigma_innov"])

    def _marginal(col: str, x: dict) -> MarginalSpec:
        return MarginalSpec(col=col, quantile_x=x["quantile_x"], quantile_y=x["quantile_y"])

    def _cs_dyn(col: str, x: dict) -> CrossSectionalDynamicsSpec:
        return CrossSectionalDynamicsSpec(
            col=col,
            mu_ar1=_ar1(x["mu_ar1"]),
            log_sigma_ar1=_ar1(x["log_sigma_ar1"]),
            rho_w=x["rho_w"],
        )

    def _missing(col: str, x: dict) -> MissingSpec:
        return MissingSpec(col=col, rate=x["rate"])

    def _categorical(col: str, x: dict) -> CategoricalSpec:
        return CategoricalSpec(
            col=col,
            categories=x["categories"],
            frequencies=x["frequencies"],
            missing_rate=x["missing_rate"],
        )

    marginals = {col: _marginal(col, v) for col, v in d.get("marginals", {}).items()}
    dynamics = {col: _cs_dyn(col, v) for col, v in d.get("dynamics", {}).items()}
    missing = {col: _missing(col, v) for col, v in d.get("missing", {}).items()}
    categoricals = {col: _categorical(col, v) for col, v in d.get("categoricals", {}).items()}

    return ModelSpec(
        version=d["version"],
        mode=d.get("mode", "copula"),
        n_stocks_fit=d.get("n_stocks_fit", 0),
        n_dates_fit=d.get("n_dates_fit", 0),
        dates_fit=d.get("dates_fit", []),
        float_cols=d.get("float_cols", []),
        categorical_cols=d.get("categorical_cols", []),
        marginals=marginals,
        dynamics=dynamics,
        factor_corr=d.get("factor_corr", []),
        float_col_order=d.get("float_col_order", []),
        cholesky_L=d.get("cholesky_L", []),
        missing=missing,
        categoricals=categoricals,
        passthrough_data=d.get("passthrough_data"),
        gan_weights_path=d.get("gan_weights_path"),
    )


def to_json(spec: ModelSpec, path: str | Path) -> None:
    """Serialize ModelSpec to a JSON file."""
    Path(path).write_text(json.dumps(to_dict(spec), indent=2), encoding="utf-8")


def from_json(path: str | Path) -> ModelSpec:
    """Deserialize ModelSpec from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return from_dict(data)
