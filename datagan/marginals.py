"""Empirical marginal CDF fitting and quantile-normalization transforms.

Pipeline per continuous column:
  fit_marginal  → MarginalSpec
  to_gaussian   → Gaussian z-scores  (forward transform)
  from_gaussian → original scale      (inverse transform)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from datagan.spec import MarginalSpec


def fit_marginal(values: np.ndarray, n_knots: int = 200) -> MarginalSpec:
    """Fit an empirical CDF for one continuous column.

    Parameters
    ----------
    values:
        1-D array of observed factor values (NaN entries are ignored).
    n_knots:
        Number of evenly-spaced quantile grid points to store.
        Higher values improve inverse-transform accuracy at the tails.

    Returns
    -------
    MarginalSpec
        ``quantile_y`` holds the uniform quantile levels (0, 1) exclusive;
        ``quantile_x`` holds the corresponding empirical factor values.
    """
    clean = values[~np.isnan(values)]
    if len(clean) == 0:
        # Degenerate: no data → identity-like spec
        return MarginalSpec(col="", quantile_x=[0.0, 1.0], quantile_y=[0.001, 0.999])

    # Evenly-spaced quantile levels in (0, 1) — avoid exact 0 and 1 to keep ppf finite
    q_levels = np.linspace(1.0 / (n_knots + 1), n_knots / (n_knots + 1), n_knots)
    q_values = np.quantile(clean, q_levels)

    return MarginalSpec(
        col="",  # caller sets col name
        quantile_x=q_values.tolist(),
        quantile_y=q_levels.tolist(),
    )


def to_gaussian(
    values: np.ndarray,
    marginal: MarginalSpec,
    clip_gaussian: float = 4.0,
) -> np.ndarray:
    """Map factor values → Gaussian z-scores via quantile normalization.

    Steps:
      1. Interpolate empirical CDF: factor value → uniform quantile u ∈ (0, 1).
      2. Apply Φ⁻¹(u) to get z-score.
      3. Clip to ±*clip_gaussian* to prevent infinities at distribution tails.

    NaN inputs produce NaN outputs.
    """
    qx = np.asarray(marginal.quantile_x, dtype=float)
    qy = np.asarray(marginal.quantile_y, dtype=float)

    result = np.full(len(values), np.nan)
    valid = ~np.isnan(values)
    if not valid.any():
        return result

    # Clip to observed range before interpolating (no extrapolation)
    v = np.clip(values[valid], qx[0], qx[-1])

    # Linear interpolation: factor value → uniform quantile
    u = np.interp(v, qx, qy)

    # Clamp u away from 0 and 1 to keep ppf finite
    eps = norm.cdf(-clip_gaussian)
    u = np.clip(u, eps, 1.0 - eps)

    result[valid] = norm.ppf(u)
    return result


def from_gaussian(
    z: np.ndarray,
    marginal: MarginalSpec,
) -> np.ndarray:
    """Invert quantile normalization: Gaussian z-scores → factor values.

    Steps:
      1. Apply Φ(z) to get uniform quantile u ∈ (0, 1).
      2. Interpolate inverse empirical CDF: u → factor value.
      3. Clip output to observed [min, max] range.

    NaN inputs produce NaN outputs.
    """
    qx = np.asarray(marginal.quantile_x, dtype=float)
    qy = np.asarray(marginal.quantile_y, dtype=float)

    result = np.full(len(z), np.nan)
    valid = ~np.isnan(z)
    if not valid.any():
        return result

    u = norm.cdf(z[valid])
    # Clip u to [min(qy), max(qy)] before inverse interpolation
    u = np.clip(u, qy[0], qy[-1])

    # Inverse: uniform quantile → factor value (swap x/y for interp)
    result[valid] = np.interp(u, qy, qx)
    return result
