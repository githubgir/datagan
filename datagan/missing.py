"""Missing value pattern modeling.

v1: independent Bernoulli per cell.  Per-column unconditional missing rates
are fitted at train time and reproduced stochastically at generation time.

v2 opportunity: model missing as a function of factor values (logistic
regression miss model) to capture e.g. small-cap stocks missing more often
on certain factors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from datagan.spec import MissingSpec


def fit_missing(
    df: pd.DataFrame,
    float_cols: list[str],
    threshold: float = 0.005,
) -> dict[str, MissingSpec]:
    """Compute per-column unconditional missing rates for float columns.

    Parameters
    ----------
    df:
        Input panel DataFrame.
    float_cols:
        Column names to analyse.
    threshold:
        Rates below this value are snapped to 0.0 to avoid spurious sparsity.

    Returns
    -------
    dict mapping column name → MissingSpec.
    """
    specs: dict[str, MissingSpec] = {}
    n_rows = len(df)
    for col in float_cols:
        rate = float(df[col].isna().sum()) / n_rows if n_rows > 0 else 0.0
        if rate < threshold:
            rate = 0.0
        specs[col] = MissingSpec(col=col, rate=rate)
    return specs


def apply_missing(
    df: pd.DataFrame,
    missing_specs: dict[str, MissingSpec],
    *,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Reintroduce missing values into a fully-populated generated DataFrame.

    For each column whose MissingSpec.rate > 0, a Bernoulli mask is drawn
    independently for each cell and those cells are set to NaN.

    Parameters
    ----------
    df:
        Fully-populated DataFrame (no NaNs expected on entry for float cols).
    missing_specs:
        Mapping col → MissingSpec, as returned by fit_missing.
    rng:
        Random number generator.

    Returns
    -------
    A copy of *df* with NaN values re-inserted.
    """
    result = df.copy()
    n_rows = len(df)
    for col, spec in missing_specs.items():
        if spec.rate <= 0.0 or col not in result.columns:
            continue
        mask = rng.random(n_rows) < spec.rate
        result.loc[mask, col] = np.nan
    return result
