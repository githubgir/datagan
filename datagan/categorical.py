"""Categorical column fitting and simulation.

Categorical columns (country, industry, etc.) are modelled independently of
the float-factor copula.  The key design choice for v1 is `temporal_constant`:
each synthetic stock is assigned one category for all dates, reflecting the
real-world invariant that a stock's country/sector is stable over time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from datagan.spec import CategoricalSpec


def fit_categorical(series: pd.Series, col: str) -> CategoricalSpec:
    """Fit frequency distribution and missing rate for one categorical column.

    Parameters
    ----------
    series:
        Column from the input panel (all rows, possibly with NaN).
    col:
        Column name (stored in the returned spec).

    Returns
    -------
    CategoricalSpec with categories sorted for reproducibility.
    """
    missing_rate = float(series.isna().mean())
    counts = series.dropna().value_counts(normalize=True, sort=False)
    # Sort by category label for stable ordering
    counts = counts.sort_index()
    categories = [str(c) for c in counts.index.tolist()]
    frequencies = counts.values.tolist()
    # Normalise to guard against floating-point sum != 1
    total = sum(frequencies)
    if total > 0:
        frequencies = [f / total for f in frequencies]
    return CategoricalSpec(
        col=col,
        categories=categories,
        frequencies=frequencies,
        missing_rate=missing_rate,
    )


def simulate_categorical(
    spec: CategoricalSpec,
    n_stocks: int,
    n_dates: int,
    *,
    rng: np.random.Generator,
    temporal_constant: bool = True,
) -> pd.Series:
    """Sample categorical values for a (n_dates × n_stocks) panel.

    Parameters
    ----------
    spec:
        Fitted CategoricalSpec.
    n_stocks, n_dates:
        Panel dimensions.
    rng:
        Random number generator.
    temporal_constant:
        If True (default), each synthetic stock is assigned one category held
        constant across all dates (broadcast).  Matches the real-world pattern
        that country/industry don't change month-to-month.
        If False, each cell is drawn independently (IID across dates).

    Returns
    -------
    pd.Series of length n_dates * n_stocks with CategoricalDtype.
    """
    categories = spec.categories
    probs = np.asarray(spec.frequencies, dtype=float)
    probs /= probs.sum()  # normalise

    dtype = pd.CategoricalDtype(categories=categories, ordered=False)

    if temporal_constant:
        # Draw one category per stock, then tile across dates
        stock_cats = rng.choice(len(categories), size=n_stocks, p=probs)
        # Layout: [all stocks for date 0, all stocks for date 1, ...]
        tiled = np.tile(stock_cats, n_dates)
        labels = [categories[i] for i in tiled]
    else:
        idxs = rng.choice(len(categories), size=n_dates * n_stocks, p=probs)
        labels = [categories[i] for i in idxs]

    # Apply missing values
    result = pd.array(labels, dtype=dtype)
    if spec.missing_rate > 0.0:
        mask = rng.random(len(labels)) < spec.missing_rate
        result[mask] = None  # pd.Categorical supports None → NaN

    return pd.Series(result)
