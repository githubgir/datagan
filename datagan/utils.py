"""Shared helpers: validation, column-type inference, index construction, numerics."""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd


def validate_input_df(df: pd.DataFrame) -> None:
    """Assert that *df* has a valid 2-level (date, stock_id) MultiIndex.

    Raises
    ------
    ValueError
        On missing MultiIndex, wrong number of levels, or duplicate entries.
    """
    if not isinstance(df.index, pd.MultiIndex):
        raise ValueError(
            "df must have a 2-level MultiIndex (date, stock_id). "
            f"Got index type: {type(df.index).__name__}"
        )
    if df.index.nlevels != 2:
        raise ValueError(
            f"df.index must have exactly 2 levels (date, stock_id), got {df.index.nlevels}."
        )
    if df.index.duplicated().any():
        n_dup = df.index.duplicated().sum()
        raise ValueError(
            f"df has {n_dup} duplicate (date, stock_id) index entries. "
            "Remove or aggregate them before fitting."
        )
    if df.empty:
        raise ValueError("df is empty.")
    # Warn about all-NaN columns
    all_nan = [c for c in df.columns if df[c].isna().all()]
    if all_nan:
        warnings.warn(
            f"The following columns are entirely NaN and will produce degenerate fits: {all_nan}",
            UserWarning,
            stacklevel=3,
        )


def infer_column_types(
    df: pd.DataFrame,
    float_cols: list[str] | None,
    categorical_cols: list[str] | None,
) -> tuple[list[str], list[str]]:
    """Infer float and categorical column lists from dtypes when not provided.

    Numeric columns become float_cols; object/category columns become categorical_cols.
    Columns explicitly listed in either argument override dtype inference for those columns.

    Raises
    ------
    ValueError
        If a column appears in both *float_cols* and *categorical_cols*.
    ValueError
        If any listed column is not present in *df*.
    """
    all_cols = set(df.columns.tolist())

    if float_cols is not None:
        missing = set(float_cols) - all_cols
        if missing:
            raise ValueError(f"float_cols contains columns not in df: {sorted(missing)}")

    if categorical_cols is not None:
        missing = set(categorical_cols) - all_cols
        if missing:
            raise ValueError(f"categorical_cols contains columns not in df: {sorted(missing)}")

    if float_cols is not None and categorical_cols is not None:
        overlap = set(float_cols) & set(categorical_cols)
        if overlap:
            raise ValueError(f"Columns appear in both float_cols and categorical_cols: {sorted(overlap)}")

    col_order = df.columns.tolist()

    # If both lists are explicit, use them as-is (preserving df column order)
    if float_cols is not None and categorical_cols is not None:
        final_float = [c for c in col_order if c in float_cols]
        final_cat = [c for c in col_order if c in categorical_cols]
        return final_float, final_cat

    # If only one list is explicit, infer the other from dtype
    # (unassigned columns are classified by dtype)
    explicitly_float = set(float_cols or [])
    explicitly_cat = set(categorical_cols or [])

    inferred_float: list[str] = list(float_cols or [])
    inferred_cat: list[str] = list(categorical_cols or [])

    for col in df.columns:
        if col in explicitly_float or col in explicitly_cat:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            inferred_float.append(col)
        else:
            inferred_cat.append(col)

    # Preserve original column order
    final_float = [c for c in col_order if c in inferred_float]
    final_cat = [c for c in col_order if c in inferred_cat]

    return final_float, final_cat


def build_multiindex(dates: pd.DatetimeIndex, n_stocks: int) -> pd.MultiIndex:
    """Build a (date, stock_id) MultiIndex with stock_id values 0..n_stocks-1."""
    stock_ids = np.arange(n_stocks)
    index = pd.MultiIndex.from_product(
        [dates, stock_ids], names=["date", "stock_id"]
    )
    return index


def safe_cholesky(
    matrix: np.ndarray,
    jitter_start: float = 1e-8,
    jitter_max: float = 1e-3,
) -> np.ndarray:
    """Compute lower-triangular Cholesky decomposition with adaptive jitter.

    Adds increasing diagonal jitter until the decomposition succeeds.
    Raises ``np.linalg.LinAlgError`` if *jitter_max* is exceeded.
    """
    mat = matrix.copy().astype(float)
    # Symmetrise to neutralise floating-point asymmetry
    mat = (mat + mat.T) / 2.0
    jitter = 0.0
    while True:
        try:
            L = np.linalg.cholesky(mat + jitter * np.eye(mat.shape[0]))
            return L
        except np.linalg.LinAlgError:
            if jitter == 0.0:
                jitter = jitter_start
            else:
                jitter *= 10.0
            if jitter > jitter_max:
                raise np.linalg.LinAlgError(
                    f"Matrix is not positive semi-definite even with jitter={jitter_max}. "
                    "Consider using a stronger shrinkage estimator."
                )


def corr_from_cov(cov: np.ndarray) -> np.ndarray:
    """Convert a covariance matrix to a correlation matrix."""
    std = np.sqrt(np.diag(cov))
    std = np.where(std == 0, 1.0, std)  # guard divide-by-zero
    return cov / np.outer(std, std)
