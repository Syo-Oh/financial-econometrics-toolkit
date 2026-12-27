"""Within transformation and decomposition of variation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from fin_econometrics.data.validation import numeric_columns
from fin_econometrics.utils.design import require_columns
from fin_econometrics.utils.exceptions import DataError, EstimationError


def within_transform(
    values: pd.DataFrame, groups: Sequence[Any], *, tolerance: float = 1e-12, max_iter: int = 10_000
) -> pd.DataFrame:
    """Remove the means of one or more groupings from every column.

    With one grouping this is plain demeaning. With several, group means are removed in
    turn until nothing changes (alternating projections), which is exact for unbalanced
    panels, unlike the formula "minus entity mean minus period mean plus grand mean".

    Parameters
    ----------
    values
        Numeric columns without missing values.
    groups
        One array of group labels per effect, aligned with the rows.
    tolerance
        Largest change, relative to the column's standard deviation, at which to stop.
    max_iter
        Limit on the number of rounds.
    """
    matrix = values.to_numpy(dtype=float).copy()
    if np.isnan(matrix).any():
        raise DataError("the within transformation needs complete data")
    if not groups:
        raise DataError("give at least one grouping")
    codes = [pd.factorize(np.asarray(group))[0] for group in groups]
    if any(len(code) != len(matrix) or code.min() < 0 for code in codes):
        raise DataError("group labels must be complete and aligned with the rows")
    counts = [np.bincount(code) for code in codes]
    scale = matrix.std(axis=0)
    scale[scale == 0] = 1.0
    for _ in range(max_iter):
        change = np.zeros(matrix.shape[1])
        for code, count in zip(codes, counts, strict=True):
            sums = np.column_stack(
                [np.bincount(code, weights=matrix[:, j]) for j in range(matrix.shape[1])]
            )
            means = sums / count[:, None]
            matrix -= means[code]
            change = np.maximum(change, np.abs(means).max(axis=0))
        if len(codes) == 1 or (change <= tolerance * scale).all():
            return pd.DataFrame(matrix, values.index, values.columns)
    raise EstimationError("the within transformation did not converge")


def variation(
    data: pd.DataFrame, entity: str, columns: Sequence[str] | None = None
) -> pd.DataFrame:
    """Overall, between and within standard deviations, like Stata's ``xtsum``.

    Fixed effects use only the within part. A regressor with little within variation
    gives imprecise fixed-effects estimates that are sensitive to measurement error.
    """
    require_columns(data, [entity])
    if columns is None:
        columns = [name for name in numeric_columns(data) if name != entity]
    rows = {}
    for name in numeric_columns(data, columns):
        series = data[[entity, name]].dropna()
        means = series.groupby(entity)[name].transform("mean")
        rows[name] = {
            "mean": series[name].mean(),
            "sd_overall": series[name].std(),
            "sd_between": series.groupby(entity)[name].mean().std(),
            "sd_within": (series[name] - means).std(),
            "within_share": ((series[name] - means) ** 2).sum()
            / ((series[name] - series[name].mean()) ** 2).sum(),
            "n": len(series),
            "entities": series[entity].nunique(),
        }
    return pd.DataFrame(rows).T.astype({"n": int, "entities": int})
