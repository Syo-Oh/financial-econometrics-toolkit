"""Turn a formula and a DataFrame into an estimation sample, visibly.

Every estimator goes through :func:`build_design`, so missing values, infinities and
collinearity are treated the same way everywhere and are always reported.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from patsy import EvalEnvironment, NAAction, PatsyError, dmatrices

from fin_econometrics.utils.exceptions import (
    DataError,
    DataHandlingWarning,
    SpecificationError,
)
from fin_econometrics.utils.results import SampleInfo

MissingPolicy = Literal["drop", "raise"]


@dataclass(frozen=True)
class Design:
    """Estimation sample derived from a formula.

    ``y`` and ``X`` carry a plain positional index; ``data`` holds the matching rows of
    the original frame with its original index.
    """

    y: pd.Series
    X: pd.DataFrame
    data: pd.DataFrame
    sample: SampleInfo
    formula: str
    design_info: Any


def as_list(value: str | Sequence[str] | None) -> list[str]:
    """Normalise an optional name or sequence of names to a list."""
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def require_columns(data: pd.DataFrame, columns: Sequence[str]) -> None:
    """Raise :class:`DataError` when a column is absent."""
    if not isinstance(data, pd.DataFrame):
        raise DataError(f"expected a pandas DataFrame, got {type(data).__name__}")
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise DataError(f"columns not found: {missing}; available: {list(data.columns)}")


def check_full_rank(X: pd.DataFrame) -> None:
    """Raise :class:`SpecificationError` naming the regressors that are redundant."""
    values = X.to_numpy(dtype=float)
    scale = np.linalg.norm(values, axis=0)
    zero = [str(name) for name, size in zip(X.columns, scale, strict=True) if size == 0]
    if zero:
        raise SpecificationError(f"regressors are identically zero in the sample: {zero}")
    scaled = values / scale
    if np.linalg.matrix_rank(scaled) == values.shape[1]:
        return
    redundant: list[str] = []
    kept: list[int] = []
    for position, name in enumerate(X.columns):
        candidate = [*kept, position]
        if np.linalg.matrix_rank(scaled[:, candidate]) == len(candidate):
            kept = candidate
        else:
            redundant.append(str(name))
    raise SpecificationError(
        f"perfect collinearity: {redundant} are linear combinations of the other "
        "regressors. A variable that is constant duplicates the intercept."
    )


def build_design(
    data: pd.DataFrame,
    formula: str,
    *,
    also_required: Sequence[str] = (),
    missing: MissingPolicy = "drop",
    drop_intercept: bool = False,
    check_rank: bool = True,
    caller_depth: int = 1,
) -> Design:
    """Evaluate ``formula`` on ``data`` and report how the sample was formed.

    Parameters
    ----------
    data
        Input frame. It is never modified.
    formula
        Patsy formula such as ``"y ~ x1 * x2 + I(x1**2) + C(industry)"``.
    also_required
        Columns that must be observed although they are not in the formula, such as
        cluster identifiers or weights.
    missing
        ``"drop"`` removes incomplete rows and issues a :class:`DataHandlingWarning`;
        ``"raise"`` refuses to estimate on incomplete data.
    drop_intercept
        Remove the intercept, for models where fixed effects absorb it.
    check_rank
        Refuse designs with perfect collinearity.
    caller_depth
        Stack frames between this function and the user's code, so that functions the
        user defined can appear in the formula. ``np`` is always available.
    """
    require_columns(data, list(also_required))
    if "~" not in formula:
        raise SpecificationError(f"the formula needs a left-hand side: {formula!r}")
    environment = EvalEnvironment.capture(caller_depth).with_outer_namespace({"np": np})
    positional = data.reset_index(drop=True)
    try:
        y_frame, X = dmatrices(
            formula,
            positional,
            eval_env=environment,
            NA_action=NAAction(on_NA="drop", NA_types=["None", "NaN"]),
            return_type="dataframe",
        )
    except PatsyError as error:
        raise SpecificationError(f"cannot evaluate formula {formula!r}: {error}") from error
    design_info = X.design_info
    if y_frame.shape[1] != 1:
        raise SpecificationError(
            "the dependent variable must be one numeric column; "
            f"{formula.split('~')[0].strip()!r} expands to {list(y_frame.columns)}"
        )

    reasons: dict[str, int] = {}
    n_formula_missing = len(positional) - len(X)
    if n_formula_missing:
        reasons["missing values in model variables"] = n_formula_missing
    keep = X.index
    if also_required:
        complete = positional.loc[keep, list(also_required)].notna().all(axis=1)
        n_extra_missing = int((~complete).sum())
        if n_extra_missing:
            reasons[f"missing values in {list(also_required)}"] = n_extra_missing
            keep = keep[complete.to_numpy()]
    y_frame, X = y_frame.loc[keep], X.loc[keep]

    if len(X) == 0:
        raise DataError(f"no complete observations for {formula!r}")
    if reasons:
        message = (
            f"{len(positional) - len(X)} of {len(positional)} rows have missing values "
            f"({'; '.join(f'{k}: {v}' for k, v in reasons.items())})"
        )
        if missing == "raise":
            raise DataError(message)
        warnings.warn(f"dropped {message}", DataHandlingWarning, stacklevel=caller_depth + 1)

    both: pd.DataFrame = pd.concat([y_frame, X], axis=1)
    infinite = np.isinf(both.to_numpy(dtype=float)).any(axis=0)
    if infinite.any():
        names = [str(name) for name, flag in zip(both.columns, infinite, strict=True) if flag]
        raise DataError(
            f"infinite values in {names}. A common cause is the logarithm of zero; "
            "decide explicitly how to treat those rows."
        )
    if drop_intercept and "Intercept" in X.columns:
        X = X.drop(columns="Intercept")
    if X.shape[1] == 0:
        raise SpecificationError(f"{formula!r} has no regressors")
    if len(X) <= X.shape[1]:
        raise SpecificationError(
            f"{len(X)} observations cannot identify {X.shape[1]} coefficients with "
            "positive residual degrees of freedom"
        )
    if check_rank:
        check_full_rank(X)
    return Design(
        y=y_frame.iloc[:, 0].astype(float),
        X=X.astype(float),
        data=data.iloc[keep.to_numpy()],
        sample=SampleInfo(len(positional), len(X), reasons),
        formula=formula,
        design_info=design_info,
    )


def as_series(values: Any, name: str = "series", *, allow_missing: bool = False) -> pd.Series:
    """Validate one-dimensional numeric input and return it as a float Series."""
    series = values if isinstance(values, pd.Series) else pd.Series(np.asarray(values).ravel())
    if not pd.api.types.is_numeric_dtype(series):
        raise DataError(f"{name} must be numeric, got dtype {series.dtype}")
    series = series.astype(float)
    if np.isinf(series.to_numpy()).any():
        raise DataError(f"{name} contains infinite values")
    if not allow_missing and series.isna().any():
        raise DataError(
            f"{name} has {int(series.isna().sum())} missing values. Time-series methods "
            "need an explicit decision, see fin_econometrics.data.handle_missing."
        )
    return series
