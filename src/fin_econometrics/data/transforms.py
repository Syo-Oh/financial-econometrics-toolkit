"""Financial transformations.

Functions for series take a Series or a wide DataFrame (one column per asset) whose rows
are already in time order; dates in the index that are not increasing are refused.
Functions for long panels take the frame plus the names of
the entity and time columns. Inputs are never modified and missing values are never
filled implicitly.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Literal, TypeVar

import numpy as np
import pandas as pd

from fin_econometrics.data.validation import numeric_columns
from fin_econometrics.utils.design import as_list, plain_dtypes, require_columns
from fin_econometrics.utils.exceptions import DataError, DataHandlingWarning
from fin_econometrics.utils.periods import period_numbers, require_time_order

SeriesOrFrame = TypeVar("SeriesOrFrame", pd.Series, pd.DataFrame)
ReturnKind = Literal["simple", "log"]
FillMethod = Literal["drop", "ffill", "mean", "median", "interpolate", "constant"]


def simple_returns(prices: SeriesOrFrame, periods: int = 1) -> SeriesOrFrame:
    r"""Simple returns :math:`R_t = P_t / P_{t-k} - 1`.

    A missing price gives missing returns on both sides instead of a forward fill.
    """
    require_time_order(prices.index, "prices")
    _require_positive(prices, "prices")
    return prices / prices.shift(periods) - 1


def log_returns(prices: SeriesOrFrame, periods: int = 1) -> SeriesOrFrame:
    r"""Log returns :math:`r_t = \ln P_t - \ln P_{t-k}`.

    Log returns add up over time, simple returns add up across assets in a portfolio.
    """
    require_time_order(prices.index, "prices")
    _require_positive(prices, "prices")
    return prices.transform(np.log).diff(periods)


def cumulative_returns(returns: SeriesOrFrame, kind: ReturnKind = "simple") -> SeriesOrFrame:
    """Return compounded from the start of the sample, always as a simple return.

    Leading missing values are kept. Missing values later on are an error, because
    skipping them would silently assume a zero return.
    """
    require_time_order(returns.index, "returns")
    observed_before = returns.notna().astype(int).cummax().astype(bool)
    if bool(np.any(returns.isna() & observed_before)):
        raise DataError("missing returns inside the sample; decide how to treat them first")
    if kind == "simple":
        return (1 + returns).cumprod() - 1
    if kind == "log":
        return returns.cumsum().transform(np.expm1)
    raise DataError(f"kind must be 'simple' or 'log', got {kind!r}")


def excess_returns(returns: SeriesOrFrame, risk_free: pd.Series | float) -> SeriesOrFrame:
    """Subtract the risk-free return of the same period and frequency.

    ``risk_free`` must be on the same scale (decimal or percent) and frequency as
    ``returns``; an annual rate has to be converted first.
    """
    if not isinstance(risk_free, pd.Series):
        return returns - risk_free
    absent = returns.index.difference(risk_free.index)
    if len(absent):
        raise DataError(
            f"the risk-free series has no value for {len(absent)} dates, first {absent[0]}"
        )
    return returns.sub(risk_free.reindex(returns.index), axis=0)


def rolling_mean(
    values: SeriesOrFrame, window: int, *, min_periods: int | None = None
) -> SeriesOrFrame:
    """Backward-looking moving average; needs a full window unless ``min_periods`` is set."""
    require_time_order(values.index, "values")
    return values.rolling(window, min_periods=min_periods).mean()


def rolling_std(
    values: SeriesOrFrame,
    window: int,
    *,
    min_periods: int | None = None,
    periods_per_year: float | None = None,
) -> SeriesOrFrame:
    """Backward-looking standard deviation, annualised if ``periods_per_year`` is given."""
    require_time_order(values.index, "values")
    result = values.rolling(window, min_periods=min_periods).std()
    return result if periods_per_year is None else result * np.sqrt(periods_per_year)


def annualize_return(
    returns: pd.Series,
    periods_per_year: float,
    *,
    method: Literal["geometric", "arithmetic"] = "geometric",
) -> float:
    """Annualised average of simple returns.

    The geometric mean is what an investor earned by holding; the arithmetic mean is the
    one that belongs in a Sharpe ratio or a regression.
    """
    observed = returns.dropna()
    if observed.empty:
        raise DataError("no observed returns")
    if method == "geometric":
        growth = float(np.prod(1 + observed.to_numpy(dtype=float)))
        return growth ** (periods_per_year / len(observed)) - 1
    if method == "arithmetic":
        return float(observed.mean()) * periods_per_year
    raise DataError(f"unknown method {method!r}")


def annualize_volatility(returns: pd.Series, periods_per_year: float) -> float:
    """Annualised volatility by the square-root-of-time rule.

    The rule is exact only for serially uncorrelated returns.
    """
    return float(returns.std()) * float(np.sqrt(periods_per_year))


def log_transform(values: SeriesOrFrame, *, offset: float = 0.0) -> SeriesOrFrame:
    """Natural logarithm of ``values + offset``; non-positive arguments are an error.

    ``offset=1`` gives the common log(1 + x). It keeps zeros in the sample, but the
    coefficient then depends on the unit of x (Chen and Roth, 2024).
    """
    shifted = values + offset
    _require_positive(shifted, "values" if offset == 0 else f"values + {offset:g}")
    return shifted.transform(np.log)


def first_difference(values: SeriesOrFrame, periods: int = 1) -> SeriesOrFrame:
    """Difference to the value ``periods`` rows earlier."""
    require_time_order(values.index, "values")
    return values.diff(periods)


def percentage_change(values: SeriesOrFrame, periods: int = 1) -> SeriesOrFrame:
    """Percentage change, scaled by the absolute value of the base.

    Unlike :func:`simple_returns` this accepts negative values such as earnings. A zero
    base gives a missing value.
    """
    require_time_order(values.index, "values")
    base = values.shift(periods)
    return 100 * (values - base) / base.abs().where(base != 0)


def lag(values: SeriesOrFrame, periods: int = 1) -> SeriesOrFrame:
    """Shift by ``periods`` rows into the past. For long panels use :func:`panel_shift`."""
    if periods < 0:
        raise DataError("periods must be non-negative; use lead() for future values")
    require_time_order(values.index, "values")
    return values.shift(periods)


def lead(values: SeriesOrFrame, periods: int = 1) -> SeriesOrFrame:
    """Value ``periods`` rows ahead. Leads used as predictors create look-ahead bias."""
    if periods < 0:
        raise DataError("periods must be non-negative; use lag() for past values")
    require_time_order(values.index, "values")
    return values.shift(-periods)


def panel_shift(
    data: pd.DataFrame,
    columns: str | Sequence[str],
    *,
    entity: str,
    time: str,
    periods: int = 1,
    frequency: str | None = None,
) -> pd.DataFrame:
    """Lag (``periods > 0``) or lead (``periods < 0``) columns of a long panel by time.

    The shift matches on the calendar rather than on row order: if firm A has no 2015
    record, its lag in 2016 is missing instead of being the 2014 value.

    Parameters
    ----------
    data
        Long panel with unique entity-time pairs, in any row order.
    columns
        Columns to shift.
    entity, time
        Panel identifiers. Months may be dates, periods or integers such as 201501; text
        is refused.
    periods
        Number of time units.
    frequency
        Unit of time for dates, such as ``"Y"``, ``"Q"``, ``"M"``. Without it the unit is
        one step in the sorted set of all dates in the panel, which suits trading days but
        skips a month that is absent from the entire panel. Monthly, quarterly and annual
        periods and integers follow the calendar anyway.

    Returns
    -------
    pandas.DataFrame
        Shifted columns, aligned with ``data`` and named ``L1_x`` or ``F1_x``.
    """
    names = as_list(columns)
    require_columns(data, [*names, entity, time])
    if data[[entity, time]].isna().any(axis=None):
        raise DataError(f"missing values in {entity!r} or {time!r}")
    clock = period_numbers(data[time], frequency)
    keys = pd.MultiIndex.from_arrays([data[entity], clock])
    if keys.has_duplicates:
        raise DataError(f"({entity}, {time}) does not identify rows uniquely")
    lookup = data[names].set_axis(keys, axis=0)
    wanted = pd.MultiIndex.from_arrays([data[entity], clock - periods])
    prefix = f"L{periods}_" if periods >= 0 else f"F{-periods}_"
    return lookup.reindex(wanted).set_axis(data.index, axis=0).add_prefix(prefix)


def panel_difference(
    data: pd.DataFrame,
    columns: str | Sequence[str],
    *,
    entity: str,
    time: str,
    frequency: str | None = None,
) -> pd.DataFrame:
    """First differences within entities, using the calendar as in :func:`panel_shift`."""
    names = as_list(columns)
    shifted = panel_shift(data, names, entity=entity, time=time, frequency=frequency)
    return (data[names] - shifted.set_axis(names, axis=1)).add_prefix("D_")


def winsorize(
    values: SeriesOrFrame,
    lower: float = 0.01,
    upper: float = 0.99,
    *,
    by: pd.Series | None = None,
) -> SeriesOrFrame:
    """Replace values beyond the given quantiles by those quantiles.

    Parameters
    ----------
    values
        Series, or DataFrame whose columns are treated one by one.
    lower, upper
        Quantiles to clip at. Use 0 or 1 to leave a tail alone.
    by
        Series aligned with ``values`` that defines groups, for example the year, so that
        cut-offs are computed within each group.
    """
    if not 0 <= lower < upper <= 1:
        raise DataError(f"need 0 <= lower < upper <= 1, got {lower} and {upper}")
    if isinstance(values, pd.DataFrame):
        values = plain_dtypes(values)
    else:
        values = plain_dtypes(values.to_frame()).iloc[:, 0]
    if by is None:
        if isinstance(values, pd.DataFrame):
            return values.clip(values.quantile(lower), values.quantile(upper), axis=1)
        return values.clip(float(values.quantile(lower)), float(values.quantile(upper)))
    groups = values.groupby(by)
    return values.clip(
        groups.transform(lambda g: g.quantile(lower)),
        groups.transform(lambda g: g.quantile(upper)),
    )


def handle_missing(
    data: pd.DataFrame,
    method: FillMethod,
    *,
    columns: Sequence[str] | None = None,
    by: str | None = None,
    limit: int | None = None,
    value: float | None = None,
) -> pd.DataFrame:
    """Treat missing values with an explicitly chosen method and report the effect.

    Parameters
    ----------
    data
        Input frame, not modified.
    method
        ``"drop"`` removes rows with a missing value in ``columns``. ``"ffill"`` carries
        the last value forward and has no look-ahead. ``"interpolate"``, ``"mean"`` and
        ``"median"`` use future information and shrink variances, so they are unsuitable
        for forecasting exercises. ``"constant"`` writes ``value``.
    columns
        Columns to treat; all by default.
    by
        Treat groups separately, for example by firm. Rows without a group are left as
        they are.
    limit
        Longest run to fill, for ``"ffill"`` and ``"interpolate"``.
    value
        Replacement for ``"constant"``.
    """
    names = list(data.columns) if columns is None else list(columns)
    require_columns(data, [*names, *([by] if by else [])])
    names = [name for name in names if name != by]
    n_missing = int(data[names].isna().sum().sum())
    if method == "drop":
        result = data.dropna(subset=names)
        if len(result) < len(data):
            message = f"dropped {len(data) - len(result)} of {len(data)} rows with missing values"
            warnings.warn(message, DataHandlingWarning, stacklevel=2)
        return result

    numeric = [name for name in names if name in numeric_columns(data)]
    result = data.copy()
    if method in ("mean", "median", "interpolate"):
        result[numeric] = plain_dtypes(result[numeric])
    if method == "constant":
        if value is None:
            raise DataError("method 'constant' needs value")
        result[names] = result[names].fillna(value)
    elif method == "ffill":
        source = result.groupby(by)[names] if by else result[names]
        result[names] = result[names].fillna(source.ffill(limit=limit))
    elif method in ("mean", "median"):
        if by:
            fill = result.groupby(by)[numeric].transform(method)
        else:
            fill = getattr(result[numeric], method)()
        result[numeric] = result[numeric].fillna(fill)
    elif method == "interpolate":
        for name in numeric:
            column = result[name]
            if by:
                filled = column.groupby(result[by]).transform(
                    lambda g: g.interpolate(limit=limit, limit_area="inside")
                )
                result[name] = column.fillna(filled)
            else:
                result[name] = column.interpolate(limit=limit, limit_area="inside")
    else:
        raise DataError(f"unknown method {method!r}")
    n_filled = n_missing - int(result[names].isna().sum().sum())
    if n_filled:
        message = f"filled {n_filled} of {n_missing} missing values with {method!r}"
        warnings.warn(message, DataHandlingWarning, stacklevel=2)
    return result


def _require_positive(values: pd.Series | pd.DataFrame, name: str) -> None:
    n_bad = int(np.sum(np.asarray(values, dtype=float) <= 0))
    if n_bad:
        raise DataError(f"{name} must be positive; found {n_bad} zero or negative values")
