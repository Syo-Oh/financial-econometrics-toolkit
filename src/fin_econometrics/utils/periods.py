"""Order and numbering of time periods, however they are stored."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

from fin_econometrics.utils.exceptions import DataError

_TEXT_MESSAGE = (
    "{name} holds dates as text, which sort alphabetically and have no calendar; convert them "
    "with pandas.to_datetime or pandas.PeriodIndex"
)


def calendar_code(values: np.ndarray) -> Literal["year", "month", "day"] | None:
    """Recognise integers that spell a date: 2015, 201501 or 20150131."""
    if len(values) == 0:
        return None
    low, high = values.min(), values.max()
    if low >= 1800 and high <= 2200:
        return "year"
    if low >= 180001 and high <= 220012 and np.isin(values % 100, np.arange(1, 13)).all():
        return "month"
    if low >= 18000101 and high <= 22001231:
        months, days = values // 100 % 100, values % 100
        if np.isin(months, np.arange(1, 13)).all() and np.isin(days, np.arange(1, 32)).all():
            return "day"
    return None


def _is_text(values: Any) -> bool:
    return pd.api.types.infer_dtype(values, skipna=True) in ("string", "mixed-integer")


def refuse_text_dates(values: pd.Series | pd.Index, name: str) -> None:
    """Refuse text where the order of the periods matters."""
    if _is_text(values):
        raise DataError(_TEXT_MESSAGE.format(name=name))


def require_time_order(index: pd.Index, name: str) -> None:
    """Refuse dates that are repeated or not increasing.

    Row numbers are not checked: after sorting a table by date they may well be shuffled
    although the rows are in order.
    """
    if isinstance(index, pd.MultiIndex):
        return
    dated = isinstance(index, pd.DatetimeIndex | pd.PeriodIndex) or _is_text(index)
    if not dated and pd.api.types.is_integer_dtype(index.dtype):
        dated = calendar_code(index.to_numpy(dtype="int64")) is not None
    if not dated:
        return
    if not index.is_monotonic_increasing:
        refuse_text_dates(index, name)
        raise DataError(
            f"{name}: rows must be in time order, but the dates are not increasing; use "
            "sort_index() first"
        )
    if index.has_duplicates:
        raise DataError(
            f"{name}: the time order is ambiguous because dates are repeated, first "
            f"{index[index.duplicated()][0]}"
        )


def period_numbers(time: pd.Series, frequency: str | None = None) -> pd.Series:
    """Number periods so that consecutive periods differ by one.

    Integers count themselves, except that 201501 and 20150131 are read as a month and a
    day. Monthly and other periods longer than a day follow the calendar, and so do dates
    if ``frequency`` is given. Otherwise the unit is one step in the sorted set of dates.
    """
    name = str(time.name)
    if isinstance(time.dtype, pd.CategoricalDtype):
        time = time.astype(time.cat.categories.dtype)
    refuse_text_dates(time, name)
    if time.empty:
        return time.astype(object).astype("int64")
    if time.dtype == object:
        kind = pd.api.types.infer_dtype(time)
        time = pd.Series(
            pd.PeriodIndex(time) if kind == "period" else pd.to_datetime(time), index=time.index
        )
    if pd.api.types.is_float_dtype(time) and (time % 1 == 0).all():
        time = time.astype("int64")
    if pd.api.types.is_integer_dtype(time):
        codes = time.astype("int64")
        code = calendar_code(codes.to_numpy())
        if code == "month" and frequency is None:
            return codes // 100 * 12 + codes % 100
        if code not in ("month", "day"):
            return codes
        try:
            layout = "%Y%m" if code == "month" else "%Y%m%d"
            time = pd.to_datetime(codes.astype(str), format=layout)
        except ValueError as error:
            raise DataError(f"{name}: {error}") from error
    if isinstance(time.dtype, pd.PeriodDtype):
        periods = pd.PeriodIndex(time)
        if frequency is not None:
            periods = periods.asfreq(frequency)
        elif periods[0].end_time - periods[0].start_time <= pd.Timedelta(days=1):
            return time.rank(method="dense").astype("int64")
        return pd.Series(periods.asi8, index=time.index)
    if pd.api.types.is_datetime64_any_dtype(time):
        if frequency is None:
            return time.rank(method="dense").astype("int64")
        return pd.Series(pd.PeriodIndex(time.dt.to_period(frequency)).asi8, index=time.index)
    raise DataError(f"{name} must hold dates, periods or integers, got dtype {time.dtype}")
