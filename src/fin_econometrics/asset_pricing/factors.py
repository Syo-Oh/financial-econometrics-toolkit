"""Preparation of factor data supplied by the user.

Preparation is separate from estimation on purpose. Most errors in factor regressions are
data errors: percentages mixed with decimals, raw instead of excess returns, or months
that do not line up.
"""

from __future__ import annotations

import io
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from fin_econometrics.utils.exceptions import DataError, DataHandlingWarning

# Codes for missing values in Kenneth French's data library.
_FRENCH_MISSING = (-99.99, -999.0)


def read_french_csv(path: str | Path, *, block: int = 0) -> pd.DataFrame:
    """Read a CSV file downloaded from Kenneth French's data library.

    The files contain free text, a block of monthly (or daily) returns in percent and
    often further blocks such as annual returns. The function returns one block in
    **decimals**, with missing-value codes replaced and a period-end date index.

    Parameters
    ----------
    path
        The extracted CSV file. Nothing is downloaded.
    block
        Position of the block: 0 is the first, normally monthly or daily returns.
    """
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    data_row = re.compile(r"^\s*(\d{4}|\d{6}|\d{8})\s*,")
    starts = [
        i
        for i, line in enumerate(lines)
        if data_row.match(line) and not (i and data_row.match(lines[i - 1]))
    ]
    if not starts:
        raise DataError(f"{path}: no rows starting with a date were found")
    if not 0 <= block < len(starts):
        raise DataError(f"{path}: there are {len(starts)} blocks, block {block} does not exist")
    start = starts[block]
    stop = start
    while stop < len(lines) and data_row.match(lines[stop]):
        stop += 1
    header = lines[start - 1] if start else ""
    if "," not in header:
        raise DataError(f"{path}: no column names above line {start + 1}")
    frame = pd.read_csv(
        io.StringIO("\n".join([header, *lines[start:stop]])), index_col=0, dtype=str
    )
    codes = frame.index.astype(str).str.strip()
    lengths = set(codes.str.len())
    if len(lengths) != 1:
        raise DataError(f"{path}: dates of different formats in one block")
    layout, frequency = {4: ("%Y", "Y"), 6: ("%Y%m", "M"), 8: ("%Y%m%d", None)}[lengths.pop()]
    dates = pd.to_datetime(codes, format=layout)
    if frequency:
        dates = dates.to_period(frequency).to_timestamp(how="end").normalize()
    values = frame.apply(pd.to_numeric)
    values = values.mask(values.isin(_FRENCH_MISSING)) / 100
    values.columns = values.columns.str.strip()
    values.index = pd.DatetimeIndex(dates, name="date")
    return values


def align_returns(
    returns: pd.DataFrame | pd.Series,
    factors: pd.DataFrame,
    *,
    risk_free: str | None = None,
    frequency: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match returns with factors by date and compute excess returns.

    Parameters
    ----------
    returns
        Asset returns in decimals, dates x assets.
    factors
        Factor returns in decimals.
    risk_free
        Column of ``factors`` to subtract from every asset return. Leave it out if
        ``returns`` are already excess returns or long-short returns.
    frequency
        Match by period, for example ``"M"``, when one source dates months by the last
        trading day and the other by the last calendar day.

    Returns
    -------
    excess_returns, factors
        Both on the common dates; ``risk_free`` is removed from the factors.

    Warns
    -----
    DataHandlingWarning
        If dates without a counterpart are dropped, or if the scales differ so much that
        one of the inputs is probably in percent.
    """
    assets = returns.to_frame() if isinstance(returns, pd.Series) else returns.copy()
    prepared = factors.copy()
    if risk_free is not None and risk_free not in prepared:
        raise DataError(f"{risk_free!r} is not a column of the factors: {list(prepared)}")
    for name, frame in (("returns", assets), ("factors", prepared)):
        if frequency is not None:
            if not isinstance(frame.index, pd.DatetimeIndex):
                raise DataError(f"{name} needs a DatetimeIndex to match by period")
            frame.index = frame.index.to_period(frequency).to_timestamp(how="end").normalize()
        if frame.index.has_duplicates:
            raise DataError(f"{name} has repeated dates")
    common = assets.index.intersection(prepared.index).sort_values()
    if len(common) == 0:
        raise DataError("returns and factors share no dates; check the index or use frequency")
    dropped = len(assets) - len(common), len(prepared) - len(common)
    if any(dropped):
        warnings.warn(
            f"dates without a counterpart dropped: {dropped[0]} of the returns, "
            f"{dropped[1]} of the factors",
            DataHandlingWarning,
            stacklevel=2,
        )
    assets, prepared = assets.loc[common].astype(float), prepared.loc[common].astype(float)
    ratio = float(np.nanmedian(assets.std()) / np.nanmedian(prepared.std()))
    if ratio > 20 or ratio < 1 / 20:
        warnings.warn(
            f"typical volatility of returns and factors differs by a factor of {ratio:.3g}; "
            "one of them may be in percent",
            DataHandlingWarning,
            stacklevel=2,
        )
    if risk_free is not None:
        assets = assets.sub(prepared.pop(risk_free), axis=0)
    return assets, prepared
