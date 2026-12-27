"""Risk-adjusted performance of return series."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fin_econometrics.utils.exceptions import DataError


def drawdowns(returns: pd.Series) -> pd.Series:
    """Percentage loss of cumulative wealth from its running maximum (zero or negative)."""
    wealth = (1 + returns).cumprod()
    peak = np.maximum(wealth.cummax(), 1.0)
    return (wealth / peak - 1).rename("drawdown")


def performance_summary(
    excess_returns: pd.DataFrame | pd.Series, *, periods_per_year: int = 12
) -> pd.DataFrame:
    r"""Annualised performance measures for each column.

    The standard error of the Sharpe ratio is :math:`\sqrt{(1+SR^2/2)/T}` per period
    (Lo, 2002), which assumes independent, normal returns. Annualising with
    :math:`\sqrt{q}` also assumes no serial correlation; smoothed or illiquid returns
    make the ratio look too good.

    Parameters
    ----------
    excess_returns
        Returns in decimals in excess of the risk-free rate, or long-short returns.
    periods_per_year
        12 for monthly, 252 for daily data.
    """
    frame = excess_returns.to_frame() if isinstance(excess_returns, pd.Series) else excess_returns
    if (frame <= -1).any(axis=None):
        raise DataError("returns of -100% or less: are the data in percent?")
    rows = {}
    for name in frame.columns:
        series = frame[name].dropna().astype(float)
        if len(series) < 3 or series.std() == 0:
            raise DataError(f"{name!r} needs at least three observations that vary")
        sharpe = float(series.mean() / series.std())
        root = np.sqrt(periods_per_year)
        rows[name] = {
            "mean": series.mean() * periods_per_year,
            "volatility": series.std() * root,
            "sharpe": sharpe * root,
            "sharpe_se": np.sqrt((1 + sharpe**2 / 2) / len(series)) * root,
            "skewness": series.skew(),
            "excess_kurtosis": series.kurt(),
            "max_drawdown": drawdowns(series).min(),
            "worst_period": series.min(),
            "periods": len(series),
        }
    return pd.DataFrame.from_dict(rows, orient="index")
