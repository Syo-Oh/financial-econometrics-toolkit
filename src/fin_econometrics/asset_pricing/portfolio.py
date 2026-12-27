"""Portfolio sorts: breakpoints, assignment, returns and long-short portfolios."""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fin_econometrics.asset_pricing.factor_models import factor_regression
from fin_econometrics.data.transforms import panel_shift
from fin_econometrics.regression.linear import CovarianceType, ols
from fin_econometrics.utils.design import require_columns
from fin_econometrics.utils.exceptions import DataError, DataHandlingWarning, SpecificationError
from fin_econometrics.utils.periods import period_numbers, refuse_text_dates


def assign_portfolios(
    data: pd.DataFrame,
    signal: str,
    *,
    by: str | Sequence[str],
    quantiles: int | Sequence[float] = 10,
    breakpoint_sample: pd.Series | None = None,
) -> pd.Series:
    """Assign observations to portfolios numbered from 1 (lowest signal) upwards.

    Parameters
    ----------
    data
        Long panel.
    signal
        Sorting variable.
    by
        Period column, or several columns for conditional sorts within groups.
    quantiles
        Number of equally sized portfolios, or interior breakpoints such as
        ``[0.3, 0.7]``.
    breakpoint_sample
        Boolean Series marking the observations that determine the breakpoints, such as
        NYSE stocks. Missing counts as ``False``. All observations are assigned.

    Returns
    -------
    pandas.Series
        Nullable integers; missing where the signal is missing. Observations equal to a
        breakpoint go to the lower portfolio, so ties are never split.
    """
    keys = [by] if isinstance(by, str) else list(by)
    require_columns(data, [signal, *keys])
    levels = (
        np.arange(1, quantiles) / quantiles
        if isinstance(quantiles, int | np.integer)
        else np.asarray(quantiles)
    )
    if len(levels) == 0 or (np.diff(levels) <= 0).any() or levels[0] <= 0 or levels[-1] >= 1:
        raise SpecificationError("quantiles must be an integer above 1 or increasing in (0, 1)")
    basis = data[signal]
    if breakpoint_sample is not None:
        basis = basis.where(_true_values(breakpoint_sample))
    grouped = basis.groupby([data[key] for key in keys])
    cuts = pd.DataFrame({level: grouped.transform("quantile", q=level) for level in levels})
    tied = cuts.diff(axis=1).le(0).any(axis=1)
    if tied.any():
        n = data[tied].groupby(keys).ngroups
        warnings.warn(
            f"{signal!r} has too many equal values for distinct breakpoints in {n} groups; "
            "some portfolios are empty there",
            DataHandlingWarning,
            stacklevel=2,
        )
    position = cuts.lt(data[signal], axis=0).sum(axis=1) + 1
    undefined = data[signal].isna() | cuts.isna().any(axis=1)
    return position.astype("Int64").mask(undefined).rename(f"{signal}_portfolio")


def _true_values(condition: pd.Series) -> pd.Series:
    """Convert to plain booleans, with missing values as ``False``."""
    try:
        return condition.astype("boolean").fillna(False).astype(bool)
    except (TypeError, ValueError) as error:
        raise SpecificationError(f"a breakpoint sample must be true or false: {error}") from error


def _breakpoint_mask(data: pd.DataFrame, condition: str | None) -> pd.Series | None:
    """Evaluate the condition that selects the stocks defining the breakpoints."""
    if condition is None:
        return None
    values = data.eval(condition)
    if not isinstance(values, pd.Series):
        raise SpecificationError(f"{condition!r} must give one truth value per row")
    return _true_values(values)


def portfolio_returns(
    data: pd.DataFrame,
    returns: str,
    portfolio: str | Sequence[str],
    *,
    time: str,
    weight: str | None = None,
) -> pd.DataFrame:
    """Portfolio returns by period, equally weighted or weighted by ``weight``.

    Weights must be known before the return is earned, normally market equity at the end
    of the previous period. Using end-of-period market equity gives stocks with high
    returns a high weight and overstates performance.

    Rows with a missing return, portfolio or weight are left out and counted in a
    warning. Returns missing because of a delisting deserve attention (Shumway, 1997).
    """
    keys = [portfolio] if isinstance(portfolio, str) else list(portfolio)
    columns = [returns, *keys, time] + ([weight] if weight else [])
    require_columns(data, columns)
    refuse_text_dates(data[time], time)
    complete = data[columns].notna().all(axis=1)
    if not complete.all():
        warnings.warn(
            f"{int((~complete).sum())} of {len(data)} rows lack a return, portfolio or weight",
            DataHandlingWarning,
            stacklevel=2,
        )
    frame = data.loc[complete, columns]
    if weight is None:
        table = frame.groupby([time, *keys], observed=True)[returns].mean()
    else:
        if (frame[weight] <= 0).any():
            raise DataError(f"weights in {weight!r} must be positive")
        product = frame[returns] * frame[weight]
        groups = [frame[key] for key in (time, *keys)]
        table = (
            product.groupby(groups, observed=True).sum()
            / frame[weight].groupby(groups, observed=True).sum()
        )
    wide = table.unstack(keys if len(keys) > 1 else keys[0])  # noqa: PD010
    return wide.sort_index().sort_index(axis=1)


@dataclass(frozen=True)
class PortfolioSort:
    """Result of a univariate sort.

    ``returns`` has one column per portfolio, named ``P1``, ``P2`` and so on, and the
    long-short portfolio ``High-Low``. ``counts`` gives the number of stocks behind each
    return.
    """

    returns: pd.DataFrame
    counts: pd.DataFrame = field(repr=False)
    assignments: pd.Series = field(repr=False)

    def summary(
        self,
        factors: pd.DataFrame | None = None,
        *,
        cov_type: CovarianceType = "HAC",
        hac_lags: int | None = None,
    ) -> pd.DataFrame:
        """Mean returns with t-statistics and, given factors, alphas with t-statistics."""
        return average_returns(self.returns, factors, cov_type=cov_type, hac_lags=hac_lags)


def sort_portfolios(
    data: pd.DataFrame,
    *,
    returns: str,
    signal: str,
    entity: str,
    time: str,
    signal_lag: int = 1,
    frequency: str | None = None,
    quantiles: int | Sequence[float] = 10,
    weight: str | None = None,
    breakpoint_filter: str | None = None,
) -> PortfolioSort:
    """Form portfolios on a signal and compute their subsequent returns.

    Parameters
    ----------
    data
        Long panel with unique entity-period pairs.
    returns, signal, entity, time
        Column names.
    signal_lag
        Periods between observing the signal (and weight) and earning the return. The
        default of 1 sorts on last period's values and so avoids look-ahead. Use 0 only
        if the columns already contain values known before the period. Accounting data
        need a longer lag, commonly six months, to be public at portfolio formation.
    frequency
        Unit of a datetime ``time`` column, such as ``"M"``; see
        :func:`fin_econometrics.data.panel_shift`.
    quantiles
        As in :func:`assign_portfolios`.
    weight
        Market equity for value weighting; equally weighted if omitted. Equal weights
        give tiny stocks a large influence, so report both.
    breakpoint_filter
        Boolean column (or pandas query, such as ``"exchange == 'NYSE'"``) selecting the
        stocks that define breakpoints. It is evaluated at the time of the signal, so
        that a condition such as ``"price > 1"`` does not look ahead.

    Warns
    -----
    DataHandlingWarning
        If returns are missing, if stocks with a signal have no row in the return period
        (often a delisting), or if a period other than the first ones has no lagged
        signal and is left out.
    """
    if signal_lag < 0:
        raise SpecificationError("signal_lag must not be negative: that would be look-ahead")
    require_columns(data, [returns, signal, entity, time, *([weight] if weight else [])])
    if data.duplicated([entity, time]).any():
        raise DataError(f"repeated ({entity}, {time}) pairs")
    refuse_text_dates(data[time], time)
    frame = data.reset_index(drop=True)
    mask = _breakpoint_mask(frame, breakpoint_filter)
    used = [signal, *([weight] if weight and weight != signal else [])]
    if signal_lag:
        lagged = panel_shift(
            frame, used, entity=entity, time=time, periods=signal_lag, frequency=frequency
        )
        if mask is not None:
            known = frame[[entity, time]].assign(mask_=mask.astype(float))
            moved = panel_shift(
                known, "mask_", entity=entity, time=time, periods=signal_lag, frequency=frequency
            )
            mask = moved.iloc[:, 0] == 1
        _report_lost_signals(frame, signal, entity, time, signal_lag, frequency)
        frame = frame.assign(**{f"used_{name}": lagged.iloc[:, j] for j, name in enumerate(used)})
        # The first periods have no lag by construction; that is not worth a warning.
        counts_by_period = frame.groupby(time)[f"used_{signal}"].count()
        empty = counts_by_period.index[counts_by_period == 0]
        unexpected = empty.difference(counts_by_period.index[:signal_lag])
        if len(unexpected):
            warnings.warn(
                f"no lagged signal in {len(unexpected)} periods, which are left out, first "
                f"{unexpected[0]}",
                DataHandlingWarning,
                stacklevel=2,
            )
        frame = frame[~frame[time].isin(empty)]
        mask = None if mask is None else mask[frame.index]
    else:
        frame = frame.assign(**{f"used_{name}": frame[name] for name in used})
    portfolio = assign_portfolios(
        frame, f"used_{signal}", by=time, quantiles=quantiles, breakpoint_sample=mask
    )
    frame = frame.assign(portfolio_=portfolio)
    table = portfolio_returns(
        frame, returns, "portfolio_", time=time, weight=f"used_{weight}" if weight else None
    )
    needed = [returns, "portfolio_", *([f"used_{weight}"] if weight else [])]
    counts = frame.dropna(subset=needed).pivot_table(
        index=time, columns="portfolio_", values=returns, aggfunc="size", fill_value=0
    )
    highest = int(quantiles) if isinstance(quantiles, int | np.integer) else len(quantiles) + 1
    names = {number: f"P{number}" for number in range(1, highest + 1)}
    table = table.rename(columns=names).reindex(columns=list(names.values()))
    table["High-Low"] = table[names[highest]] - table[names[1]]
    table.columns.name = None
    assignments = portfolio.set_axis(
        pd.MultiIndex.from_frame(frame[[entity, time]]), axis=0
    ).rename("portfolio")
    return PortfolioSort(table, counts.rename(columns=names).rename_axis(columns=None), assignments)


def _report_lost_signals(
    frame: pd.DataFrame, signal: str, entity: str, time: str, lag: int, frequency: str | None
) -> None:
    """Warn about signals whose stock has no row in the period of the return."""
    clock = period_numbers(frame[time], frequency)
    target = clock + lag
    relevant = frame[signal].notna() & target.isin(clock.unique())
    wanted = pd.MultiIndex.from_arrays([frame.loc[relevant, entity], target[relevant]])
    lost = int((~wanted.isin(pd.MultiIndex.from_arrays([frame[entity], clock]))).sum())
    if lost:
        warnings.warn(
            f"{lost} signals are unused because the stock has no row in the return period; if it "
            "was delisted, its last return is missing",
            DataHandlingWarning,
            stacklevel=3,
        )


def average_returns(
    returns: pd.DataFrame,
    factors: pd.DataFrame | None = None,
    *,
    cov_type: CovarianceType = "HAC",
    hac_lags: int | None = None,
) -> pd.DataFrame:
    """Mean return and, given factors, alpha of each column with robust t-statistics."""
    if not returns.columns.is_unique:
        raise DataError("the columns of returns must have different names")
    rows: dict[Hashable, dict[str, float]] = {}
    for name in returns.columns:
        series = returns[name].dropna()
        fit = ols(series.to_frame("r_"), "r_ ~ 1", cov_type=cov_type, hac_lags=hac_lags)
        rows[name] = {
            "mean": fit.params.iloc[0],
            "t_mean": fit.statistics.iloc[0],
            "p_mean": fit.pvalues.iloc[0],
            "volatility": float(series.std()),
            "periods": len(series),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    if factors is not None:
        numbered = returns.set_axis([f"asset {j}" for j in range(returns.shape[1])], axis=1)
        model = factor_regression(
            numbered, factors.loc[returns.index], cov_type=cov_type, hac_lags=hac_lags
        )
        table["alpha"] = model.alphas["alpha"].to_numpy()
        table["t_alpha"] = model.alphas["t"].to_numpy()
        table["p_alpha"] = model.alphas["pvalue"].to_numpy()
    if isinstance(returns.columns, pd.MultiIndex):
        return table.set_axis(returns.columns, axis=0)
    return table.rename_axis("portfolio")


def double_sort(
    data: pd.DataFrame,
    *,
    returns: str,
    first: str,
    second: str,
    time: str,
    quantiles: tuple[int | Sequence[float], int | Sequence[float]] = (5, 5),
    conditional: bool = False,
    weight: str | None = None,
    breakpoint_filter: str | None = None,
) -> pd.DataFrame:
    """Portfolio returns for a two-way sort, with columns ``(first, second)``.

    The signals, weights and the columns used in ``breakpoint_filter`` must already be
    lagged. Independent sorts use separate
    breakpoints and may leave cells nearly empty if the signals are correlated;
    conditional sorts form the second portfolios within each of the first, which controls
    for the first signal.
    """
    require_columns(data, [returns, first, second, time])
    mask = _breakpoint_mask(data, breakpoint_filter)
    a = assign_portfolios(
        data, first, by=time, quantiles=quantiles[0], breakpoint_sample=mask
    ).rename(first)
    frame = data.assign(first_=a)
    keys = [time, "first_"] if conditional else time
    b = assign_portfolios(frame, second, by=keys, quantiles=quantiles[1], breakpoint_sample=mask)
    table = portfolio_returns(
        frame.assign(second_=b), returns, ["first_", "second_"], time=time, weight=weight
    )
    table.columns = table.columns.set_names([first, second])
    return table


def size_value_factors(
    data: pd.DataFrame,
    *,
    returns: str,
    size: str,
    value: str,
    time: str,
    weight: str,
    breakpoint_filter: str | None = None,
) -> pd.DataFrame:
    r"""Construct SMB and HML from a 2x3 sort in the manner of Fama and French (1993).

    Stocks are split at the median of ``size`` and at the 30th and 70th percentiles of
    ``value``; six value-weighted portfolios give

    .. math::
        SMB = \tfrac13(SL+SM+SH) - \tfrac13(BL+BM+BH), \quad
        HML = \tfrac12(SH+BH) - \tfrac12(SL+BL).

    Signals must already be lagged. The published factors also rebalance once a year in
    June and use specific accounting definitions, so results on real data will be close to
    but not identical with the official series.
    """
    table = double_sort(
        data,
        returns=returns,
        first=size,
        second=value,
        time=time,
        quantiles=([0.5], [0.3, 0.7]),
        weight=weight,
        breakpoint_filter=breakpoint_filter,
    )
    names = {(1, 1): "SL", (1, 2): "SM", (1, 3): "SH", (2, 1): "BL", (2, 2): "BM", (2, 3): "BH"}
    six = pd.DataFrame({label: table[key] for key, label in names.items()})
    if six.isna().any(axis=None):
        raise DataError("some of the six portfolios are empty in some periods")
    factors = pd.DataFrame(
        {
            "SMB": six[["SL", "SM", "SH"]].mean(axis=1) - six[["BL", "BM", "BH"]].mean(axis=1),
            "HML": six[["SH", "BH"]].mean(axis=1) - six[["SL", "BL"]].mean(axis=1),
        }
    )
    return pd.concat([factors, six], axis=1)
