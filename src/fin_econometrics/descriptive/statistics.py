"""Descriptive statistics for cross-sections, panels and return series."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from fin_econometrics.data.transforms import (
    annualize_return,
    annualize_volatility,
    cumulative_returns,
)
from fin_econometrics.data.validation import OutlierMethod, detect_outliers, numeric_columns
from fin_econometrics.utils.design import as_list, as_series, require_columns
from fin_econometrics.utils.exceptions import DataError
from fin_econometrics.utils.periods import require_time_order
from fin_econometrics.utils.results import significance_stars

CorrelationMethod = Literal["pearson", "spearman", "kendall"]
_DEFAULT_QUANTILES = (0.01, 0.25, 0.50, 0.75, 0.99)


def _quantile_label(quantile: float) -> str:
    return "Median" if quantile == 0.5 else f"P{100 * quantile:g}"


def _describe_column(column: pd.Series, quantiles: Sequence[float]) -> dict[str, float]:
    values = column.dropna().to_numpy(dtype=float)
    n = len(values)
    row: dict[str, float] = {
        "N": n,
        "Missing": len(column) - n,
        "Mean": values.mean() if n else np.nan,
        "SD": values.std(ddof=1) if n > 1 else np.nan,
        "Variance": values.var(ddof=1) if n > 1 else np.nan,
        "Skewness": stats.skew(values, bias=False) if n > 2 else np.nan,
        "Kurtosis": stats.kurtosis(values, bias=False) if n > 3 else np.nan,
        "Min": values.min() if n else np.nan,
    }
    for quantile in quantiles:
        row[_quantile_label(quantile)] = np.quantile(values, quantile) if n else np.nan
    row["Max"] = values.max() if n else np.nan
    return row


def summary_statistics(
    data: pd.DataFrame,
    columns: Sequence[str] | None = None,
    *,
    quantiles: Sequence[float] = _DEFAULT_QUANTILES,
) -> pd.DataFrame:
    """Summary table with one row per variable.

    Skewness and kurtosis are the small-sample adjusted versions. Kurtosis is excess
    kurtosis, so a normal distribution scores zero. ``N`` is per variable; regressions
    on several variables may use fewer observations.
    """
    names = numeric_columns(data, columns)
    table = pd.DataFrame({name: _describe_column(data[name], quantiles) for name in names}).T
    return table.astype({"N": int, "Missing": int})


def grouped_statistics(
    data: pd.DataFrame,
    by: str | Sequence[str],
    columns: Sequence[str] | None = None,
    *,
    statistics: Sequence[str] = ("count", "mean", "std", "median"),
) -> pd.DataFrame:
    """Return the chosen pandas statistics of each variable within groups."""
    groups = as_list(by)
    require_columns(data, groups)
    if columns is None:
        columns = [name for name in numeric_columns(data) if name not in groups]
    numeric_columns(data, columns)
    return data.groupby(groups, observed=True)[list(columns)].agg(list(statistics))


def compare_groups(
    data: pd.DataFrame, group: str, columns: Sequence[str] | None = None
) -> pd.DataFrame:
    """Compare means between two groups with Welch's t test.

    The table is descriptive. A difference in means is a causal effect only if group
    membership is as good as random. The test treats observations as independent, which
    repeated observations of the same firm are not.
    """
    require_columns(data, [group])
    levels = sorted(data[group].dropna().unique())
    if len(levels) != 2:
        raise DataError(f"{group!r} must have exactly two values, found {len(levels)}")
    if columns is None:
        columns = [name for name in numeric_columns(data) if name != group]
    rows = {}
    for name in numeric_columns(data, columns):
        first, second = (data.loc[data[group] == level, name].dropna() for level in levels)
        test = stats.ttest_ind(second, first, equal_var=False)
        pooled_sd = np.sqrt((first.var() + second.var()) / 2)
        rows[name] = {
            f"Mean ({levels[0]})": first.mean(),
            f"Mean ({levels[1]})": second.mean(),
            "Difference": second.mean() - first.mean(),
            "t": test.statistic,
            "p": test.pvalue,
            "Std. difference": (second.mean() - first.mean()) / pooled_sd,
            f"N ({levels[0]})": len(first),
            f"N ({levels[1]})": len(second),
        }
    return pd.DataFrame(rows).T


def correlation_matrix(
    data: pd.DataFrame,
    columns: Sequence[str] | None = None,
    *,
    method: CorrelationMethod = "pearson",
    listwise: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Correlations with p-values and the number of observations behind each.

    Parameters
    ----------
    data
        Input frame.
    columns
        Numeric columns, all by default.
    method
        Pearson measures linear association; Spearman and Kendall use ranks and are less
        sensitive to outliers.
    listwise
        Use only rows complete in all columns, so every pair shares one sample.

    Returns
    -------
    correlations, pvalues, counts
        Three square frames. The p-values assume independent observations.
    """
    names = numeric_columns(data, columns)
    values = data[names].astype(float)
    if listwise:
        values = values.dropna()
    functions = {
        "pearson": stats.pearsonr,
        "spearman": stats.spearmanr,
        "kendall": stats.kendalltau,
    }
    if method not in functions:
        raise DataError(f"unknown correlation method {method!r}")
    size = len(names)
    correlation, pvalue = np.eye(size), np.zeros((size, size))
    count = np.zeros((size, size), dtype=int)
    for i in range(size):
        count[i, i] = values.iloc[:, i].notna().sum()
        for j in range(i):
            pair = values.iloc[:, [i, j]].dropna()
            count[i, j] = count[j, i] = len(pair)
            if len(pair) < 3 or (pair.nunique() < 2).any():
                result: tuple[float, float] = (np.nan, np.nan)
            else:
                test = functions[method](pair.iloc[:, 0], pair.iloc[:, 1])
                result = (float(test.statistic), float(test.pvalue))
            correlation[i, j] = correlation[j, i] = result[0]
            pvalue[i, j] = pvalue[j, i] = result[1]
    return (
        pd.DataFrame(correlation, names, names),
        pd.DataFrame(pvalue, names, names),
        pd.DataFrame(count, names, names),
    )


def format_correlations(
    correlations: pd.DataFrame, pvalues: pd.DataFrame, *, decimals: int = 2
) -> pd.DataFrame:
    """Lower-triangular table of correlations with significance stars, ready to print."""
    values, significance = correlations.to_numpy(dtype=float), pvalues.to_numpy(dtype=float)
    table = pd.DataFrame("", correlations.index, correlations.columns, dtype=object)
    for i in range(len(table)):
        table.iloc[i, i] = f"{1:.{decimals}f}"
        for j in range(i):
            stars = significance_stars(significance[i, j])
            table.iloc[i, j] = f"{values[i, j]:.{decimals}f}{stars}"
    return table


def covariance_matrix(
    data: pd.DataFrame, columns: Sequence[str] | None = None, *, listwise: bool = True
) -> pd.DataFrame:
    """Sample covariance matrix.

    Listwise deletion is the default because pairwise deletion can give a matrix that is
    not positive semi-definite and therefore unusable for portfolio calculations.
    """
    values = data[numeric_columns(data, columns)].astype(float)
    return (values.dropna() if listwise else values).cov()


def distribution_analysis(values: pd.Series) -> pd.Series:
    """Moments, normality tests and a fitted Student-t for one variable.

    The Student-t degrees of freedom are estimated by maximum likelihood; values below
    about 10 mean clearly fatter tails than the normal.
    """
    series = as_series(values.dropna(), str(values.name or "values"))
    if len(series) < 8:
        raise DataError("distribution analysis needs at least 8 observations")
    if series.nunique() < 2:
        raise DataError("the variable is constant")
    jarque_bera = stats.jarque_bera(series)
    shapiro = stats.shapiro(series) if len(series) <= 5000 else None
    # The optimiser is not invariant to units, so it works on standardised values.
    center, spread = float(series.mean()), float(series.std())
    degrees, location, scale = stats.t.fit((series - center) / spread)
    location, scale = center + spread * location, spread * scale
    return pd.Series(
        {
            "n": len(series),
            "mean": series.mean(),
            "sd": series.std(),
            "skewness": stats.skew(series, bias=False),
            "excess_kurtosis": stats.kurtosis(series, bias=False),
            "jarque_bera": jarque_bera.statistic,
            "jarque_bera_p": jarque_bera.pvalue,
            "shapiro_wilk": shapiro.statistic if shapiro else np.nan,
            "shapiro_wilk_p": shapiro.pvalue if shapiro else np.nan,
            "t_df": degrees,
            "t_location": location,
            "t_scale": scale,
        },
        name=values.name,
    )


def return_analysis(
    returns: pd.Series | pd.DataFrame, periods_per_year: float, *, tail: float = 0.05
) -> pd.DataFrame:
    """Performance and tail statistics of simple returns, one column per asset.

    Value at risk and expected shortfall are historical and reported as positive losses.
    ``acf_squared_1`` well above zero is a sign of volatility clustering.
    """
    frame = returns.to_frame() if isinstance(returns, pd.Series) else returns
    require_time_order(frame.index, "returns")

    def analyse(column: pd.Series) -> dict[str, Any]:
        observed = as_series(column.dropna(), str(column.name))
        if len(observed) < 8:
            raise DataError(f"{column.name!r} has fewer than 8 returns")
        wealth = 1 + cumulative_returns(observed)
        peak = np.maximum.accumulate(np.append(1.0, wealth))[1:]
        cutoff = observed.quantile(tail)
        demeaned = observed - observed.mean()
        volatility = annualize_volatility(observed, periods_per_year)
        mean = annualize_return(observed, periods_per_year, method="arithmetic")
        return {
            "n": len(observed),
            "annual_mean": mean,
            "annual_growth": annualize_return(observed, periods_per_year),
            "annual_volatility": volatility,
            "mean_over_volatility": mean / volatility if volatility > 0 else np.nan,
            "skewness": stats.skew(observed, bias=False),
            "excess_kurtosis": stats.kurtosis(observed, bias=False),
            "max_drawdown": float((wealth / peak - 1).min()),
            f"var_{tail:g}": -cutoff,
            f"es_{tail:g}": -observed[observed <= cutoff].mean(),
            "acf_1": observed.autocorr(1),
            "acf_squared_1": (demeaned**2).autocorr(1),
        }

    return pd.DataFrame({name: analyse(frame[name]) for name in frame.columns})


def rolling_statistics(
    values: pd.Series, window: int, *, min_periods: int | None = None
) -> pd.DataFrame:
    """Backward-looking rolling mean, standard deviation, skewness, kurtosis and extremes."""
    if window < 4:
        raise DataError("window must be at least 4 to compute kurtosis")
    require_time_order(values.index, "values")
    rolling = values.rolling(window, min_periods=min_periods)
    return pd.DataFrame(
        {
            "mean": rolling.mean(),
            "sd": rolling.std(),
            "skewness": rolling.skew(),
            "kurtosis": rolling.kurt(),
            "min": rolling.min(),
            "max": rolling.max(),
        }
    )


def cross_sectional_summary(
    data: pd.DataFrame, time: str, columns: Sequence[str] | None = None
) -> pd.DataFrame:
    """Time-series averages of cross-sectional statistics, as in empirical asset pricing.

    Each statistic is computed within every period and then averaged over periods, so a
    period with many stocks does not get a larger weight.
    """
    require_columns(data, [time])
    if columns is None:
        columns = [name for name in numeric_columns(data) if name != time]
    names = numeric_columns(data, columns)
    rows = {}
    for name in names:
        grouped = data.groupby(time)[name]
        rows[name] = {
            "Mean": grouped.mean().mean(),
            "SD": grouped.std().mean(),
            "Skewness": grouped.skew().mean(),
            "P5": grouped.quantile(0.05).mean(),
            "Median": grouped.median().mean(),
            "P95": grouped.quantile(0.95).mean(),
            "Average N": grouped.count().mean(),
            "Periods": int((grouped.count() > 0).sum()),
        }
    return pd.DataFrame(rows).T


def outlier_analysis(
    data: pd.DataFrame,
    columns: Sequence[str] | None = None,
    *,
    method: OutlierMethod = "iqr",
    threshold: float | None = None,
) -> pd.DataFrame:
    """Count outliers and show how much they move the mean and standard deviation."""
    names = numeric_columns(data, columns)
    flags = detect_outliers(data, names, method=method, threshold=threshold)
    rows = {}
    for name in names:
        values, kept = data[name].astype(float), data.loc[~flags[name], name].astype(float)
        rows[name] = {
            "n_outliers": int(flags[name].sum()),
            "share": flags[name].sum() / values.notna().sum(),
            "mean": values.mean(),
            "mean_without": kept.mean(),
            "sd": values.std(),
            "sd_without": kept.std(),
        }
    return pd.DataFrame(rows).T.astype({"n_outliers": int})
