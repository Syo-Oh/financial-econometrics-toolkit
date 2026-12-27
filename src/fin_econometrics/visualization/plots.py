"""Standard figures for financial and econometric data.

Every function returns a matplotlib ``Figure`` and accepts ``title``, ``xlabel``,
``ylabel``, ``style`` and, for single-panel figures, an existing ``ax``. Long time series
of many observations are drawn as they are: nothing is smoothed or thinned.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure, SubFigure
from scipy import stats

from fin_econometrics.data.validation import numeric_columns
from fin_econometrics.utils.design import require_columns
from fin_econometrics.utils.exceptions import DataError
from fin_econometrics.utils.results import EstimationResult
from fin_econometrics.visualization.style import (
    DIVERGING,
    INK,
    MUTED,
    PALETTE,
    PlotStyle,
    figure_axes,
    label_axes,
)

AnyFigure = Figure | SubFigure
_REFERENCE = {"color": MUTED, "linewidth": 1.1, "linestyle": (0, (5, 3))}


def _columns(data: pd.Series | pd.DataFrame) -> pd.DataFrame:
    frame = data.to_frame(data.name or "value") if isinstance(data, pd.Series) else data
    if frame.shape[1] > len(PALETTE):
        raise DataError(
            f"{frame.shape[1]} series cannot be told apart in one figure; plot at most "
            f"{len(PALETTE)} or use several panels"
        )
    if not frame.notna().any(axis=None):
        raise DataError("there is nothing to plot: all values are missing")
    if isinstance(frame.index, pd.PeriodIndex):
        frame = frame.set_axis(frame.index.to_timestamp(), axis=0)
    return frame


def _observed(values: pd.Series, minimum: int = 1) -> np.ndarray:
    """Return the non-missing values, which must vary if a shape is to be shown."""
    observed = values.dropna().to_numpy(dtype=float)
    if len(observed) < minimum:
        raise DataError(f"{values.name!r}: {len(observed)} values, at least {minimum} are needed")
    if minimum > 1 and np.ptp(observed) == 0:
        raise DataError(f"{values.name!r} is constant, so it has no distribution to show")
    return observed


def plot_time_series(
    data: pd.Series | pd.DataFrame,
    *,
    shade: Mapping[str, tuple[Any, Any]] | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    style: PlotStyle | None = None,
    ax: Axes | None = None,
) -> AnyFigure:
    """Line plot of one or more series that share a unit.

    Series with different units belong in separate figures: a second y-axis suggests a
    relation that depends only on the chosen scales. ``shade`` marks named periods.
    """
    frame = _columns(data)
    dates = isinstance(frame.index, pd.DatetimeIndex)
    with figure_axes(style, ax) as (figure, axes):
        for color, name in zip(PALETTE, frame.columns, strict=False):
            axes.plot(frame.index, frame[name], color=color, label=str(name))
        for name, period in (shade or {}).items():
            start, end = map(pd.Timestamp, period) if dates else period
            axes.axvspan(start, end, color=MUTED, alpha=0.12, linewidth=0)
            axes.annotate(
                name, (start, 1), xycoords=("data", "axes fraction"), va="top", color=MUTED,
                fontsize="small", xytext=(3, -3), textcoords="offset points",
            )  # fmt: skip
        if frame.shape[1] > 1:
            axes.legend()
        axes.margins(x=0.01)
        label_axes(axes, title, xlabel, ylabel)
    return figure


def plot_histogram(
    values: pd.Series,
    *,
    bins: int | str = "fd",
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = "Count",
    style: PlotStyle | None = None,
    ax: Axes | None = None,
) -> AnyFigure:
    """Histogram; the default bin width follows Freedman and Diaconis."""
    observed = _observed(values)
    with figure_axes(style, ax) as (figure, axes):
        axes.hist(observed, bins=bins, color=PALETTE[0], edgecolor="white", linewidth=0.8)
        axes.grid(axis="x", visible=False)
        label_axes(axes, title, str(values.name or "") if xlabel is None else xlabel, ylabel)
    return figure


def plot_return_distribution(
    returns: pd.Series,
    *,
    bins: int | str = "fd",
    title: str | None = None,
    xlabel: str | None = "Return",
    ylabel: str | None = "Density",
    style: PlotStyle | None = None,
    ax: Axes | None = None,
) -> AnyFigure:
    """Histogram of returns with fitted normal and Student-t densities."""
    observed = _observed(returns, minimum=8)
    grid = np.linspace(observed.min(), observed.max(), 400)
    degrees, location, scale = stats.t.fit(observed)
    with figure_axes(style, ax) as (figure, axes):
        axes.hist(observed, bins=bins, density=True, color="#b6d5f8", edgecolor="white", lw=0.5)
        normal = stats.norm.pdf(grid, observed.mean(), observed.std(ddof=1))
        axes.plot(grid, normal, color=PALETTE[1], label="Normal")
        student = stats.t.pdf(grid, degrees, location, scale)
        axes.plot(grid, student, color=PALETTE[0], label=f"Student-t (df = {degrees:.1f})")
        axes.grid(axis="x", visible=False)
        axes.legend()
        label_axes(axes, title, xlabel, ylabel)
    return figure


def plot_qq(
    values: pd.Series,
    *,
    distribution: str = "norm",
    shape: Sequence[float] = (),
    title: str | None = None,
    xlabel: str | None = "Theoretical quantiles",
    ylabel: str | None = "Sample quantiles",
    style: PlotStyle | None = None,
    ax: Axes | None = None,
) -> AnyFigure:
    """Q-Q plot of standardised values against a scipy distribution.

    Points above the line on the right and below it on the left mean fat tails.
    """
    observed = _observed(values, minimum=3)
    standardized = np.sort((observed - observed.mean()) / observed.std(ddof=1))
    reference = getattr(stats, distribution)(*shape)
    if not np.isfinite(reference.std()):
        raise DataError(f"{distribution}{tuple(shape)} has no finite variance to standardise by")
    probabilities = (np.arange(1, len(observed) + 1) - 0.5) / len(observed)
    theoretical = reference.ppf(probabilities) / reference.std()
    with figure_axes(style, ax) as (figure, axes):
        limits = [min(theoretical[0], standardized[0]), max(theoretical[-1], standardized[-1])]
        axes.plot(limits, limits, **_REFERENCE)
        axes.scatter(theoretical, standardized, s=14, color=PALETTE[0], linewidths=0)
        label_axes(axes, title, xlabel, ylabel)
    return figure


def plot_correlation_heatmap(
    correlations: pd.DataFrame,
    *,
    annotate: bool = True,
    title: str | None = None,
    style: PlotStyle | None = None,
    ax: Axes | None = None,
) -> AnyFigure:
    """Lower triangle of a correlation matrix on a fixed scale from -1 to 1."""
    values = correlations.to_numpy(dtype=float)
    size = len(values)
    masked = np.ma.masked_array(values, np.triu(np.ones_like(values, dtype=bool), k=1))
    side = max(4.0, 0.62 * size + 1.5)
    style = style or PlotStyle(width=side + 0.6, height=side)
    colormap = LinearSegmentedColormap.from_list("blue_red", DIVERGING)
    with figure_axes(style, ax) as (figure, axes):
        image = axes.imshow(masked, cmap=colormap, vmin=-1, vmax=1)
        axes.set_xticks(range(size), correlations.columns, rotation=45, ha="right")
        axes.set_yticks(range(size), correlations.index)
        axes.grid(visible=False)
        axes.tick_params(length=0)
        axes.spines[:].set_visible(False)
        axes.set_xticks(np.arange(size + 1) - 0.5, minor=True)
        axes.set_yticks(np.arange(size + 1) - 0.5, minor=True)
        axes.grid(which="minor", color="white", linewidth=2)
        axes.tick_params(which="minor", length=0)
        if annotate:
            for i in range(size):
                for j in range(i + 1):
                    color = "white" if abs(values[i, j]) > 0.55 else INK
                    text = f"{values[i, j]:.2f}"
                    axes.text(j, i, text, ha="center", va="center", color=color, fontsize="small")
        bar = figure.colorbar(image, ax=axes, shrink=0.8)
        bar.outline.set_visible(False)
        label_axes(axes, title, None, None)
    return figure


def plot_rolling_volatility(
    returns: pd.Series | pd.DataFrame,
    window: int,
    *,
    periods_per_year: float | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    style: PlotStyle | None = None,
    ax: Axes | None = None,
) -> AnyFigure:
    """Rolling standard deviation of returns, annualised when requested."""
    from fin_econometrics.data.transforms import rolling_std

    volatility = rolling_std(_columns(returns), window, periods_per_year=periods_per_year)
    if ylabel is None:
        ylabel = f"{window}-period volatility" + (", annualised" if periods_per_year else "")
    return plot_time_series(
        volatility, title=title, xlabel=xlabel, ylabel=ylabel, style=style, ax=ax
    )


def plot_scatter(
    data: pd.DataFrame,
    x: str,
    y: str,
    *,
    fit_line: bool = True,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    style: PlotStyle | None = None,
    ax: Axes | None = None,
) -> AnyFigure:
    """Scatter plot with an optional least-squares line."""
    require_columns(data, [x, y])
    pairs = data[[x, y]].dropna().astype(float)
    alpha = 0.7 if len(pairs) < 1000 else 0.3
    with figure_axes(style, ax) as (figure, axes):
        axes.scatter(pairs[x], pairs[y], s=16, color=PALETTE[0], alpha=alpha, linewidths=0)
        if fit_line:
            slope, intercept = np.polyfit(pairs[x], pairs[y], 1)
            ends = np.array([pairs[x].min(), pairs[x].max()])
            label = f"OLS: slope = {slope:.3g}"
            axes.plot(ends, intercept + slope * ends, color=PALETTE[1], label=label)
            axes.legend()
        label_axes(axes, title, xlabel or x, ylabel or y)
    return figure


def plot_box(
    data: pd.DataFrame,
    columns: Sequence[str] | None = None,
    *,
    by: str | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    style: PlotStyle | None = None,
    ax: Axes | None = None,
) -> AnyFigure:
    """Box plots of several columns, or of one column by group.

    Boxes span the quartiles, whiskers reach 1.5 interquartile ranges, and points beyond
    are drawn individually.
    """
    if by is not None:
        names = numeric_columns(data, columns)
        if len(names) != 1:
            raise DataError("choose exactly one column when grouping")
        require_columns(data, [by])
        groups = {str(key): g.dropna() for key, g in data.groupby(by)[names[0]]}
        ylabel = names[0] if ylabel is None else ylabel
        xlabel = by if xlabel is None else xlabel
    else:
        groups = {name: data[name].dropna() for name in numeric_columns(data, columns)}
    with figure_axes(style, ax) as (figure, axes):
        axes.boxplot(
            list(groups.values()),
            tick_labels=list(groups),
            patch_artist=True,
            widths=0.5,
            boxprops={"facecolor": "#b6d5f8", "edgecolor": PALETTE[0]},
            medianprops={"color": INK, "linewidth": 1.6},
            whiskerprops={"color": PALETTE[0]},
            capprops={"color": PALETTE[0]},
            flierprops={"marker": "o", "markersize": 3, "markerfacecolor": PALETTE[0],
                        "markeredgewidth": 0, "alpha": 0.5},
        )  # fmt: skip
        axes.grid(axis="x", visible=False)
        label_axes(axes, title, xlabel, ylabel)
    return figure


def plot_ecdf(
    data: pd.Series | pd.DataFrame,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = "Cumulative share",
    style: PlotStyle | None = None,
    ax: Axes | None = None,
) -> AnyFigure:
    """Empirical distribution functions; unlike histograms they need no bin choice."""
    frame = _columns(data)
    with figure_axes(style, ax) as (figure, axes):
        for color, name in zip(PALETTE, frame.columns, strict=False):
            axes.ecdf(frame[name].dropna(), color=color, label=str(name))
        if frame.shape[1] > 1:
            axes.legend()
        label_axes(axes, title, xlabel, ylabel)
    return figure


def plot_coefficients(
    result: EstimationResult,
    names: Sequence[str] | None = None,
    *,
    labels: Mapping[str, str] | None = None,
    level: float = 0.95,
    title: str | None = None,
    xlabel: str | None = None,
    style: PlotStyle | None = None,
    ax: Axes | None = None,
) -> AnyFigure:
    """Point estimates with confidence intervals, one row per coefficient."""
    names = list(names or [name for name in result.params.index if name != "Intercept"])
    interval = result.conf_int(level).loc[names]
    estimates = result.params[names]
    style = style or PlotStyle(height=max(2.2, 0.38 * len(names) + 1.2))
    positions = np.arange(len(names))[::-1]
    with figure_axes(style, ax) as (figure, axes):
        axes.axvline(0, **_REFERENCE)
        axes.hlines(positions, interval["lower"], interval["upper"], color=PALETTE[0], lw=1.8)
        axes.scatter(estimates, positions, s=36, color=PALETTE[0], zorder=3)
        axes.set_yticks(positions, [(labels or {}).get(name, name) for name in names])
        axes.set_ylim(-0.6, len(names) - 0.4)
        axes.grid(axis="y", visible=False)
        text = f"Estimate and {level:.0%} confidence interval" if xlabel is None else xlabel
        label_axes(axes, title, text, None)
    return figure


def plot_event_time(
    estimates: pd.DataFrame,
    *,
    reference_period: int | None = -1,
    title: str | None = None,
    xlabel: str | None = "Periods relative to treatment",
    ylabel: str | None = "Effect",
    style: PlotStyle | None = None,
    ax: Axes | None = None,
) -> AnyFigure:
    """Event-study plot from a frame indexed by event time.

    Parameters
    ----------
    estimates
        Columns ``coef``, ``lower`` and ``upper``; optional ``sup_lower`` and
        ``sup_upper`` add simultaneous bands as thin outer lines.
    reference_period
        Omitted period, drawn as a hollow marker at zero.
    title, xlabel, ylabel, style, ax
        As in the other plotting functions.
    """
    require_columns(estimates, ["coef", "lower", "upper"])
    with figure_axes(style, ax) as (figure, axes):
        axes.axhline(0, color=MUTED, linewidth=1.0)
        axes.axvline(-0.5, **_REFERENCE)
        if {"sup_lower", "sup_upper"} <= set(estimates.columns):
            axes.vlines(
                estimates.index, estimates["sup_lower"], estimates["sup_upper"],
                color=PALETTE[0], lw=0.8, label="Simultaneous band",
            )  # fmt: skip
        axes.vlines(
            estimates.index, estimates["lower"], estimates["upper"],
            color=PALETTE[0], lw=2.2, label="Pointwise interval",
        )  # fmt: skip
        axes.scatter(estimates.index, estimates["coef"], s=34, color=PALETTE[0], zorder=3)
        if reference_period is not None and reference_period not in estimates.index:
            axes.scatter(
                [reference_period], [0], s=34, facecolor="white", edgecolor=PALETTE[0], zorder=3
            )
        if "sup_lower" in estimates.columns:
            axes.legend()
        axes.xaxis.get_major_locator().set_params(integer=True)
        axes.grid(axis="x", visible=False)
        label_axes(axes, title, xlabel, ylabel)
    return figure


def plot_forecast(
    history: pd.Series,
    forecast: pd.DataFrame,
    *,
    actual: pd.Series | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    style: PlotStyle | None = None,
    ax: Axes | None = None,
) -> AnyFigure:
    """History, forecast and forecast interval.

    ``forecast`` needs the columns ``mean``, ``lower`` and ``upper``.
    """
    require_columns(forecast, ["mean", "lower", "upper"])
    with figure_axes(style, ax) as (figure, axes):
        axes.plot(history.index, history, color=INK, linewidth=1.3, label="Observed")
        band = {"color": PALETTE[0], "alpha": 0.15, "linewidth": 0, "label": "Forecast interval"}
        axes.fill_between(forecast.index, forecast["lower"], forecast["upper"], **band)
        axes.plot(forecast.index, forecast["mean"], color=PALETTE[0], label="Forecast")
        if actual is not None:
            axes.plot(actual.index, actual, color=PALETTE[1], linewidth=1.3, label="Realised")
        axes.legend()
        axes.margins(x=0.01)
        label_axes(axes, title, xlabel, ylabel)
    return figure


def plot_correlogram(
    table: pd.DataFrame, *, title: str | None = None, style: PlotStyle | None = None
) -> AnyFigure:
    """ACF and PACF panels from :func:`fin_econometrics.time_series.correlogram`."""
    with figure_axes(style, columns=2, sharey=True) as (figure, axes):
        for panel, (name, text) in zip(
            axes, (("acf", "Autocorrelation"), ("pacf", "Partial autocorrelation")), strict=True
        ):
            panel.axhspan(
                -table["bound"].max(), table["bound"].max(), color=MUTED, alpha=0.12, lw=0
            )
            panel.vlines(table.index, 0, table[name], color=PALETTE[0], lw=2)
            panel.scatter(table.index, table[name], s=16, color=PALETTE[0], zorder=3)
            panel.axhline(0, color=MUTED, linewidth=0.8)
            panel.grid(axis="x", visible=False)
            label_axes(panel, text, "Lag", None)
        if title is not None:
            figure.suptitle(title, x=0.01, ha="left", fontweight="bold")
    return figure


def plot_impulse_responses(
    responses: pd.DataFrame, *, title: str | None = None, style: PlotStyle | None = None
) -> AnyFigure:
    """Grid of impulse responses from ``impulse_responses`` in long format.

    Expects the columns ``impulse``, ``response``, ``horizon``, ``estimate`` and, when
    available, ``lower`` and ``upper``.
    """
    require_columns(responses, ["impulse", "response", "horizon", "estimate"])
    impulses = list(dict.fromkeys(responses["impulse"]))
    targets = list(dict.fromkeys(responses["response"]))
    style = style or PlotStyle(width=3.0 * len(impulses) + 0.5, height=2.8)
    grid: dict[str, Any] = {
        "rows": len(targets),
        "columns": len(impulses),
        "squeeze": False,
        "sharex": True,
    }
    with figure_axes(style, **grid) as (figure, axes):
        for i, target in enumerate(targets):
            for j, impulse in enumerate(impulses):
                chosen = (responses["impulse"] == impulse) & (responses["response"] == target)
                part, panel = responses[chosen], axes[i, j]
                panel.axhline(0, color=MUTED, linewidth=0.9)
                if {"lower", "upper"} <= set(part.columns):
                    band = {"color": PALETTE[0], "alpha": 0.15, "linewidth": 0}
                    panel.fill_between(part["horizon"], part["lower"], part["upper"], **band)
                panel.plot(part["horizon"], part["estimate"], color=PALETTE[0])
                panel.set_title(
                    f"{impulse} \u2192 {target}", fontsize="medium", fontweight="normal"
                )
                panel.margins(x=0.01)
                if i == len(targets) - 1:
                    panel.set_xlabel("Horizon")
        if title is not None:
            figure.suptitle(title, x=0.01, ha="left", fontweight="bold")
    return figure


def plot_discontinuity(
    data: pd.DataFrame,
    outcome: str,
    score: str,
    cutoff: float,
    *,
    bins: int = 20,
    bandwidth: float | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    style: PlotStyle | None = None,
    ax: Axes | None = None,
) -> AnyFigure:
    """Binned means on both sides of a cutoff with separate linear fits.

    The fits use observations within ``bandwidth`` of the cutoff (default: all) and are a
    visual aid only; use :func:`fin_econometrics.causal.regression_discontinuity` for
    inference.
    """
    require_columns(data, [outcome, score])
    sample = data[[outcome, score]].dropna().astype(float)
    if bandwidth is not None:
        sample = sample[(sample[score] - cutoff).abs() <= bandwidth]
    with figure_axes(style, ax) as (figure, axes):
        for side in (sample[sample[score] < cutoff], sample[sample[score] >= cutoff]):
            if len(side) < 3:
                raise DataError("too few observations on one side of the cutoff")
            groups = side.groupby(pd.cut(side[score], bins), observed=True).mean()
            axes.scatter(groups[score], groups[outcome], s=22, color=PALETTE[0], linewidths=0)
            slope, intercept = np.polyfit(side[score], side[outcome], 1)
            ends = np.array([side[score].min(), side[score].max()])
            axes.plot(ends, intercept + slope * ends, color=PALETTE[1])
        axes.axvline(cutoff, **_REFERENCE)
        label_axes(axes, title, xlabel or score, ylabel or f"{outcome} (binned mean)")
    return figure
