"""Publication-ready figures with matplotlib."""

from fin_econometrics.visualization.plots import (
    plot_box,
    plot_coefficients,
    plot_correlation_heatmap,
    plot_correlogram,
    plot_discontinuity,
    plot_ecdf,
    plot_event_time,
    plot_forecast,
    plot_histogram,
    plot_impulse_responses,
    plot_qq,
    plot_return_distribution,
    plot_rolling_volatility,
    plot_scatter,
    plot_time_series,
)
from fin_econometrics.visualization.style import PALETTE, PlotStyle, save_figure

__all__ = [
    "PALETTE",
    "PlotStyle",
    "plot_box",
    "plot_coefficients",
    "plot_correlation_heatmap",
    "plot_correlogram",
    "plot_discontinuity",
    "plot_ecdf",
    "plot_event_time",
    "plot_forecast",
    "plot_histogram",
    "plot_impulse_responses",
    "plot_qq",
    "plot_return_distribution",
    "plot_rolling_volatility",
    "plot_scatter",
    "plot_time_series",
    "save_figure",
]
