"""Stationarity, ARIMA, VAR, cointegration, structural breaks and forecast evaluation."""

from fin_econometrics.time_series.arima import (
    ArimaResult,
    ArimaSelection,
    fit_arima,
    residual_diagnostics,
    rolling_arima_forecast,
    select_arima,
)
from fin_econometrics.time_series.breaks import chow_test, cusum_test, sup_wald_test
from fin_econometrics.time_series.cointegration import (
    JohansenResult,
    VecmResult,
    engle_granger,
    fit_vecm,
    johansen,
)
from fin_econometrics.time_series.correlation import correlogram
from fin_econometrics.time_series.evaluation import diebold_mariano, forecast_accuracy
from fin_econometrics.time_series.stationarity import (
    adf,
    dfgls,
    kpss,
    phillips_perron,
    stationarity_summary,
    zivot_andrews,
)
from fin_econometrics.time_series.var import (
    VarResult,
    fit_var,
    granger_causality,
    impulse_responses,
    var_diagnostics,
    variance_decomposition,
)

__all__ = [
    "ArimaResult",
    "ArimaSelection",
    "JohansenResult",
    "VarResult",
    "VecmResult",
    "adf",
    "chow_test",
    "correlogram",
    "cusum_test",
    "dfgls",
    "diebold_mariano",
    "engle_granger",
    "fit_arima",
    "fit_var",
    "fit_vecm",
    "forecast_accuracy",
    "granger_causality",
    "impulse_responses",
    "johansen",
    "kpss",
    "phillips_perron",
    "residual_diagnostics",
    "rolling_arima_forecast",
    "select_arima",
    "stationarity_summary",
    "sup_wald_test",
    "var_diagnostics",
    "variance_decomposition",
    "zivot_andrews",
]
