"""Unit-root and stationarity tests.

ADF, Phillips-Perron, DF-GLS and Zivot-Andrews take the unit root as the null hypothesis;
KPSS takes stationarity as the null. Not rejecting a unit root is weak evidence for one:
these tests have low power against persistent but stationary series, which is why the two
kinds are read together in :func:`stationarity_summary`.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from arch import unitroot

from fin_econometrics.utils.design import as_series
from fin_econometrics.utils.exceptions import DataError, SpecificationError
from fin_econometrics.utils.results import HypothesisTest

Trend = Literal["n", "c", "ct", "ctt"]
LagMethod = Literal["aic", "bic", "t-stat", "maic"]

_TREND_TEXT = {
    "n": "no constant",
    "c": "constant",
    "ct": "constant and linear trend",
    "ctt": "constant, linear and quadratic trend",
    "t": "break in the trend only",
}
_MIN_OBSERVATIONS = 20


def _prepare(series: Any) -> pd.Series:
    values = as_series(series, "series", in_order=True)
    if len(values) < _MIN_OBSERVATIONS:
        raise DataError(f"unit-root tests need at least {_MIN_OBSERVATIONS} observations")
    if np.ptp(values.to_numpy()) == 0:
        raise DataError("the series is constant")
    return values


def _package(test: Any, name: str, null: str, alternative: str, trend: str) -> HypothesisTest:
    details = {
        "deterministic terms": _TREND_TEXT[trend],
        "lags": int(test.lags),
        "observations": int(test.nobs),
    }
    return HypothesisTest(
        name=name,
        statistic=float(test.stat),
        pvalue=float(test.pvalue),
        null=null,
        alternative=alternative,
        critical_values={key: float(value) for key, value in test.critical_values.items()},
        details=details,
        native=test,
    )


def adf(
    series: Any,
    *,
    trend: Trend = "c",
    lags: int | None = None,
    method: LagMethod = "aic",
    max_lags: int | None = None,
) -> HypothesisTest:
    r"""Augmented Dickey-Fuller test.

    Tests :math:`\gamma = 0` in

    .. math::
        \Delta y_t = \mu + \delta t + \gamma y_{t-1}
                     + \sum_{i=1}^{p} \phi_i \Delta y_{t-i} + \varepsilon_t .

    The statistic does not follow a t distribution; MacKinnon's approximation is used.

    Parameters
    ----------
    series
        Series without missing values, in time order.
    trend
        Deterministic terms. Include a trend (``"ct"``) when the series visibly trends:
        without it the test cannot reject a unit root for a trend-stationary series.
        Superfluous terms cost power.
    lags
        Fixed number of lagged differences. By default chosen by ``method``.
    method
        Criterion for the lag length.
    max_lags
        Upper limit of the lag search.
    """
    test = unitroot.ADF(_prepare(series), lags=lags, trend=trend, method=method, max_lags=max_lags)
    alternative = "trend stationary" if trend in ("ct", "ctt") else "stationary"
    return _package(test, "Augmented Dickey-Fuller test", "unit root", alternative, trend)


def phillips_perron(
    series: Any, *, trend: Literal["n", "c", "ct"] = "c", lags: int | None = None
) -> HypothesisTest:
    """Phillips-Perron test.

    It corrects the Dickey-Fuller statistic for serial correlation with a Newey-West
    variance instead of lagged differences. It is badly oversized when the errors have a
    large negative moving-average component, so do not rely on it alone.
    """
    test = unitroot.PhillipsPerron(_prepare(series), lags=lags, trend=trend)
    alternative = "trend stationary" if trend == "ct" else "stationary"
    return _package(test, "Phillips-Perron test", "unit root", alternative, trend)


def dfgls(
    series: Any,
    *,
    trend: Literal["c", "ct"] = "c",
    lags: int | None = None,
    method: LagMethod = "aic",
) -> HypothesisTest:
    """Elliott-Rothenberg-Stock DF-GLS test.

    An ADF test after GLS detrending, with clearly higher power than ADF against
    persistent stationary alternatives.
    """
    test = unitroot.DFGLS(_prepare(series), lags=lags, trend=trend, method=method)
    alternative = "trend stationary" if trend == "ct" else "stationary"
    return _package(test, "DF-GLS test", "unit root", alternative, trend)


def kpss(
    series: Any, *, trend: Literal["c", "ct"] = "c", lags: int | None = None
) -> HypothesisTest:
    """Kwiatkowski-Phillips-Schmidt-Shin test, whose null is stationarity.

    ``lags`` is the bandwidth of the long-run variance; the default is data dependent
    (Hobijn, Franses and Ooms, 2004).

    The test rejects too often for stationary but persistent series: in simulations with
    480 observations, a 5% test rejects in 7% of AR(1) samples with coefficient 0.4 and in
    13% with coefficient 0.8.
    """
    test = unitroot.KPSS(_prepare(series), lags=lags, trend=trend)
    null = "trend stationary" if trend == "ct" else "level stationary"
    return _package(test, "KPSS test", null, "unit root", trend)


def zivot_andrews(
    series: Any, *, trend: Literal["c", "t", "ct"] = "c", lags: int | None = None
) -> HypothesisTest:
    """Zivot-Andrews test: unit root against stationarity with one break at unknown date.

    ``trend`` says what breaks: the level (``"c"``), the trend (``"t"``) or both. A break
    can make a stationary series look like a random walk to the ADF test. The null has no
    break, so rejection does not prove that a break occurred.
    """
    test = unitroot.ZivotAndrews(_prepare(series), lags=lags, trend=trend)
    broken = {"c": "level", "t": "trend", "ct": "level and trend"}[trend]
    return _package(
        test,
        "Zivot-Andrews test",
        "unit root without a break",
        f"stationary with one break in the {broken}",
        trend,
    )


def stationarity_summary(
    data: pd.Series | pd.DataFrame,
    *,
    trend: Literal["c", "ct"] = "c",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Run ADF, Phillips-Perron and KPSS on each series and read them together.

    Returns
    -------
    pandas.DataFrame
        One row per series with the three p-values and a ``reading``:

        ``stationary``
            ADF rejects, KPSS does not.
        ``unit root``
            ADF does not reject, KPSS does.
        ``conflicting``
            Both reject; look for breaks, long memory or heavy tails.
        ``uninformative``
            Neither rejects; the sample is too short to tell.
    """
    frame = data.to_frame(data.name or "series") if isinstance(data, pd.Series) else data
    if not 0 < alpha < 1:
        raise SpecificationError("alpha must be between 0 and 1")
    readings = {
        (True, False): "stationary",
        (False, True): "unit root",
        (True, True): "conflicting",
        (False, False): "uninformative",
    }
    rows = {}
    for name in frame.columns:
        values = frame[name]
        tests = {
            "ADF": adf(values, trend=trend),
            "PP": phillips_perron(values, trend=trend),
            "KPSS": kpss(values, trend=trend),
        }
        row: dict[str, Any] = {f"{key} statistic": test.statistic for key, test in tests.items()}
        row |= {f"{key} p-value": test.pvalue for key, test in tests.items()}
        row["reading"] = readings[tests["ADF"].rejects(alpha), tests["KPSS"].rejects(alpha)]
        rows[name] = row
    return pd.DataFrame(rows).T.infer_objects()
