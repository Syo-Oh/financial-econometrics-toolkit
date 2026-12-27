"""AR, MA, ARMA, ARIMA, SARIMA and SARIMAX models.

All of them are special cases of one state-space model estimated by maximum likelihood,
so one function covers them: ``order=(p, d, q)``, ``seasonal_order=(P, D, Q, s)`` and
optional exogenous regressors.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from fin_econometrics.diagnostics.residuals import arch_lm, jarque_bera, ljung_box
from fin_econometrics.utils.design import as_series
from fin_econometrics.utils.exceptions import (
    DataError,
    EstimationError,
    EstimationWarning,
    SpecificationError,
)
from fin_econometrics.utils.results import EstimationResult, SampleInfo, stack_tests

Order = tuple[int, int, int]
SeasonalOrder = tuple[int, int, int, int]
NO_SEASON: SeasonalOrder = (0, 0, 0, 0)


@dataclass(frozen=True)
class ArimaResult(EstimationResult):
    """Estimated ARIMA-type model.

    All results are in the units of the data. Only ``native`` refers to the series divided
    by ``scale`` (and regressors divided by ``exog_scale``), because the optimiser is
    unreliable for very small or large numbers such as yield changes in decimals.
    """

    order: Order = (0, 0, 0)
    seasonal_order: SeasonalOrder = NO_SEASON
    residuals: pd.Series = field(default_factory=pd.Series, repr=False, compare=False)
    index: pd.Index = field(default_factory=lambda: pd.RangeIndex(0), repr=False, compare=False)
    converged: bool = True
    scale: float = 1.0
    exog_scale: tuple[float, ...] = ()

    @property
    def arma_parameters(self) -> int:
        """Number of AR and MA coefficients, the degrees of freedom used in Ljung-Box."""
        p, _, q = self.order
        P, _, Q, _ = self.seasonal_order
        return p + q + P + Q

    def forecast(
        self, horizon: int, *, level: float = 0.95, exog: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        """Forecast ``horizon`` steps ahead with intervals.

        The intervals assume normal errors with constant variance and treat the estimated
        parameters as known, so they are too narrow in small samples and in turbulent
        periods. Models with regressors need their future values in ``exog``.
        """
        if horizon < 1:
            raise SpecificationError("horizon must be at least 1")
        names = self.spec["exog"]
        if names and (exog is None or len(exog) != horizon):
            raise SpecificationError(f"provide {horizon} future values of {names} in exog")
        future = None
        if names and exog is not None:
            future = exog[names].to_numpy(dtype=float) / np.asarray(self.exog_scale)
        prediction = self.native.get_forecast(horizon, exog=future)
        bounds = np.asarray(prediction.conf_int(alpha=1 - level)) * self.scale
        return pd.DataFrame(
            {
                "mean": np.asarray(prediction.predicted_mean) * self.scale,
                "std_error": np.asarray(prediction.se_mean) * self.scale,
                "lower": bounds[:, 0],
                "upper": bounds[:, 1],
            },
            index=future_index(self.index, horizon),
        )


def future_index(index: pd.Index, horizon: int) -> pd.Index:
    """Continue an index by ``horizon`` steps, or number the steps if that is ambiguous."""
    if isinstance(index, pd.DatetimeIndex) and len(index) > 2:
        frequency = index.freq or pd.infer_freq(index)
        if frequency is not None:
            return pd.date_range(index[-1], periods=horizon + 1, freq=frequency)[1:]
    if isinstance(index, pd.PeriodIndex):
        return pd.period_range(index[-1] + 1, periods=horizon)
    if isinstance(index, pd.RangeIndex):
        return pd.RangeIndex(index[-1] + index.step, index[-1] + (horizon + 1) * index.step,
                             index.step)  # fmt: skip
    return pd.RangeIndex(1, horizon + 1, name="step")


def fit_arima(
    series: pd.Series,
    order: Order,
    *,
    seasonal_order: SeasonalOrder = NO_SEASON,
    trend: Literal["n", "c", "t", "ct"] | None = None,
    exog: pd.DataFrame | None = None,
    robust: bool = False,
) -> ArimaResult:
    r"""Estimate an ARIMA-type model by exact maximum likelihood.

    .. math::
        \phi(L)\Phi(L^s)(1-L)^d(1-L^s)^D (y_t - \mu_t - x_t'\beta)
        = \theta(L)\Theta(L^s)\varepsilon_t

    Parameters
    ----------
    series
        Series without missing values, in time order.
    order
        ``(p, d, q)``. Examples: AR(2) is ``(2, 0, 0)``, MA(1) is ``(0, 0, 1)``.
    seasonal_order
        ``(P, D, Q, s)`` with season length ``s``.
    trend
        Deterministic part :math:`\mu_t`. The default is a constant for undifferenced
        models and nothing otherwise. Use ``"t"`` for a drift in a model with d = 1. The
        constant is the mean of the process, not the intercept of the AR equation.
    exog
        Regressors with ARMA errors. Their coefficients are regression slopes.
    robust
        Sandwich standard errors that remain valid for non-normal errors.
    """
    y = as_series(series, "series", in_order=True)
    regressors = _check_exog(exog, y)
    minimum = sum(order) + sum(seasonal_order[:3]) + order[1]
    minimum += (seasonal_order[0] + seasonal_order[1] + seasonal_order[2]) * seasonal_order[3]
    if len(y) < max(10, 2 * minimum):
        raise DataError(f"{len(y)} observations are too few for order {order} {seasonal_order}")

    names = [] if regressors is None else list(regressors.columns)
    scale = _typical_change(y.to_numpy(), order, seasonal_order)
    exog_scale = [] if regressors is None else [float(s) or 1.0 for s in regressors.std()]
    with warnings.catch_warnings():
        # Starting values are searched numerically; only the final outcome matters, and
        # convergence is checked explicitly below.
        warnings.filterwarnings("ignore", message="Non-(stationary|invertible) starting")
        warnings.filterwarnings("ignore", message="Maximum Likelihood optimization failed")
        try:
            model = ARIMA(
                y.reset_index(drop=True) / scale,
                exog=None if regressors is None else regressors.reset_index(drop=True) / exog_scale,
                order=order,
                seasonal_order=seasonal_order,
                trend=trend,
            )
            native = model.fit(cov_type="robust_approx" if robust else None)
        except (ValueError, np.linalg.LinAlgError) as error:
            raise EstimationError(f"ARIMA{order}{seasonal_order} failed: {error}") from error

    notes = []
    converged = bool((getattr(native, "mle_retvals", None) or {}).get("converged", True))
    if not converged:
        notes.append("the optimiser did not converge; estimates are unreliable")
        warnings.warn(notes[-1], EstimationWarning, stacklevel=2)
    roots = [*np.abs(native.arroots), *np.abs(native.maroots)]
    if roots and min(roots) < 1.01:
        notes.append(
            "an AR or MA root is close to the unit circle: consider another degree of "
            "differencing or fewer parameters"
        )
    skipped = order[1] + seasonal_order[1] * seasonal_order[3]
    # Back to the units of the data: deterministic terms scale with y, slopes with y / x,
    # the innovation variance with y squared; ARMA coefficients have no unit.
    unit = pd.Series(scale, native.params.index)
    unit[unit.index.str.startswith(("ar.", "ma."))] = 1.0
    unit["sigma2"] = scale**2
    for name, size in zip(names, exog_scale, strict=True):
        unit[name] = scale / size
    params = native.params * unit
    shift = float(native.nobs_effective) * np.log(scale)
    return ArimaResult(
        estimator=_name(order, seasonal_order, bool(names)),
        dependent=str(series.name or "y") if isinstance(series, pd.Series) else "y",
        params=params.rename("coef"),
        cov=pd.DataFrame(
            np.asarray(native.cov_params()) * np.outer(unit, unit), params.index, params.index
        ),
        nobs=int(native.nobs),
        cov_description="robust (sandwich)" if robust else "maximum likelihood (OPG)",
        df_inference=None,
        fit_stats={
            "loglik": float(native.llf) - shift,
            "aic": float(native.aic) + 2 * shift,
            "bic": float(native.bic) + 2 * shift,
            "hqic": float(native.hqic) + 2 * shift,
        },
        spec={
            "order": order,
            "seasonal_order": seasonal_order,
            "trend": trend,
            "exog": names,
            "robust": robust,
        },
        sample=SampleInfo(len(y), len(y)),
        notes=tuple(notes),
        native=native,
        order=order,
        seasonal_order=seasonal_order,
        # The first residuals of a differenced model only reflect the unknown start.
        residuals=pd.Series(np.asarray(native.resid) * scale, y.index, name="residual").iloc[
            skipped:
        ],
        index=y.index,
        converged=converged,
        scale=scale,
        exog_scale=tuple(exog_scale),
    )


def _typical_change(y: np.ndarray, order: Order, seasonal: SeasonalOrder) -> float:
    """Standard deviation of the series after differencing, or 1 if it is constant."""
    for _ in range(order[1]):
        y = np.diff(y)
    for _ in range(seasonal[1]):
        y = y[seasonal[3] :] - y[: -seasonal[3]]
    size = float(np.std(y))
    return size if size > 0 else 1.0


def _check_exog(exog: pd.DataFrame | None, y: pd.Series) -> pd.DataFrame | None:
    if exog is None:
        return None
    if not isinstance(exog, pd.DataFrame):
        raise DataError("exog must be a DataFrame")
    if not exog.index.equals(y.index):
        raise DataError("exog and series must have the same index")
    if exog.isna().any(axis=None):
        raise DataError("exog has missing values")
    return exog.astype(float)


def _name(order: Order, seasonal: SeasonalOrder, exogenous: bool) -> str:
    p, d, q = order
    if seasonal != NO_SEASON:
        return f"{'SARIMAX' if exogenous else 'SARIMA'}{order}{seasonal}".replace(" ", "")
    suffix = " with regressors" if exogenous else ""
    if d:
        return f"ARIMA({p},{d},{q}){suffix}"
    if p and q:
        return f"ARMA({p},{q}){suffix}"
    return (f"AR({p})" if p else f"MA({q})" if q else "White noise") + suffix


@dataclass(frozen=True)
class ArimaSelection:
    """Outcome of an order search: the full table and the best model."""

    table: pd.DataFrame
    best: ArimaResult
    criterion: str


def select_arima(
    series: pd.Series,
    *,
    d: int,
    max_p: int = 3,
    max_q: int = 3,
    seasonal_order: SeasonalOrder = NO_SEASON,
    trend: Literal["n", "c", "t", "ct"] | None = None,
    criterion: Literal["aic", "bic", "hqic"] = "bic",
) -> ArimaSelection:
    """Compare all (p, q) up to the given maxima for a fixed degree of differencing.

    ``d`` is an input because likelihoods of models with different d refer to different
    data and cannot be compared; decide it with unit-root tests. Models that fail or do
    not converge stay in the table with a reason and cannot be selected; a warning lists
    them. Inference after
    this search ignores that the model was selected on the same data.
    """
    rows: list[dict[str, Any]] = []
    candidates: dict[tuple[int, int], ArimaResult] = {}
    for p, q in itertools.product(range(max_p + 1), range(max_q + 1)):
        row: dict[str, Any] = {"p": p, "d": d, "q": q}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", EstimationWarning)
                result = fit_arima(series, (p, d, q), seasonal_order=seasonal_order, trend=trend)
        except EstimationError as error:
            row["status"] = str(error)
        else:
            row |= {key: result.fit_stats[key] for key in ("loglik", "aic", "bic", "hqic")}
            row["status"] = "ok" if result.converged else "not converged"
            if result.converged:
                candidates[p, q] = result
        rows.append(row)
    if not candidates:
        raise EstimationError("no candidate model converged")
    excluded = [(row["p"], d, row["q"]) for row in rows if row["status"] != "ok"]
    if excluded:
        warnings.warn(
            f"{len(excluded)} of {len(rows)} models failed or did not converge and were not "
            f"considered: {excluded}",
            EstimationWarning,
            stacklevel=2,
        )
    table = pd.DataFrame(rows).sort_values(criterion, ignore_index=True)
    best = min(candidates.values(), key=lambda result: result.fit_stats[criterion])
    return ArimaSelection(table, best, criterion)


def residual_diagnostics(result: ArimaResult, *, lags: Sequence[int] = (10, 20)) -> pd.DataFrame:
    """Tests of the residuals for autocorrelation, ARCH effects and normality.

    Remaining autocorrelation means the mean equation is incomplete. Remaining ARCH
    effects do not bias the mean equation but call for a volatility model.
    """
    usable = [lag for lag in lags if lag > result.arma_parameters]
    if not usable:
        raise SpecificationError("lags must exceed the number of ARMA coefficients")
    tests = [ljung_box(result, lag, model_df=result.arma_parameters) for lag in usable]
    tests += [arch_lm(result, min(usable)), jarque_bera(result)]
    return stack_tests(tests)


def rolling_arima_forecast(
    series: pd.Series,
    order: Order,
    *,
    initial: int,
    trend: Literal["n", "c", "t", "ct"] | None = None,
    refit_every: int = 1,
) -> pd.DataFrame:
    """One-step-ahead forecasts on an expanding window, using only past data.

    Parameters
    ----------
    series
        Full series.
    order, trend
        As in :func:`fit_arima`.
    initial
        Observations in the first estimation window.
    refit_every
        Re-estimate after this many observations. In between, new data update the state
        but not the parameters, which saves time with little loss.

    Returns
    -------
    pandas.DataFrame
        ``actual``, ``forecast`` and ``naive`` (last value) for every period after the
        initial window.
    """
    y = as_series(series, "series", in_order=True)
    if not 10 <= initial < len(y):
        raise SpecificationError("initial must leave observations for evaluation")
    if refit_every < 1:
        raise SpecificationError("refit_every must be at least 1")
    forecasts = np.empty(len(y) - initial)
    for start in range(initial, len(y), refit_every):
        stop = min(start + refit_every, len(y))
        fitted = fit_arima(y.iloc[:start], order, trend=trend)
        new = y.iloc[start:stop].set_axis(range(start, stop)) / fitted.scale
        extended = fitted.native.append(new)
        forecasts[start - initial : stop - initial] = fitted.scale * np.asarray(
            extended.predict(start=start, end=stop - 1)
        )
    actual = y.iloc[initial:]
    return pd.DataFrame(
        {"actual": actual, "forecast": forecasts, "naive": y.shift(1).iloc[initial:]}
    )
