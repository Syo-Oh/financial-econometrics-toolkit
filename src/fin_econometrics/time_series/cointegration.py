"""Cointegration tests and vector error correction models."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen, select_order

from fin_econometrics.time_series.arima import future_index
from fin_econometrics.time_series.var import prepare_system
from fin_econometrics.utils.exceptions import DataError, SpecificationError
from fin_econometrics.utils.results import HypothesisTest

Deterministic = Literal["n", "co", "ci", "lo", "li", "cili", "colo"]
_JOHANSEN_LEVELS = ("10%", "5%", "1%")


def engle_granger(
    data: pd.DataFrame,
    dependent: str,
    *,
    trend: Literal["n", "c", "ct"] = "c",
    max_lags: int | None = None,
) -> HypothesisTest:
    """Engle-Granger test for cointegration between ``dependent`` and the other columns.

    Step one regresses ``dependent`` on the other series; step two applies an ADF test to
    the residuals with critical values that account for the estimated coefficients. The
    test allows for one cointegrating relation, and its outcome can depend on which
    variable is on the left. All series must be I(1).

    The coefficients in ``details`` are superconsistent but their usual t statistics are
    invalid.
    """
    values = prepare_system(data)
    if dependent not in values.columns:
        raise DataError(f"{dependent!r} is not a column")
    others = values.drop(columns=dependent)
    statistic, pvalue, critical = coint(
        values[dependent], others, trend=trend, maxlag=max_lags, autolag="aic"
    )
    exog = others if trend == "n" else sm.add_constant(others)
    if trend == "ct":
        exog = exog.assign(trend=np.arange(len(exog), dtype=float))
    coefficients = sm.OLS(values[dependent], exog).fit().params
    return HypothesisTest(
        name="Engle-Granger cointegration test",
        statistic=float(statistic),
        pvalue=float(pvalue),
        null="no cointegration",
        alternative="the series are cointegrated",
        critical_values=dict(zip(("1%", "5%", "10%"), map(float, critical), strict=True)),
        details={"long-run coefficients": {k: float(v) for k, v in coefficients.items()}},
    )


@dataclass(frozen=True)
class JohansenResult:
    """Trace and maximum-eigenvalue tests for every possible cointegration rank."""

    trace: pd.DataFrame
    max_eigenvalue: pd.DataFrame
    lags: int
    trend: str
    native: Any = field(default=None, repr=False)

    def rank(self, method: Literal["trace", "max_eigenvalue"] = "trace", level: str = "5%") -> int:
        """First rank that is not rejected when testing upwards from zero."""
        if level not in _JOHANSEN_LEVELS:
            raise SpecificationError(f"level must be one of {_JOHANSEN_LEVELS}")
        table = self.trace if method == "trace" else self.max_eigenvalue
        accepted = table.index[table["statistic"] <= table[level]]
        return int(accepted[0]) if len(accepted) else len(table)


def johansen(
    data: pd.DataFrame, *, lags: int, trend: Literal["n", "c", "ct"] = "c"
) -> JohansenResult:
    """Johansen's likelihood-ratio tests for the cointegration rank.

    Parameters
    ----------
    data
        I(1) series in time order.
    lags
        Lagged differences in the VECM, one less than the lag length of the VAR in
        levels. Too few lags distort the size of the test badly.
    trend
        Deterministic terms outside the cointegrating relation. ``"c"`` lets the levels
        drift.

    Notes
    -----
    Rank zero means no cointegration (use a VAR in differences). Full rank means that all
    series are stationary, which contradicts the premise. The asymptotic critical values
    reject too often in small samples.
    """
    values = prepare_system(data)
    if lags < 0:
        raise SpecificationError("lags must not be negative")
    if values.shape[1] > 12:
        raise SpecificationError("critical values are tabulated for at most 12 series")
    order = {"n": -1, "c": 0, "ct": 1}[trend]
    with warnings.catch_warnings():
        # The eigenvalues are real in theory; the solver returns them as complex numbers
        # with rounding-error imaginary parts.
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        native = coint_johansen(values.to_numpy(), order, lags)
    index = pd.RangeIndex(values.shape[1], name="rank under H0")

    def table(statistic: np.ndarray, critical: np.ndarray) -> pd.DataFrame:
        frame = pd.DataFrame(critical, index, list(_JOHANSEN_LEVELS))
        frame.insert(0, "statistic", statistic)
        return frame

    return JohansenResult(
        trace=table(native.trace_stat, native.trace_stat_crit_vals),
        max_eigenvalue=table(native.max_eig_stat, native.max_eig_stat_crit_vals),
        lags=lags,
        trend=trend,
        native=native,
    )


@dataclass(frozen=True)
class VecmResult:
    r"""Estimated VECM :math:`\Delta y_t = \alpha\beta' y_{t-1} + \sum\Gamma_i\Delta y_{t-i}+u_t`.

    ``beta`` has one column per cointegrating relation, normalised so that its first
    ``rank`` rows form an identity matrix. ``alpha`` holds the speeds of adjustment.
    """

    names: tuple[str, ...]
    rank: int
    lags: int
    deterministic: str
    alpha: pd.DataFrame
    alpha_std_errors: pd.DataFrame
    alpha_pvalues: pd.DataFrame
    beta: pd.DataFrame
    beta_std_errors: pd.DataFrame
    residuals: pd.DataFrame = field(repr=False)
    native: Any = field(default=None, repr=False)

    def forecast(self, horizon: int, *, level: float = 0.95) -> pd.DataFrame:
        """Forecasts of the levels with intervals, in long format."""
        mean, lower, upper = self.native.predict(horizon, alpha=1 - level)
        index = future_index(self.residuals.index, horizon)
        parts = {
            name: pd.DataFrame(
                {"mean": mean[:, j], "lower": lower[:, j], "upper": upper[:, j]}, index=index
            )
            for j, name in enumerate(self.names)
        }
        return pd.concat(parts, names=["variable", "date"])

    def impulse_responses(self, horizon: int = 12, *, orthogonal: bool = True) -> pd.DataFrame:
        """Responses of the levels, without bands. Shocks to I(1) variables do not die out."""
        analysis = self.native.irf(horizon)
        values = analysis.orth_irfs if orthogonal else analysis.irfs
        parts = [
            pd.DataFrame(
                {
                    "impulse": impulse,
                    "response": response,
                    "horizon": np.arange(horizon + 1),
                    "estimate": values[:, i, j],
                }
            )
            for j, impulse in enumerate(self.names)
            for i, response in enumerate(self.names)
        ]
        return pd.concat(parts, ignore_index=True)


def fit_vecm(
    data: pd.DataFrame, *, rank: int, lags: int | None = None, deterministic: Deterministic = "ci"
) -> VecmResult:
    """Estimate a vector error correction model by maximum likelihood.

    Parameters
    ----------
    data
        Cointegrated I(1) series. The first ``rank`` columns must take part in the
        cointegrating relations, because beta is normalised on them.
    rank
        Number of cointegrating relations, from economic theory or :func:`johansen`.
    lags
        Lagged differences; chosen by BIC when omitted.
    deterministic
        ``"ci"`` puts a constant inside the relation (no drift in levels), ``"co"``
        outside it; ``"li"`` and ``"lo"`` do the same for a linear trend.

    Notes
    -----
    A significant alpha says that the variable responds to the disequilibrium. At least
    one alpha must be non-zero, otherwise there is no error correction.
    """
    values = prepare_system(data)
    names = [str(name) for name in values.columns]
    if not 1 <= rank < len(names):
        raise SpecificationError(
            f"rank must be between 1 and {len(names) - 1}. Rank 0 calls for a VAR in "
            "differences, full rank for a VAR in levels."
        )
    levels = values.reset_index(drop=True)
    if lags is None:
        limit = max(1, min(12, len(values) // (5 * len(names))))
        lags = int(select_order(levels, limit, deterministic=deterministic).bic)
    native = VECM(levels, k_ar_diff=lags, coint_rank=rank, deterministic=deterministic).fit()
    relations = [f"relation {r + 1}" for r in range(rank)]
    inside = len(native.beta)
    rows = names[:inside]

    def frame(array: np.ndarray, index: list[str]) -> pd.DataFrame:
        return pd.DataFrame(np.asarray(array), index, relations)

    resid = np.asarray(native.resid)
    return VecmResult(
        names=tuple(names),
        rank=rank,
        lags=lags,
        deterministic=deterministic,
        alpha=frame(native.alpha, names),
        alpha_std_errors=frame(native.stderr_alpha, names),
        alpha_pvalues=frame(native.pvalues_alpha, names),
        beta=frame(native.beta, rows),
        beta_std_errors=frame(native.stderr_beta, rows),
        residuals=pd.DataFrame(resid, values.index[-len(resid) :], names),
        native=native,
    )
