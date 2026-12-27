"""Vector autoregressions: estimation, causality, impulse responses, decompositions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.api import VAR

from fin_econometrics.time_series.arima import future_index
from fin_econometrics.utils.exceptions import DataError, SpecificationError
from fin_econometrics.utils.periods import require_time_order
from fin_econometrics.utils.results import EstimationResult, HypothesisTest, SampleInfo

Criterion = Literal["aic", "bic", "hqic", "fpe"]


@dataclass(frozen=True)
class VarResult:
    """Estimated VAR(p) with one coefficient table per equation."""

    names: tuple[str, ...]
    lags: int
    trend: str
    equations: dict[str, EstimationResult]
    residuals: pd.DataFrame = field(repr=False)
    max_root: float
    lag_table: pd.DataFrame | None = field(default=None, repr=False)
    native: Any = field(default=None, repr=False)

    @property
    def stable(self) -> bool:
        """Whether shocks die out, that is, all companion eigenvalues are inside the circle."""
        return self.max_root < 1

    def forecast(self, horizon: int, *, level: float = 0.95) -> pd.DataFrame:
        """Forecasts with intervals, in long format."""
        history = self.native.endog[-self.lags :]
        mean, lower, upper = self.native.forecast_interval(history, horizon, alpha=1 - level)
        index = future_index(self.residuals.index, horizon)
        parts = {
            name: pd.DataFrame(
                {"mean": mean[:, j], "lower": lower[:, j], "upper": upper[:, j]}, index=index
            )
            for j, name in enumerate(self.names)
        }
        return pd.concat(parts, names=["variable", "date"])


def prepare_system(data: pd.DataFrame) -> pd.DataFrame:
    """Validate multivariate time-series input."""
    if not isinstance(data, pd.DataFrame) or data.shape[1] < 2:
        raise DataError("a DataFrame with at least two series is required")
    if data.isna().any(axis=None):
        raise DataError("missing values are not allowed in multivariate time-series models")
    values = data.astype(float)
    if np.isinf(values.to_numpy()).any():
        raise DataError("the data contain infinite values")
    constant = [str(name) for name in values if np.ptp(values[name].to_numpy()) == 0]
    if constant:
        raise DataError(f"constant series: {constant}")
    require_time_order(values.index, "data")
    return values.rename(columns=str)


def fit_var(
    data: pd.DataFrame,
    *,
    lags: int | None = None,
    max_lags: int = 12,
    criterion: Criterion = "aic",
    trend: Literal["n", "c", "ct"] = "c",
) -> VarResult:
    r"""Estimate :math:`y_t = c + A_1 y_{t-1} + \dots + A_p y_{t-p} + u_t` by OLS.

    Parameters
    ----------
    data
        Stationary series in time order. The column order defines the recursive ordering
        used for orthogonalised impulse responses.
    lags
        Lag length; chosen by ``criterion`` when omitted.
    max_lags
        Longest lag considered in the search.
    criterion
        BIC and HQIC select the true order consistently; AIC tends to choose longer lags,
        which protects against residual autocorrelation.
    trend
        Deterministic terms in every equation.

    Notes
    -----
    Standard errors assume homoskedastic errors. With I(1) variables estimate a VAR in
    differences or, if they are cointegrated, a VECM.
    """
    values = prepare_system(data)
    names = [str(name) for name in values.columns]
    model = VAR(values.reset_index(drop=True))
    table = None
    if lags is None:
        limit = min(max_lags, (len(values) - 10) // (2 * len(names) + 1))
        if limit < 1:
            raise DataError(f"{len(values)} observations are too few to select a lag length")
        order = model.select_order(limit, trend=trend)
        table = pd.DataFrame(order.ics).rename_axis("lag")
        lags = int(order.selected_orders[criterion])
        if lags == 0:
            raise SpecificationError(
                f"{criterion} selects zero lags: the series do not predict each other. Set "
                "lags explicitly to estimate a VAR anyway."
            )
    elif lags < 1:
        raise SpecificationError("lags must be at least 1")
    if len(values) - lags <= len(names) * lags + 2:
        raise DataError(f"{len(values)} observations are too few for {lags} lags")
    native = model.fit(lags, trend=trend)

    n_used = int(native.nobs)
    sample = SampleInfo(len(values), n_used, {"initial values for lags": lags})
    n_terms = len(native.params)
    covariance = np.asarray(native.cov_params())
    equations = {}
    for j, name in enumerate(names):
        # cov_params stacks the coefficients equation by equation within each regressor.
        positions = np.arange(n_terms) * len(names) + j
        index = native.params.index
        residual = native.resid.iloc[:, j]
        total = values.iloc[lags:, j]
        equations[name] = EstimationResult(
            estimator=f"VAR({lags})",
            dependent=name,
            params=pd.Series(native.params.iloc[:, j].to_numpy(), index, name="coef"),
            cov=pd.DataFrame(covariance[np.ix_(positions, positions)], index, index),
            nobs=n_used,
            cov_description="conventional (homoskedastic errors)",
            df_inference=None,
            fit_stats={"r2": float(1 - (residual**2).sum() / ((total - total.mean()) ** 2).sum())},
            spec={"lags": lags, "trend": trend, "variables": names},
            sample=sample,
            native=native,
        )
    # statsmodels reports the inverse roots; their reciprocals are the eigenvalues.
    max_root = float(1 / np.abs(native.roots).min())
    residuals = pd.DataFrame(np.asarray(native.resid), values.index[lags:], names)
    return VarResult(tuple(names), lags, trend, equations, residuals, max_root, table, native)


def granger_causality(
    result: VarResult, caused: str | int, causing: str | int | Sequence[str | int]
) -> HypothesisTest:
    """Test whether lags of ``causing`` help to predict ``caused`` within the VAR.

    Granger causality is about incremental prediction. It neither implies nor requires a
    causal effect: stock prices can Granger-cause GDP simply because they anticipate it.
    The F test is only valid for stationary systems.
    """
    causes = [causing] if isinstance(causing, str | int) else causing
    caused, drivers = str(caused), [str(name) for name in causes]
    unknown = [name for name in [caused, *drivers] if name not in result.names]
    if unknown:
        raise SpecificationError(f"not in the VAR: {unknown}")
    if caused in drivers:
        raise SpecificationError("a variable cannot be tested as its own cause")
    test = result.native.test_causality(caused, drivers, kind="f")
    df = tuple(int(value) for value in test.df)
    return HypothesisTest(
        name=f"Granger test, {', '.join(drivers)} -> {caused}",
        statistic=float(test.test_statistic),
        pvalue=float(test.pvalue),
        null=f"lags of {', '.join(drivers)} do not help to predict {caused}",
        alternative="they do",
        distribution=f"F{df}",
        details={"lags": result.lags},
        notes=() if result.stable else ("the VAR is unstable; the test is not valid",),
    )


def impulse_responses(
    result: VarResult,
    horizon: int = 12,
    *,
    orthogonal: bool = True,
    cumulative: bool = False,
    level: float = 0.95,
    bands: Literal["asymptotic", "monte_carlo"] = "asymptotic",
    repetitions: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    r"""Impulse responses with confidence bands in long format.

    Parameters
    ----------
    result
        VAR from :func:`fit_var`.
    horizon
        Longest horizon.
    orthogonal
        Identify shocks by a Cholesky decomposition: a variable can react within the
        period only to variables ordered before it. This is an economic assumption that
        the data cannot test; report other orderings as robustness. With ``False`` the
        responses are to one-unit reduced-form innovations, which are correlated.
    cumulative
        Accumulate responses, for example to obtain level effects of growth rates.
    level
        Coverage of the pointwise bands.
    bands
        Delta-method standard errors or simulation from the estimated VAR.
    repetitions, seed
        Settings of the simulation.
    """
    if not result.stable:
        raise SpecificationError("impulse responses of an unstable VAR do not converge")
    analysis = result.native.irf(horizon)
    if cumulative:
        estimates = analysis.orth_cum_effects if orthogonal else analysis.cum_effects
    else:
        estimates = analysis.orth_irfs if orthogonal else analysis.irfs
    if bands == "asymptotic":
        if cumulative:
            errors = analysis.cum_effect_stderr(orth=orthogonal)
        else:
            errors = analysis.stderr(orth=orthogonal)
        half_width = stats.norm.ppf(0.5 + level / 2) * np.asarray(errors)
        lower, upper = estimates - half_width, estimates + half_width
    elif bands == "monte_carlo":
        simulate = analysis.cum_errband_mc if cumulative else analysis.errband_mc
        lower, upper = simulate(
            orth=orthogonal, repl=repetitions, signif=1 - level, rng=np.random.default_rng(seed)
        )
    else:
        raise SpecificationError(f"unknown bands {bands!r}")
    return _long_format(result.names, estimates, lower, upper)


def _long_format(
    names: Sequence[str], estimates: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> pd.DataFrame:
    """Arrays are indexed [horizon, response, impulse]."""
    parts = [
        pd.DataFrame(
            {
                "impulse": impulse,
                "response": response,
                "horizon": np.arange(len(estimates)),
                "estimate": estimates[:, i, j],
                "lower": lower[:, i, j],
                "upper": upper[:, i, j],
            }
        )
        for j, impulse in enumerate(names)
        for i, response in enumerate(names)
    ]
    return pd.concat(parts, ignore_index=True)


def variance_decomposition(result: VarResult, horizon: int = 12) -> pd.DataFrame:
    """Share of each variable's forecast error variance due to each orthogonal shock.

    Rows are indexed by variable and horizon and sum to one. Like orthogonalised impulse
    responses, the shares depend on the ordering of the variables.
    """
    shares = result.native.fevd(horizon).decomp
    steps = pd.RangeIndex(1, horizon + 1, name="horizon")
    parts = {
        name: pd.DataFrame(shares[i], index=steps, columns=list(result.names))
        for i, name in enumerate(result.names)
    }
    return pd.concat(parts, names=["variable", "horizon"])


def var_diagnostics(result: VarResult, *, lags: int | None = None) -> pd.DataFrame:
    """Stability, residual autocorrelation (Portmanteau) and normality of a VAR."""
    lags = max(10, result.lags + 5) if lags is None else lags
    if lags <= result.lags:
        raise SpecificationError("lags must exceed the lag length of the VAR")
    whiteness = result.native.test_whiteness(nlags=lags, adjusted=True)
    normality = result.native.test_normality()
    return pd.DataFrame(
        {
            "statistic": [result.max_root, whiteness.test_statistic, normality.test_statistic],
            "pvalue": [np.nan, whiteness.pvalue, normality.pvalue],
            "null": [
                "stable if below one",
                f"no residual autocorrelation up to lag {lags}",
                "normally distributed residuals",
            ],
        },
        index=["largest companion root", "Portmanteau test", "Jarque-Bera test"],
    )
