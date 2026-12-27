"""ARCH-type models of conditional volatility."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

from fin_econometrics.diagnostics.residuals import arch_lm, jarque_bera, ljung_box
from fin_econometrics.time_series.arima import future_index
from fin_econometrics.utils.design import as_series
from fin_econometrics.utils.exceptions import (
    DataError,
    EstimationError,
    EstimationWarning,
    SpecificationError,
)
from fin_econometrics.utils.results import (
    EstimationResult,
    HypothesisTest,
    SampleInfo,
    stack_tests,
)

VolatilityModel = Literal["ARCH", "GARCH", "GJR", "EGARCH"]
Innovation = Literal["normal", "t", "skewt", "ged"]
MeanModel = Literal["zero", "constant", "ar"]

_MIN_OBSERVATIONS = 100


@dataclass(frozen=True)
class VolatilitySpec:
    """Specification of a volatility model.

    Attributes
    ----------
    model
        ``"ARCH"``, ``"GARCH"``, ``"GJR"`` (threshold GARCH in variances) or ``"EGARCH"``.
    p
        Lags of squared shocks (the alphas), as in the ``arch`` package. Bollerslev's
        paper writes GARCH(p, q) the other way round; for GARCH(1,1) it does not matter.
    q
        Lags of the conditional variance (the betas); must be 0 for ARCH.
    o
        Asymmetric terms (the gammas). One by default for GJR and EGARCH, zero otherwise.
    distribution
        Innovation distribution used in the likelihood.
    mean, ar_lags
        Mean equation.
    """

    model: VolatilityModel = "GARCH"
    p: int = 1
    q: int = 1
    o: int | None = None
    distribution: Innovation = "normal"
    mean: MeanModel = "constant"
    ar_lags: int = 0

    def __post_init__(self) -> None:
        if self.model not in ("ARCH", "GARCH", "GJR", "EGARCH"):
            raise SpecificationError(f"unknown volatility model {self.model!r}")
        if self.model == "ARCH" and self.q != 0:
            object.__setattr__(self, "q", 0)
        if self.o is None:
            object.__setattr__(self, "o", 1 if self.model in ("GJR", "EGARCH") else 0)
        if self.model in ("ARCH", "GARCH") and self.o:
            raise SpecificationError("asymmetric terms need model='GJR' or 'EGARCH'")
        if self.model == "GJR" and not self.o:
            raise SpecificationError("GJR needs o >= 1")
        if self.p < 1 or self.q < 0:
            raise SpecificationError("p must be at least 1 and q not negative")
        if (self.mean == "ar") != (self.ar_lags > 0):
            raise SpecificationError("use mean='ar' together with ar_lags >= 1")

    @property
    def name(self) -> str:
        """Conventional name such as ``GJR-GARCH(1,1,1)-t``."""
        base = {
            "ARCH": f"ARCH({self.p})",
            "GARCH": f"GARCH({self.p},{self.q})",
            "GJR": f"GJR-GARCH({self.p},{self.o},{self.q})",
            "EGARCH": f"EGARCH({self.p},{self.o},{self.q})",
        }[self.model]
        return base if self.distribution == "normal" else f"{base}-{self.distribution}"

    def build(self, scaled_returns: pd.Series) -> Any:
        """Create the ``arch`` model object for returns that are already scaled."""
        return arch_model(
            scaled_returns,
            mean={"zero": "zero", "constant": "constant", "ar": "ar"}[self.mean],
            lags=self.ar_lags,
            vol="EGARCH" if self.model == "EGARCH" else "GARCH",
            p=self.p,
            o=self.o,
            q=self.q,
            dist=self.distribution,
            rescale=False,
        )


@dataclass(frozen=True)
class VolatilityResult(EstimationResult):
    """Estimated volatility model.

    ``params`` refer to returns multiplied by ``scale``; series such as
    ``conditional_volatility`` are converted back to the unit of the input.
    """

    model_spec: VolatilitySpec = field(default_factory=VolatilitySpec)
    scale: float = 100.0
    conditional_volatility: pd.Series = field(default_factory=pd.Series, repr=False, compare=False)
    residuals: pd.Series = field(default_factory=pd.Series, repr=False, compare=False)
    standardized_residuals: pd.Series = field(default_factory=pd.Series, repr=False, compare=False)
    converged: bool = True

    def _sum(self, prefix: str) -> float:
        return float(self.params[self.params.index.str.startswith(prefix)].sum())

    @property
    def persistence(self) -> float:
        r"""How slowly volatility shocks fade.

        GARCH and GJR: :math:`\sum\alpha_i + \sum\gamma_i E[z^2 1(z<0)] + \sum\beta_j`,
        where the expectation is one half for symmetric innovations. EGARCH:
        :math:`\sum\beta_j`. Values at or above one mean that the variance has no finite
        unconditional level.
        """
        if self.model_spec.model == "EGARCH":
            return self._sum("beta[")
        downside = 0.5
        if self.model_spec.model == "GJR" and self.model_spec.distribution == "skewt":
            distribution = self.native.model.distribution
            shape = self.params[distribution.parameter_names()].to_numpy()
            downside = float(distribution.partial_moment(2, 0.0, shape))
        return self._sum("alpha[") + downside * self._sum("gamma[") + self._sum("beta[")

    @property
    def half_life(self) -> float:
        """Periods until half of a variance shock has faded; infinite if persistence >= 1."""
        persistence = self.persistence
        if persistence >= 1:
            return float("inf")
        return float(np.log(0.5) / np.log(persistence)) if persistence > 0 else 0.0

    @property
    def unconditional_volatility(self) -> float:
        """Long-run volatility in the unit of the input; missing for EGARCH."""
        if self.model_spec.model == "EGARCH" or self.persistence >= 1:
            return float("nan")
        return float(np.sqrt(self.params["omega"] / (1 - self.persistence)) / self.scale)

    def _innovations(self, seed: int) -> Any:
        """Return a seeded generator of draws from the estimated innovation distribution."""
        distribution = type(self.native.model.distribution)(seed=np.random.default_rng(seed))
        shape = self.params[distribution.parameter_names()].to_numpy()
        return distribution.simulate(shape)

    def forecast(self, horizon: int, *, simulations: int = 10_000, seed: int = 0) -> pd.DataFrame:
        """Variance and volatility forecasts for the periods after the sample.

        GARCH and GJR forecasts are analytic. Beyond one step, EGARCH and GJR with skewed
        innovations are simulated with the given ``seed``, because the closed form does not
        exist or assumes symmetry. ``cumulative_volatility``
        is the volatility of the return over the whole horizon, assuming serially
        uncorrelated returns.
        """
        if horizon < 1:
            raise SpecificationError("horizon must be at least 1")
        model, distribution = self.model_spec.model, self.model_spec.distribution
        asymmetric = model == "GJR" and distribution == "skewt"
        simulate = horizon > 1 and (model == "EGARCH" or asymmetric)
        options: dict[str, Any] = {"method": "analytic"}
        if simulate:
            options = {
                "method": "simulation",
                "simulations": simulations,
                "rng": self._innovations(seed),
            }
        prediction = self.native.forecast(horizon=horizon, reindex=False, **options)
        variance = prediction.residual_variance.to_numpy()[-1] / self.scale**2
        index = future_index(self.conditional_volatility.index, horizon)
        return pd.DataFrame(
            {
                "variance": variance,
                "volatility": np.sqrt(variance),
                "cumulative_volatility": np.sqrt(np.cumsum(variance)),
            },
            index=index,
        )


def check_returns(returns: Any, scale: float = 100.0) -> pd.Series:
    """Validate returns for volatility models that multiply them by ``scale``."""
    values = as_series(returns, "returns", in_order=True)
    if len(values) < _MIN_OBSERVATIONS:
        raise DataError(
            f"{len(values)} returns are too few: volatility models need at least "
            f"{_MIN_OBSERVATIONS}, and several hundred for stable estimates"
        )
    if np.ptp(values.to_numpy()) == 0:
        raise DataError("the returns are constant")
    if values.std() * scale > 50:
        warnings.warn(
            f"the standard deviation of the input is {values.std():.2f}, large for returns. If "
            "these are percent returns pass scale=1; if they are prices, compute returns first.",
            EstimationWarning,
            stacklevel=3,
        )
    return values


def fit_volatility(
    returns: pd.Series,
    spec: VolatilitySpec | None = None,
    *,
    scale: float = 100.0,
    robust: bool = True,
) -> VolatilityResult:
    r"""Estimate an ARCH-type model by (quasi-)maximum likelihood.

    For GJR-GARCH(1,1,1) the variance equation is

    .. math::
        \sigma_t^2 = \omega + (\alpha + \gamma 1(\varepsilon_{t-1}<0))\varepsilon_{t-1}^2
                     + \beta\sigma_{t-1}^2 .

    Parameters
    ----------
    returns
        Returns in decimals, without missing values, in time order.
    spec
        Model specification; GARCH(1,1) with normal innovations by default.
    scale
        Factor applied before estimation. Decimal daily returns have variances near
        1e-4, which makes the optimiser unreliable, so they are converted to percent.
        ``omega`` is reported for scaled returns.
    robust
        Bollerslev-Wooldridge standard errors, valid when the variance equation is right
        but the distribution is not. With a non-normal likelihood, consistency itself
        depends on the distribution being correct.
    """
    spec = spec or VolatilitySpec()
    if scale <= 0:
        raise SpecificationError("scale must be positive")
    values = check_returns(returns, scale)
    try:
        native = spec.build(scale * values).fit(
            disp="off", show_warning=False, cov_type="robust" if robust else "classic"
        )
    except (ValueError, np.linalg.LinAlgError) as error:
        raise EstimationError(f"{spec.name} failed: {error}") from error
    converged = native.convergence_flag == 0
    notes = []
    if not converged:
        notes.append("the optimiser did not converge; estimates are unreliable")
    result = VolatilityResult(
        estimator=spec.name,
        dependent=str(getattr(returns, "name", None) or "returns"),
        params=native.params.rename("coef"),
        cov=native.param_cov,
        nobs=int(native.nobs),
        cov_description="robust (Bollerslev-Wooldridge)" if robust else "maximum likelihood",
        df_inference=None,
        fit_stats={
            "loglik": float(native.loglikelihood),
            "aic": float(native.aic),
            "bic": float(native.bic),
        },
        spec={"model": vars(spec), "scale": scale, "robust": robust},
        sample=SampleInfo(
            len(values),
            int(native.nobs),
            {"initial values for lags": spec.ar_lags} if spec.ar_lags else {},
        ),
        native=native,
        model_spec=spec,
        scale=scale,
        conditional_volatility=(native.conditional_volatility / scale)
        .iloc[spec.ar_lags :]
        .rename("volatility"),
        residuals=(native.resid / scale).iloc[spec.ar_lags :].rename("residual"),
        standardized_residuals=native.std_resid.iloc[spec.ar_lags :].rename("std_residual"),
        converged=converged,
    )
    if result.persistence >= 0.999:
        notes.append(
            f"persistence is {result.persistence:.4f}: volatility is close to integrated, "
            "often a sign of structural breaks in the sample"
        )
    for note in notes:
        warnings.warn(f"{spec.name}: {note}", EstimationWarning, stacklevel=2)
    return replace(result, notes=tuple(notes))


def compare_volatility_models(
    returns: pd.Series, specs: Sequence[VolatilitySpec], *, scale: float = 100.0
) -> tuple[pd.DataFrame, Mapping[str, VolatilityResult]]:
    """Estimate several specifications on the same returns and tabulate their fit.

    All mean equations must use the same number of AR lags, so that likelihoods refer to
    the same observations. In-sample fit is no guarantee of better forecasts, see
    :func:`fin_econometrics.volatility.rolling_volatility_forecast`.
    """
    if len({spec.ar_lags for spec in specs}) != 1:
        raise SpecificationError("all specifications need the same ar_lags to be comparable")
    results = {spec.name: fit_volatility(returns, spec, scale=scale) for spec in specs}
    if len(results) != len(specs):
        raise SpecificationError("two specifications have the same name")
    rows = {
        name: {
            "k": len(result.params),
            **result.fit_stats,
            "persistence": result.persistence,
            "half_life": result.half_life,
            "converged": result.converged,
        }
        for name, result in results.items()
    }
    return pd.DataFrame(rows).T.infer_objects().sort_values("bic"), results


def sign_bias_test(result: VolatilityResult) -> HypothesisTest:
    """Engle and Ng's joint test for asymmetry left in the standardized residuals.

    Rejection after a symmetric GARCH suggests a model with a leverage term.
    """
    z = result.standardized_residuals.to_numpy()
    shock = result.residuals.to_numpy()[:-1]
    shock = shock / shock.std()
    negative = (shock < 0).astype(float)
    X = np.column_stack([np.ones(len(shock)), negative, negative * shock, (1 - negative) * shock])
    y = z[1:] ** 2
    fitted = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    r_squared = 1 - np.sum((y - fitted) ** 2) / np.sum((y - y.mean()) ** 2)
    statistic = float(len(y) * r_squared)
    return HypothesisTest(
        name="Sign-bias test (Engle-Ng, joint)",
        statistic=statistic,
        pvalue=float(stats.chi2.sf(statistic, 3)),
        null="squared standardized residuals do not depend on past signs and sizes",
        alternative="asymmetry remains",
        distribution="chi2(3)",
    )


def volatility_diagnostics(result: VolatilityResult, *, lags: int = 10) -> pd.DataFrame:
    """Tests on the standardized residuals of a volatility model.

    A correct model leaves neither autocorrelation in the residuals (mean equation) nor
    in their squares (variance equation). The chi-squared distribution is approximate
    because the residuals come from an estimated model.
    """
    z = result.standardized_residuals
    tests = [ljung_box(z, lags, model_df=result.model_spec.ar_lags), ljung_box(z**2, lags)]
    tests += [arch_lm(z, lags), sign_bias_test(result), jarque_bera(z)]
    table = stack_tests(tests)
    table.index = pd.Index(
        [
            f"Ljung-Box on residuals ({lags})",
            f"Ljung-Box on squares ({lags})",
            f"ARCH-LM ({lags})",
            "Sign bias (joint)",
            "Jarque-Bera",
        ]
    )
    return table


def news_impact_curve(
    result: VolatilityResult, shocks: Sequence[float] | None = None
) -> pd.DataFrame:
    """Next-period volatility as a function of today's shock (Engle and Ng, 1993).

    Today's variance is held at its average in the sample. Available for models with one
    lag of each kind. Shocks and volatility are in the unit of the input returns.
    """
    spec = result.model_spec
    if spec.p != 1 or spec.q > 1 or (spec.o or 0) > 1:
        raise SpecificationError("the news impact curve needs a model with single lags")
    average = float((result.conditional_volatility**2).mean()) * result.scale**2
    if shocks is None:
        limit = 4 * np.sqrt(average) / result.scale
        grid = np.linspace(-limit, limit, 201)
    else:
        grid = np.asarray(shocks, dtype=float)
    e = grid * result.scale
    params = result.params
    alpha = params["alpha[1]"]
    gamma = params.get("gamma[1]", 0.0)
    beta = params.get("beta[1]", 0.0)
    if spec.model == "EGARCH":
        z = e / np.sqrt(average)
        log_variance = params["omega"] + beta * np.log(average)
        # arch centres |z| at the normal expectation for every distribution.
        log_variance = log_variance + alpha * (np.abs(z) - np.sqrt(2 / np.pi)) + gamma * z
        variance = np.exp(log_variance)
    else:
        variance = params["omega"] + (alpha + gamma * (e < 0)) * e**2 + beta * average
    return pd.DataFrame(
        {"volatility": np.sqrt(variance) / result.scale}, pd.Index(grid, name="shock")
    )
