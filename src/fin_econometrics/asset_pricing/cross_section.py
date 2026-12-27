r"""Cross-sectional pricing: Fama-MacBeth regressions and the two-pass method."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from fin_econometrics.asset_pricing.factor_models import factor_regression
from fin_econometrics.regression.linear import newey_west_lags
from fin_econometrics.utils.design import MissingPolicy, build_design
from fin_econometrics.utils.exceptions import DataError, EstimationWarning, SpecificationError
from fin_econometrics.utils.periods import refuse_text_dates
from fin_econometrics.utils.results import EstimationResult, HypothesisTest


@dataclass(frozen=True)
class FamaMacBethResult(EstimationResult):
    """Average cross-sectional slopes; ``coefficients`` holds the slopes of every period."""

    coefficients: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False, compare=False)
    n_periods: int = 0


def _long_run_covariance(values: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West covariance of the mean of ``values`` with a T/(T-1) correction."""
    T = len(values)
    centered = values - values.mean(axis=0)
    total = centered.T @ centered
    for lag in range(1, lags + 1):
        gamma = centered[lag:].T @ centered[:-lag]
        total += (1 - lag / (lags + 1)) * (gamma + gamma.T)
    return np.asarray(total / (T * (T - 1)))


def fama_macbeth(
    data: pd.DataFrame,
    formula: str,
    *,
    time: str,
    hac_lags: int | None = None,
    min_obs: int | None = None,
    missing: MissingPolicy = "drop",
) -> FamaMacBethResult:
    r"""Fama and MacBeth (1973) regressions.

    A cross-sectional regression is run in every period and the slopes are averaged,

    .. math::
        R_{it} = \gamma_{0t} + \gamma_t' x_{i,t-1} + \eta_{it}, \qquad
        \hat\gamma = \frac1T\sum_t \hat\gamma_t .

    Each slope is the return of a zero-cost portfolio with unit exposure to one
    characteristic, so the average is a premium earned per unit of the characteristic.

    Parameters
    ----------
    data
        Long panel. Regressors must be known at the *beginning* of the period in which the
        return is earned; the function cannot check this.
    formula
        For example ``"ret_excess ~ log_size + book_to_market"``.
    time
        Period column.
    hac_lags
        Newey-West lags for the time series of slopes. The default is the rule of thumb
        of :func:`fin_econometrics.regression.newey_west_lags`; 0 gives the original
        Fama-MacBeth standard errors, which assume serially uncorrelated slopes.
    min_obs
        Periods with fewer observations are skipped and reported. Default: twice the
        number of coefficients.
    missing
        ``"drop"`` (with a warning) or ``"raise"``.

    Notes
    -----
    The standard errors allow correlation between firms within a period, but not
    persistent firm effects (Petersen, 2009). If a regressor is an estimated beta its
    estimation error biases the slope towards zero, which these standard errors ignore;
    see :func:`two_pass_regression`.
    """
    design = build_design(data, formula, also_required=[time], missing=missing, caller_depth=2)
    refuse_text_dates(design.data[time], time)
    names = list(design.X.columns)
    minimum = 2 * len(names) if min_obs is None else min_obs
    if minimum <= len(names):
        raise SpecificationError(f"min_obs must exceed the number of coefficients ({len(names)})")
    X, y = design.X.to_numpy(), design.y.to_numpy()
    slopes, r2, sizes, skipped = {}, {}, {}, {}
    for period, positions in design.data.groupby(time, sort=True).indices.items():
        Xt, yt = X[positions], y[positions]
        if len(yt) < minimum:
            skipped[period] = "too few observations"
            continue
        # Common scale, so that the rank does not depend on units such as currency.
        size = np.sqrt((Xt**2).mean(axis=0))
        size[size == 0] = 1.0
        coefficients, _, rank, _ = np.linalg.lstsq(Xt / size, yt, rcond=None)
        coefficients = coefficients / size
        if rank < len(names):
            skipped[period] = "collinear regressors"
            continue
        slopes[period] = coefficients
        variation = float(((yt - yt.mean()) ** 2).sum())
        r2[period] = 1 - float(((yt - Xt @ coefficients) ** 2).sum()) / variation
        sizes[period] = len(yt)
    T = len(slopes)
    counts = pd.Series(skipped, dtype=object).value_counts().to_dict()
    if T < 3:
        raise DataError(f"only {T} usable periods; skipped: {counts}")
    notes = []
    if skipped:
        notes.append(f"skipped {len(skipped)} periods: {counts}")
        warnings.warn(notes[-1], EstimationWarning, stacklevel=2)
    coefficients_frame = pd.DataFrame(slopes, index=names).T.rename_axis(time)
    lags = newey_west_lags(T) if hac_lags is None else hac_lags
    if not 0 <= lags < T:
        raise SpecificationError(f"hac_lags must lie between 0 and {T - 1}")
    covariance = _long_run_covariance(coefficients_frame.to_numpy(), lags)
    return FamaMacBethResult(
        estimator="Fama-MacBeth",
        dependent=formula.split("~")[0].strip(),
        params=coefficients_frame.mean().rename("coef"),
        cov=pd.DataFrame(covariance, index=names, columns=names),
        nobs=int(sum(sizes.values())),
        cov_description=(
            f"Newey-West on {T} period slopes ({lags} lags)"
            if lags
            else f"Fama-MacBeth ({T} periods)"
        ),
        df_inference=float(T - 1),
        fit_stats={"avg_r2": float(np.mean(list(r2.values()))), "n_periods": T},
        spec={"formula": formula, "time": time, "hac_lags": lags, "min_obs": minimum},
        sample=design.sample,
        notes=tuple(notes),
        coefficients=coefficients_frame,
        n_periods=T,
    )


@dataclass(frozen=True)
class TwoPassResult:
    """Factor premia from the two-pass regression.

    ``premia`` has the premium with uncorrected and Shanken-corrected standard errors.
    ``pricing_errors`` compares average returns with those predicted by the model.
    """

    premia: pd.DataFrame
    pricing_errors: pd.DataFrame
    betas: pd.DataFrame = field(repr=False)
    r2: float
    shanken_factor: float
    test: HypothesisTest = field(repr=False)


def two_pass_regression(
    excess_returns: pd.DataFrame, factors: pd.DataFrame, *, constant: bool = True
) -> TwoPassResult:
    r"""Two-pass estimation of factor risk premia with the Shanken (1992) correction.

    First betas are estimated in the time series, then average excess returns are
    regressed on them: :math:`\bar R_i = \lambda_0 + \hat\beta_i'\lambda + a_i`. Factors
    need not be returns.

    Parameters
    ----------
    excess_returns
        Dates x test assets, without missing values.
    factors
        Dates x factors.
    constant
        Include :math:`\lambda_0`, which should be zero if the model holds for excess
        returns; a large value is evidence against it.

    Notes
    -----
    The correction accounts for estimated betas under homoskedastic errors. If a factor is
    nearly unrelated to the assets its premium is not identified and the t-statistic is
    spuriously large (Kan and Zhang, 1999); inspect ``betas``. A high cross-sectional R2
    is easy to obtain with few assets that share a strong factor structure (Lewellen,
    Nagel and Shanken, 2010).
    """
    first = factor_regression(excess_returns, factors, cov_type="conventional")
    returns = first.residuals.shape
    T, N = returns
    K = first.betas.shape[1]
    p = K + int(constant)
    if p >= N:
        raise SpecificationError(f"{N} test assets cannot identify {p} coefficients")
    if T <= K + 1:
        raise SpecificationError("too few periods")
    used = excess_returns.loc[first.residuals.index].astype(float)
    mean = used.mean().to_numpy()
    B = first.betas.to_numpy(dtype=float)
    X = np.column_stack([np.ones(N), B]) if constant else B
    if np.linalg.matrix_rank(X) < p:
        raise SpecificationError("the estimated betas are collinear, premia are not identified")
    H = np.linalg.solve(X.T @ X, X.T)
    premium = H @ mean
    names = (["constant"] if constant else []) + list(first.betas.columns)

    residuals = first.residuals.to_numpy()
    sigma = residuals.T @ residuals / (T - K - 1)
    omega = np.atleast_2d(np.cov(first.factors.to_numpy(), rowvar=False))
    slopes = premium[-K:]
    c = float(slopes @ np.linalg.solve(omega, slopes))
    factor_part = np.zeros((p, p))
    factor_part[-K:, -K:] = omega
    sandwich = H @ sigma @ H.T
    plain = np.sqrt(np.diag(sandwich + factor_part) / T)
    corrected = np.sqrt(np.diag((1 + c) * sandwich + factor_part) / T)
    premia = pd.DataFrame(
        {
            "premium": premium,
            "se_uncorrected": plain,
            "se_shanken": corrected,
            "t_shanken": premium / corrected,
            "pvalue": 2 * stats.norm.sf(np.abs(premium / corrected)),
        },
        index=names,
    )

    fitted = X @ premium
    errors = mean - fitted
    # Pricing errors have a singular covariance of rank N - p.
    M = np.eye(N) - X @ H
    error_cov = (1 + c) / T * M @ sigma @ M
    statistic = float(errors @ np.linalg.pinv(error_cov, rcond=1e-10, hermitian=True) @ errors)
    test = HypothesisTest(
        name="Test of the pricing errors",
        statistic=statistic,
        pvalue=float(stats.chi2.sf(statistic, N - p)),
        null="average returns are linear in betas: all pricing errors are zero",
        alternative="the model leaves pricing errors",
        distribution=f"chi2({N - p})",
        notes=("asymptotic in T; it over-rejects if N is large relative to T",),
    )
    return TwoPassResult(
        premia=premia,
        pricing_errors=pd.DataFrame(
            {"average_return": mean, "predicted": fitted, "error": errors}, index=used.columns
        ),
        betas=first.betas,
        r2=float(1 - errors @ errors / ((mean - mean.mean()) @ (mean - mean.mean()))),
        shanken_factor=1 + c,
        test=test,
    )
