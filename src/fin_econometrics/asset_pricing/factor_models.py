r"""Time-series factor regressions: CAPM, Fama-French and other traded-factor models."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy import stats

from fin_econometrics.regression.linear import CovarianceType, RegressionResult, ols
from fin_econometrics.utils.exceptions import DataError, DataHandlingWarning, SpecificationError
from fin_econometrics.utils.results import HypothesisTest


@dataclass(frozen=True)
class FactorModelResult:
    """Factor regressions of one or more assets on the same factors.

    Attributes
    ----------
    alphas
        Alpha, standard error, t-statistic and p-value for each asset.
    betas
        Assets x factors.
    r2
        R-squared for each asset.
    residuals
        Dates x assets.
    regressions
        Full regression results, for tables and further tests.
    """

    alphas: pd.DataFrame
    betas: pd.DataFrame
    r2: pd.Series
    residuals: pd.DataFrame = field(repr=False)
    factors: pd.DataFrame = field(repr=False)
    regressions: dict[str, RegressionResult] = field(repr=False)

    def table(self) -> pd.DataFrame:
        """Alphas, betas and R-squared side by side."""
        return pd.concat([self.alphas, self.betas.add_prefix("beta_"), self.r2], axis=1)


def factor_regression(
    excess_returns: pd.DataFrame | pd.Series,
    factors: pd.DataFrame | pd.Series,
    *,
    cov_type: CovarianceType = "HAC",
    hac_lags: int | None = None,
) -> FactorModelResult:
    r"""Regress excess returns on traded factors, asset by asset.

    .. math:: R^e_{it} = \alpha_i + \beta_i' f_t + \varepsilon_{it}

    With the market excess return as the only factor this is the CAPM regression. If the
    factors are themselves excess or long-short returns, the model prices asset i exactly
    when :math:`\alpha_i = 0`. A non-zero alpha means that the *model* misses something;
    whether that is mispricing or an omitted risk factor cannot be told from the
    regression (joint-hypothesis problem). For factors that are not returns, such as
    policy-uncertainty innovations, the intercept is not a pricing error: use
    :func:`two_pass_regression`.

    Parameters
    ----------
    excess_returns
        Dates x assets, in the units of the factors; see :func:`align_returns`.
    factors
        Dates x factors with the same index.
    cov_type, hac_lags
        As in :func:`fin_econometrics.regression.ols`; Newey-West by default.

    Notes
    -----
    Rows in which any asset or factor is missing are dropped (with a warning), so that
    all assets share one sample as required by joint tests.
    """
    assets = excess_returns.to_frame() if isinstance(excess_returns, pd.Series) else excess_returns
    risks = factors.to_frame() if isinstance(factors, pd.Series) else factors
    assets = assets.rename(columns=str)
    risks = risks.rename(columns=str)
    if not assets.index.equals(risks.index):
        raise DataError("returns and factors have different dates; use asset_pricing.align_returns")
    for name, table in (("returns", assets), ("factors", risks)):
        if not table.columns.is_unique:
            raise DataError(f"{name} has repeated column names")
    if set(assets) & set(risks):
        raise DataError(
            f"assets and factors share names: {sorted(map(str, set(assets) & set(risks)))}"
        )
    complete = assets.notna().all(axis=1) & risks.notna().all(axis=1)
    if not complete.all():
        warnings.warn(
            f"dropped {int((~complete).sum())} of {len(complete)} dates with missing values",
            DataHandlingWarning,
            stacklevel=2,
        )
        assets, risks = assets[complete], risks[complete]
    if cov_type == "cluster":
        raise SpecificationError("clustered errors do not apply to one time series")

    # Neutral column names avoid quoting names such as "Mkt-RF" in formulas.
    internal = {name: f"factor_{j}" for j, name in enumerate(risks.columns)}
    frame = risks.rename(columns=internal)
    formula = "asset_ ~ " + " + ".join(internal.values())
    back = {value: name for name, value in internal.items()} | {"Intercept": "alpha"}
    regressions: dict[str, RegressionResult] = {}
    for name in assets.columns:
        result = ols(
            frame.assign(asset_=assets[name]), formula, cov_type=cov_type, hac_lags=hac_lags
        )
        regressions[name] = _renamed(result, back, name)

    alphas = pd.DataFrame(
        {
            name: r.coef_table().loc["alpha", ["coef", "std_error", "statistic", "pvalue"]]
            for name, r in regressions.items()
        }
    ).T.set_axis(["alpha", "std_error", "t", "pvalue"], axis=1)
    betas = pd.DataFrame({name: r.params.drop("alpha") for name, r in regressions.items()}).T
    return FactorModelResult(
        alphas=alphas,
        betas=betas,
        r2=pd.Series({name: r.fit_stats["r2"] for name, r in regressions.items()}, name="r2"),
        residuals=pd.DataFrame({name: r.residuals for name, r in regressions.items()}),
        factors=risks,
        regressions=regressions,
    )


def _renamed(result: RegressionResult, names: dict[str, str], dependent: str) -> RegressionResult:
    return replace(
        result,
        dependent=dependent,
        params=result.params.rename(index=names),
        cov=result.cov.rename(index=names, columns=names),
        spec={**result.spec, "formula": f"{dependent} ~ {' + '.join(list(names.values())[:-1])}"},
    )


def grs_test(result: FactorModelResult) -> HypothesisTest:
    r"""Gibbons, Ross and Shanken (1989) test that all alphas are zero.

    .. math::
        F = \frac{T-N-K}{N}\,
            \frac{\hat\alpha'\hat\Sigma^{-1}\hat\alpha}{1+\bar f'\hat\Omega^{-1}\bar f}
            \sim F(N, T-N-K)

    with maximum-likelihood covariance matrices. The statistic compares the squared Sharpe
    ratio of the factors with that attainable when the test assets are added. It is exact
    for normal, homoskedastic, serially independent errors and needs T > N + K; with many
    assets relative to T it has little power and is sensitive to these assumptions.
    """
    residuals = result.residuals.to_numpy()
    T, N = residuals.shape
    F = result.factors.to_numpy()
    K = F.shape[1]
    if T - N - K < 1:
        raise SpecificationError(f"GRS needs more periods than assets plus factors: {T}, {N}, {K}")
    alpha = result.alphas["alpha"].to_numpy(dtype=float)
    sigma = residuals.T @ residuals / T
    mean = F.mean(axis=0)
    omega = np.atleast_2d(np.cov(F, rowvar=False, ddof=0))
    factor_sharpe = float(mean @ np.linalg.solve(omega, mean))
    pricing_error = float(alpha @ np.linalg.solve(sigma, alpha))
    statistic = (T - N - K) / N * pricing_error / (1 + factor_sharpe)
    return HypothesisTest(
        name="GRS test",
        statistic=float(statistic),
        pvalue=float(stats.f.sf(statistic, N, T - N - K)),
        null="all alphas are zero: the factors price the test assets",
        alternative="at least one alpha differs from zero",
        distribution=f"F({N}, {T - N - K})",
        details={
            "mean absolute alpha": float(np.abs(alpha).mean()),
            "Sharpe ratio of the factors": float(np.sqrt(factor_sharpe)),
            "Sharpe ratio with the test assets": float(np.sqrt(factor_sharpe + pricing_error)),
        },
        notes=("assumes normal, homoskedastic errors without serial correlation",),
    )
