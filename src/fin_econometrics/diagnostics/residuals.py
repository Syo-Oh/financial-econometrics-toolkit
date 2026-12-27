"""Tests on the residuals of regressions and time-series models.

Rejecting a null here tells you which standard errors or which model to use; it is not a
verdict on the research question. In large samples even harmless deviations are
statistically significant, so look at magnitudes and plots as well.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from statsmodels.stats import diagnostic as smd
from statsmodels.stats.stattools import durbin_watson as _durbin_watson

from fin_econometrics.utils.design import as_series
from fin_econometrics.utils.exceptions import SpecificationError
from fin_econometrics.utils.results import HypothesisTest


def ljung_box_statistics(values: np.ndarray, lags: int) -> np.ndarray:
    """Ljung-Box statistics for lags 1 to ``lags``, in time proportional to the sample."""
    n = len(values)
    centered = values - values.mean()
    variance = centered @ centered
    rho = np.array([centered[k:] @ centered[:-k] / variance for k in range(1, lags + 1)])
    return n * (n + 2) * np.cumsum(rho**2 / (n - np.arange(1, lags + 1)))


def native_regression(result: Any) -> Any:
    """Return the statsmodels results behind a toolkit result or a native object."""
    native = getattr(result, "native", None)
    native = result if native is None else native
    if not hasattr(getattr(native, "model", None), "wexog"):
        raise SpecificationError("this diagnostic needs a regression from regression.ols or wls")
    return native


def breusch_pagan(result: Any, *, studentized: bool = True) -> HypothesisTest:
    """Breusch-Pagan test for an error variance that is linear in the regressors.

    Parameters
    ----------
    result
        Regression from :func:`fin_econometrics.regression.ols` or ``wls``.
    studentized
        Koenker's version, valid without normal errors. The original version is only
        appropriate under normality.
    """
    native = native_regression(result)
    statistic, pvalue, _, _ = smd.het_breuschpagan(
        native.wresid, native.model.exog, robust=studentized
    )
    return HypothesisTest(
        name="Breusch-Pagan test" + (" (Koenker)" if studentized else ""),
        statistic=float(statistic),
        pvalue=float(pvalue),
        null="homoskedastic errors",
        alternative="error variance is linear in the regressors",
        distribution=f"chi2({native.model.exog.shape[1] - 1})",
    )


def white(result: Any) -> HypothesisTest:
    """White test for an error variance related to regressors, squares and products."""
    native = native_regression(result)
    X = np.asarray(native.model.exog)
    rows, columns = np.triu_indices(X.shape[1])
    df = int(np.linalg.matrix_rank(X[:, rows] * X[:, columns])) - 1
    if df >= len(X) - 1:
        raise SpecificationError(
            f"the auxiliary regression needs {df} terms but only {len(X)} observations exist; "
            "use the Breusch-Pagan test"
        )
    statistic, pvalue, _, _ = smd.het_white(native.wresid, X)
    return HypothesisTest(
        name="White test",
        statistic=float(statistic),
        pvalue=float(pvalue),
        null="homoskedastic errors",
        alternative="error variance depends on regressors, their squares or cross products",
        distribution=f"chi2({df})",
    )


def breusch_godfrey(result: Any, lags: int) -> HypothesisTest:
    """Breusch-Godfrey test for serial correlation up to ``lags``.

    Unlike Durbin-Watson it stays valid when lagged dependent variables are regressors.
    Rows must be in time order.
    """
    native = native_regression(result)
    statistic, pvalue, _, _ = smd.acorr_breusch_godfrey(native, nlags=lags, result_object=False)
    return HypothesisTest(
        name=f"Breusch-Godfrey test ({lags} lags)",
        statistic=float(statistic),
        pvalue=float(pvalue),
        null="no serial correlation",
        alternative=f"serial correlation at some lag up to {lags}",
        distribution=f"chi2({lags})",
    )


def durbin_watson(result: Any) -> HypothesisTest:
    """Durbin-Watson statistic for first-order serial correlation.

    No p-value is given: the exact distribution depends on the regressors. Values near 2
    mean little autocorrelation, near 0 positive and near 4 negative autocorrelation.
    """
    native = native_regression(result)
    statistic = float(_durbin_watson(native.wresid))
    return HypothesisTest(
        name="Durbin-Watson",
        statistic=statistic,
        pvalue=float("nan"),
        null="no first-order serial correlation",
        alternative="first-order serial correlation",
        details={"implied first-order autocorrelation": round(1 - statistic / 2, 4)},
        notes=("biased towards 2 when a lagged dependent variable is a regressor",),
    )


def jarque_bera(residuals: Any) -> HypothesisTest:
    """Jarque-Bera test of normality, based on skewness and kurtosis.

    Normal errors are not needed for OLS to be consistent or for asymptotic inference.
    The chi-squared approximation is poor below a few hundred observations.
    """
    values = as_series(_residuals(residuals), "residuals")
    test = stats.jarque_bera(values)
    return HypothesisTest(
        name="Jarque-Bera test",
        statistic=float(test.statistic),
        pvalue=float(test.pvalue),
        null="normal distribution",
        alternative="skewness or kurtosis differ from the normal",
        distribution="chi2(2)",
        details={
            "skewness": round(float(stats.skew(values)), 4),
            "excess kurtosis": round(float(stats.kurtosis(values)), 4),
        },
    )


def ljung_box(residuals: Any, lags: int, *, model_df: int = 0) -> HypothesisTest:
    """Ljung-Box test for autocorrelation up to ``lags``.

    Parameters
    ----------
    residuals
        Series or fitted model.
    lags
        Number of autocorrelations tested jointly.
    model_df
        Number of ARMA coefficients estimated before (p + q). They use up degrees of
        freedom; leaving this at zero for ARMA residuals makes the test too lenient.
    """
    values = as_series(_residuals(residuals), "residuals", in_order=True)
    if lags <= model_df:
        raise SpecificationError(f"lags ({lags}) must exceed model_df ({model_df})")
    if lags >= len(values):
        raise SpecificationError(f"{lags} lags are too many for {len(values)} observations")
    statistic = float(ljung_box_statistics(values.to_numpy(), lags)[-1])
    return HypothesisTest(
        name=f"Ljung-Box test ({lags} lags)",
        statistic=statistic,
        pvalue=float(stats.chi2.sf(statistic, lags - model_df)),
        null="no autocorrelation",
        alternative=f"autocorrelation at some lag up to {lags}",
        distribution=f"chi2({lags - model_df})",
    )


def arch_lm(residuals: Any, lags: int) -> HypothesisTest:
    """Engle's LM test for autoregressive conditional heteroskedasticity.

    Apply it to residuals of the mean equation before fitting a GARCH model and to
    standardized residuals afterwards.
    """
    values = as_series(_residuals(residuals), "residuals", in_order=True)
    statistic, pvalue, _, _ = smd.het_arch(values, nlags=lags, result_object=False)
    return HypothesisTest(
        name=f"ARCH-LM test ({lags} lags)",
        statistic=float(statistic),
        pvalue=float(pvalue),
        null="no ARCH effects",
        alternative=f"squared residuals are autocorrelated up to lag {lags}",
        distribution=f"chi2({lags})",
    )


def _residuals(source: Any) -> Any:
    return source.residuals if hasattr(source, "residuals") else source
