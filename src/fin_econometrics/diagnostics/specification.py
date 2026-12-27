"""Functional form, collinearity and influential observations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import linear_reset
from statsmodels.stats.outliers_influence import OLSInfluence

from fin_econometrics.diagnostics.residuals import (
    breusch_godfrey,
    breusch_pagan,
    durbin_watson,
    jarque_bera,
    native_regression,
    white,
)
from fin_econometrics.utils.exceptions import SpecificationError
from fin_econometrics.utils.results import HypothesisTest, stack_tests


def reset(result: Any, *, max_power: int = 3, robust: bool = True) -> HypothesisTest:
    """Ramsey's RESET, which adds powers of the fitted values to the regression.

    Rejection points to neglected nonlinearity. The test has little power against omitted
    variables that are unrelated to the included ones, so passing it does not show that
    nothing is omitted.

    Parameters
    ----------
    result
        OLS regression.
    max_power
        Highest power of the fitted values.
    robust
        Use heteroskedasticity-robust covariance (HC3) in the auxiliary regression. Powers
        of the fitted values have high leverage, for which HC1 is too small: with 100
        heteroskedastic observations a 5% test rejects about 18% of the time with HC1 and
        7% with HC3. Neither allows for clustered or serially correlated errors.
    """
    native = native_regression(result)
    test = linear_reset(
        native, power=max_power, use_f=True, cov_type="HC3" if robust else "nonrobust"
    )
    return HypothesisTest(
        name="RESET test",
        statistic=float(np.squeeze(test.statistic)),
        pvalue=float(test.pvalue),
        null="the conditional mean is linear in the regressors",
        alternative=f"powers 2 to {max_power} of the fitted values matter",
        distribution=f"F({int(test.df_num)}, {int(test.df_denom)})",
    )


def variance_inflation(result: Any) -> pd.DataFrame:
    r"""Variance inflation factors :math:`1/(1-R_j^2)` of the slope coefficients.

    A large VIF means the data cannot separate the regressors well. The estimates remain
    unbiased and the larger standard errors already say so; dropping a relevant control
    to lower the VIF trades honest imprecision for omitted-variable bias.
    """
    native = native_regression(result)
    X = np.asarray(native.model.exog, dtype=float)
    names = list(native.model.exog_names)
    constant = np.ptp(X, axis=0) == 0
    slopes = X[:, ~constant]
    if slopes.shape[1] == 0:
        raise SpecificationError("the model has no slope coefficients")
    if not constant.any():
        raise SpecificationError("variance inflation factors need a model with an intercept")
    # The diagonal of the inverse correlation matrix equals 1 / (1 - R_j^2).
    correlation = np.atleast_2d(np.corrcoef(slopes, rowvar=False))
    vif = np.diag(np.linalg.inv(correlation))
    index = [name for name, flag in zip(names, constant, strict=True) if not flag]
    return pd.DataFrame({"VIF": vif, "R2 on the others": 1 - 1 / vif}, index=index)


def influence(result: Any) -> pd.DataFrame:
    """Leverage, studentized residuals, Cook's distance and DFFITS per observation.

    The ``flagged`` column marks Cook's distance above 4/n. It is a list of observations
    to look at, not a list of observations to delete.
    """
    native = native_regression(result)
    measures = OLSInfluence(native)
    n_obs = int(native.nobs)
    frame = pd.DataFrame(
        {
            "leverage": measures.hat_matrix_diag,
            "studentized_residual": measures.resid_studentized_external,
            "cooks_distance": measures.cooks_distance[0],
            "dffits": measures.dffits[0],
        }
    )
    source = getattr(result, "residuals", None)
    frame.index = source.index if isinstance(source, pd.Series) else pd.RangeIndex(n_obs)
    frame["flagged"] = frame["cooks_distance"] > 4 / n_obs
    return frame


def regression_diagnostics(result: Any, *, serial_lags: int | None = None) -> pd.DataFrame:
    """Run the standard battery of tests and return one row per test.

    Parameters
    ----------
    result
        OLS regression.
    serial_lags
        Lags of the Breusch-Godfrey test. Serial-correlation tests are only run when this
        is given, since row order has no meaning in a cross-section.
    """
    tests = [breusch_pagan(result), white(result), reset(result), jarque_bera(result)]
    if serial_lags is not None:
        tests += [breusch_godfrey(result, serial_lags), durbin_watson(result)]
    return stack_tests(tests)
