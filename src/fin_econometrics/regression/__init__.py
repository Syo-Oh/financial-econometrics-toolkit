"""Linear regression, robust inference and model comparison."""

from fin_econometrics.regression.comparison import (
    compare_models,
    f_test_nested,
    likelihood_ratio_test,
)
from fin_econometrics.regression.linear import RegressionResult, newey_west_lags, ols, wls
from fin_econometrics.utils.results import wald_test

__all__ = [
    "RegressionResult",
    "compare_models",
    "f_test_nested",
    "likelihood_ratio_test",
    "newey_west_lags",
    "ols",
    "wald_test",
    "wls",
]
