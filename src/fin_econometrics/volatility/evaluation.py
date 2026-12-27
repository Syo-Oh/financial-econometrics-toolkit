"""Out-of-sample volatility forecasts and their evaluation."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd

from fin_econometrics.regression.linear import ols
from fin_econometrics.time_series.evaluation import diebold_mariano
from fin_econometrics.utils.design import as_series, require_columns
from fin_econometrics.utils.exceptions import DataError, EstimationWarning, SpecificationError
from fin_econometrics.utils.results import HypothesisTest, wald_test
from fin_econometrics.volatility.models import VolatilitySpec, check_returns, fit_volatility

Loss = Literal["qlike", "mse", "mae"]


def rolling_volatility_forecast(
    returns: pd.Series,
    specs: Sequence[VolatilitySpec],
    *,
    initial: int,
    refit_every: int = 21,
    window: Literal["expanding", "rolling"] = "expanding",
    scale: float = 100.0,
) -> pd.DataFrame:
    """One-step-ahead variance forecasts that only use information available at the time.

    Parameters
    ----------
    returns
        Returns in decimals.
    specs
        Models to compare.
    initial
        Observations before the first forecast.
    refit_every
        Re-estimate the parameters after this many periods. In between, the variance is
        still updated daily with the last estimated parameters. Smaller values cost time
        almost proportionally and rarely change the ranking.
    window
        ``"expanding"`` uses all past data, ``"rolling"`` the last ``initial`` periods.
    scale
        As in :func:`fin_econometrics.volatility.fit_volatility`.

    Returns
    -------
    pandas.DataFrame
        One variance column per model plus ``squared_residual``, the squared return
        around the mean of the past data, a noisy but unbiased variance proxy.
    """
    values = check_returns(returns, scale)
    n = len(values)
    if not 100 <= initial < n:
        raise SpecificationError("initial must be at least 100 and leave periods to forecast")
    if refit_every < 1:
        raise SpecificationError("refit_every must be at least 1")
    if window not in ("expanding", "rolling"):
        raise SpecificationError(f"unknown window {window!r}")
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise SpecificationError("two specifications have the same name")

    forecasts = np.full((n - initial, len(specs)), np.nan)
    failures = dict.fromkeys(names, 0)
    for start in range(initial, n, refit_every):
        stop = min(start + refit_every, n)
        begin = 0 if window == "expanding" else start - initial
        for column, spec in enumerate(specs):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", EstimationWarning)
                fitted = fit_volatility(values.iloc[begin:start], spec, scale=scale)
            failures[spec.name] += not fitted.converged
            # Freeze the parameters and filter the variance forward through new returns.
            filtered = spec.build(scale * values.iloc[begin : stop - 1]).fix(fitted.params)
            prediction = filtered.forecast(horizon=1, start=start - begin - 1, reindex=False)
            block = prediction.residual_variance.to_numpy()[:, 0]
            forecasts[start - initial : stop - initial, column] = block / scale**2
    for name, count in failures.items():
        if count:
            warnings.warn(
                f"{name}: {count} of the re-estimations did not converge",
                EstimationWarning,
                stacklevel=2,
            )
    table = pd.DataFrame(forecasts, values.index[initial:], names)
    past_mean = values.expanding().mean().shift(1).iloc[initial:]
    table["squared_residual"] = (values.iloc[initial:] - past_mean) ** 2
    return table


def volatility_loss(variance: pd.Series, proxy: pd.Series, loss: Loss = "qlike") -> pd.Series:
    r"""Loss of variance forecasts against a variance proxy, period by period.

    QLIKE is :math:`\ln h_t + \hat\sigma_t^2 / h_t`. QLIKE and MSE rank forecasts correctly
    even though the proxy is noisy, as long as it is unbiased; MAE does not
    (Patton, 2011). QLIKE is also far less driven by a few extreme days than MSE.
    """
    h, target = as_series(variance, "variance"), as_series(proxy, "proxy")
    if not h.index.equals(target.index):
        raise DataError("forecasts and proxy need the same index")
    if (h <= 0).any():
        raise DataError("variance forecasts must be positive")
    if (target < 0).any():
        raise DataError("the variance proxy must not be negative")
    if loss == "qlike":
        return pd.Series(np.log(h.to_numpy()) + (target / h).to_numpy(), h.index)
    if loss == "mse":
        return (target - h) ** 2
    if loss == "mae":
        return (target - h).abs()
    raise SpecificationError(f"unknown loss {loss!r}")


def mincer_zarnowitz(variance: pd.Series, proxy: pd.Series) -> HypothesisTest:
    r"""Test forecast optimality in :math:`\hat\sigma_t^2 = a + b h_t + u_t`.

    An unbiased, efficient forecast has a = 0 and b = 1. The R-squared is low by
    construction when the proxy is a squared daily return, even for a perfect forecast.
    """
    # Rescaling to percent keeps the regression well conditioned and leaves b unchanged.
    frame = pd.DataFrame({"proxy": 1e4 * proxy, "variance": 1e4 * variance})
    result = ols(frame, "proxy ~ variance", cov_type="HAC", missing="raise")
    test = wald_test(result, {"Intercept": 0.0, "variance": 1.0})
    return HypothesisTest(
        name="Mincer-Zarnowitz test",
        statistic=test.statistic,
        pvalue=test.pvalue,
        null="a = 0 and b = 1 (the forecast is unbiased and efficient)",
        alternative="the forecast can be improved by rescaling",
        distribution=test.distribution,
        details={
            "a (percent squared)": round(float(result.params["Intercept"]), 4),
            "b": round(float(result.params["variance"]), 6),
            "R-squared": round(result.fit_stats["r2"], 4),
        },
    )


def evaluate_volatility_forecasts(
    forecasts: pd.DataFrame,
    *,
    proxy: str = "squared_residual",
    benchmark: str | None = None,
    test_loss: Loss = "qlike",
) -> pd.DataFrame:
    """Average losses, Mincer-Zarnowitz tests and Diebold-Mariano tests.

    Parameters
    ----------
    forecasts
        Output of :func:`rolling_volatility_forecast`, optionally with a better proxy such
        as realized variance from intraday data.
    proxy
        Column with the variance proxy.
    benchmark
        Model that the others are tested against; the first one by default. A negative
        ``dm_statistic`` means a smaller loss than the benchmark.
    test_loss
        Loss used in the Diebold-Mariano test.

    Notes
    -----
    The Mincer-Zarnowitz columns are empty for a constant forecast, whose slope is not
    identified.
    """
    require_columns(forecasts, [proxy])
    names = [str(name) for name in forecasts.columns if name != proxy]
    benchmark = names[0] if benchmark is None else benchmark
    require_columns(forecasts, [benchmark])
    target = forecasts[proxy]
    rows = {}
    for name in names:
        row = {
            loss: float(volatility_loss(forecasts[name], target, loss).mean())
            for loss in ("qlike", "mse", "mae")
        }
        row |= {"mz_slope": np.nan, "mz_pvalue": np.nan}
        if np.ptp(forecasts[name].to_numpy()) > 0:
            optimality = mincer_zarnowitz(forecasts[name], target)
            row |= {"mz_slope": optimality.details["b"], "mz_pvalue": optimality.pvalue}
        row |= {"dm_statistic": np.nan, "dm_pvalue": np.nan}
        if name != benchmark:
            test = diebold_mariano(
                volatility_loss(forecasts[name], target, test_loss),
                volatility_loss(forecasts[benchmark], target, test_loss),
            )
            row |= {"dm_statistic": test.statistic, "dm_pvalue": test.pvalue}
        rows[name] = row
    return pd.DataFrame(rows).T
