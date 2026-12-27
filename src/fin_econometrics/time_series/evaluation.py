"""Forecast accuracy and tests of equal predictive ability."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from fin_econometrics.utils.design import as_series
from fin_econometrics.utils.exceptions import DataError, SpecificationError
from fin_econometrics.utils.results import HypothesisTest


def forecast_accuracy(
    forecasts: pd.DataFrame, *, actual: str = "actual", models: Sequence[str] | None = None
) -> pd.DataFrame:
    """Bias, MAE and RMSE of each forecast column against ``actual``.

    ``relative_rmse`` is relative to the first model listed. A difference in RMSE says
    nothing about significance; use :func:`diebold_mariano` for that.
    """
    names = [name for name in forecasts.columns if name != actual] if models is None else models
    if forecasts[[actual, *names]].isna().any(axis=None):
        raise DataError("forecasts contain missing values; compare models on a common sample")
    rows = {}
    for name in names:
        error = forecasts[actual] - forecasts[name]
        rows[name] = {
            "n": len(error),
            "bias": error.mean(),
            "mae": error.abs().mean(),
            "rmse": np.sqrt((error**2).mean()),
        }
    table = pd.DataFrame(rows).T.astype({"n": int})
    table["relative_rmse"] = table["rmse"] / table["rmse"].iloc[0]
    return table


def diebold_mariano(
    loss_a: Any, loss_b: Any, *, horizon: int = 1, lags: int | None = None
) -> HypothesisTest:
    r"""Diebold-Mariano test that two forecasts have equal expected loss.

    With :math:`d_t = L_{a,t} - L_{b,t}` the statistic is the mean of :math:`d_t` over its
    HAC standard error, with the small-sample correction of Harvey, Leybourne and Newbold
    (1997). A negative statistic favours model a.

    Parameters
    ----------
    loss_a, loss_b
        Loss series, for example squared errors or QLIKE, on the same dates.
    horizon
        Forecast horizon; h-step forecast errors are autocorrelated up to lag h - 1.
    lags
        Bartlett lags of the variance. Default: ``horizon - 1`` or
        :math:`\lceil T^{1/3} \rceil`, whichever is larger.

    Notes
    -----
    The test compares forecasts, not models. For nested models with estimated parameters
    the normal approximation fails (Clark and McCracken, 2001; West, 2006).
    """
    a = as_series(loss_a, "loss_a", in_order=True)
    b = as_series(loss_b, "loss_b", in_order=True)
    if len(a) != len(b):
        raise DataError("the loss series differ in length")
    labelled = isinstance(loss_a, pd.Series) and isinstance(loss_b, pd.Series)
    if labelled and not a.index.equals(b.index):
        raise DataError("the loss series have a different index; align them by date first")
    d = a.to_numpy() - b.to_numpy()
    n = len(d)
    if n < 10:
        raise DataError("at least 10 forecasts are needed")
    if np.allclose(d, 0):
        raise SpecificationError("the two loss series are identical")
    lags = max(horizon - 1, int(np.ceil(n ** (1 / 3)))) if lags is None else lags
    centered = d - d.mean()
    variance = centered @ centered / n
    for j in range(1, lags + 1):
        variance += 2 * (1 - j / (lags + 1)) * (centered[j:] @ centered[:-j]) / n
    correction = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    statistic = float(d.mean() / np.sqrt(variance / n) * correction)
    return HypothesisTest(
        name="Diebold-Mariano test",
        statistic=statistic,
        pvalue=float(2 * stats.t.sf(abs(statistic), n - 1)),
        null="equal expected loss",
        alternative="the forecasts differ in expected loss",
        distribution=f"t({n - 1})",
        details={"mean loss difference (a - b)": float(d.mean()), "HAC lags": lags},
    )
