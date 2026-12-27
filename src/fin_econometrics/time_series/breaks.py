"""Tests for structural change in regressions on time series."""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import breaks_cusumolsresid

from fin_econometrics.regression.linear import CovarianceType, ols
from fin_econometrics.utils.design import build_design
from fin_econometrics.utils.exceptions import SpecificationError
from fin_econometrics.utils.periods import require_time_order
from fin_econometrics.utils.results import HypothesisTest, wald_test


def chow_test(
    data: pd.DataFrame, formula: str, break_at: Any, *, cov_type: CovarianceType = "HC1"
) -> HypothesisTest:
    """Chow test that all coefficients are equal before and after a known date.

    Parameters
    ----------
    data
        Observations in time order.
    formula
        Regression whose stability is tested.
    break_at
        First index label of the second regime. It must be chosen without looking at the
        data; for a date suggested by the data use :func:`sup_wald_test`.
    cov_type
        The test is a Wald test on interactions, so robust covariance is available. The
        classical F test corresponds to ``"conventional"``.
    """
    design = build_design(data, formula, caller_depth=2)
    after = np.asarray(design.data.index >= break_at)
    k = design.X.shape[1]
    if min(after.sum(), (~after).sum()) <= k:
        raise SpecificationError(f"each regime needs more than {k} observations")
    names = [f"x{j}" for j in range(k)]
    shifts = [f"d{j}" for j in range(k)]
    X = design.X.to_numpy()
    frame = pd.DataFrame(np.column_stack([X, X * after[:, None]]), columns=[*names, *shifts])
    frame["y"] = design.y.to_numpy()
    result = ols(frame, "y ~ 0 + " + " + ".join([*names, *shifts]), cov_type=cov_type)
    test = wald_test(result, shifts, use_f=True)
    return HypothesisTest(
        name="Chow test",
        statistic=test.statistic,
        pvalue=test.pvalue,
        null="constant coefficients",
        alternative=f"coefficients change at {break_at}",
        distribution=test.distribution,
        details={"observations before / after": f"{(~after).sum()} / {after.sum()}"},
    )


def cusum_test(result: Any) -> HypothesisTest:
    """OLS-CUSUM test for parameter stability at unknown dates.

    It has power against shifts in the intercept but little against changes in slopes
    when the regressors have mean zero. Residuals must be serially uncorrelated.
    """
    statistic, pvalue, critical = breaks_cusumolsresid(
        np.asarray(result.residuals), ddof=len(result.params)
    )
    return HypothesisTest(
        name="OLS-CUSUM test",
        statistic=float(statistic),
        pvalue=float(pvalue),
        null="stable parameters",
        alternative="the mean of the residuals shifts",
        critical_values={f"{level}%": float(value) for level, value in critical},
    )


@cache
def _sup_wald_draws(k: int, trim: float) -> np.ndarray:
    """Draws from the limit distribution of the sup-Wald statistic (Andrews, 1993).

    The limit is the supremum of a normalised squared Brownian bridge of dimension k over
    the trimmed interval. The seed is fixed, so p-values are deterministic.
    """
    rng = np.random.default_rng(20240101)
    repetitions, steps, chunk = 10_000, 2_000, 500
    grid = np.arange(1, steps + 1) / steps
    inside = (grid >= trim) & (grid <= 1 - trim)
    weight = grid[inside] * (1 - grid[inside])
    draws = []
    for _ in range(repetitions // chunk):
        total = np.zeros((chunk, inside.sum()))
        for _ in range(k):
            path = np.cumsum(rng.standard_normal((chunk, steps)), axis=1) / np.sqrt(steps)
            total += (path[:, inside] - grid[inside] * path[:, -1:]) ** 2
        draws.append((total / weight).max(axis=1))
    return np.sort(np.concatenate(draws))


def sup_wald_test(
    data: pd.DataFrame, formula: str, *, trim: float = 0.15, robust: bool = True
) -> HypothesisTest:
    """Andrews' sup-Wald test for one break at an unknown date.

    The Wald statistic is computed for every admissible date and the largest is compared
    with its own limit distribution. The p-value is simulated from that distribution with
    a fixed seed (10,000 draws, so its standard error is about 0.002 near 5%).

    Parameters
    ----------
    data
        Observations in time order.
    formula
        Regression with stationary regressors and serially uncorrelated errors.
    trim
        Share of observations excluded at both ends.
    robust
        Allow heteroskedasticity.
    """
    if not 0.05 <= trim < 0.5:
        raise SpecificationError("trim must be between 0.05 and 0.5")
    design = build_design(data, formula, caller_depth=2)
    require_time_order(design.data.index, "data")
    X, y = design.X.to_numpy(), design.y.to_numpy()
    X = X / np.sqrt((X**2).mean(axis=0))  # the statistic does not depend on units
    n, k = X.shape
    first, last = int(np.ceil(trim * n)), int(np.floor((1 - trim) * n))
    if first <= k + 1:
        raise SpecificationError(f"too few observations for {k} coefficients at trim {trim}")

    statistics = np.empty(last - first + 1)
    for position, split in enumerate(range(first, last + 1)):
        gap, variance = np.zeros(k), np.zeros((k, k))
        for sign, part in ((-1, slice(None, split)), (1, slice(split, None))):
            Xp, yp = X[part], y[part]
            if np.linalg.matrix_rank(Xp) < k:
                raise SpecificationError(
                    f"the regressors are collinear in {'the first' if sign < 0 else 'the last'} "
                    f"{len(yp)} observations, for example a dummy that does not vary there; no "
                    "break in its coefficient can be tested"
                )
            bread = np.linalg.inv(Xp.T @ Xp)
            beta = bread @ (Xp.T @ yp)
            residual = yp - Xp @ beta
            if robust:
                meat = (Xp * residual[:, None] ** 2).T @ Xp * len(yp) / (len(yp) - k)
                variance += bread @ meat @ bread
            else:
                variance += bread * (residual @ residual) / (len(yp) - k)
            gap += sign * beta
        statistics[position] = gap @ np.linalg.solve(variance, gap)
    best = int(np.argmax(statistics))
    draws = _sup_wald_draws(k, trim)
    # Number of draws at or above the statistic, counted with one extra to avoid zero.
    exceed = len(draws) - np.searchsorted(draws, statistics[best], side="left")
    return HypothesisTest(
        name="Sup-Wald test (Andrews)",
        statistic=float(statistics[best]),
        pvalue=float((exceed + 1) / (len(draws) + 1)),
        null="constant coefficients",
        alternative="one break at an unknown date",
        distribution=f"simulated, k = {k}, trim = {trim}",
        critical_values={
            f"{level}%": float(np.quantile(draws, 1 - level / 100)) for level in (10, 5, 1)
        },
        details={"estimated first observation after the break": design.data.index[first + best]},
    )
