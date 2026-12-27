"""Deterministic synthetic datasets with known data-generating processes.

Every function takes an explicit ``seed`` and returns the data together with the true
parameters, so tests and examples can check that an estimator recovers them. The data are
artificial: nothing estimated on them is evidence about real markets or firms.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fin_econometrics.utils.exceptions import DataError


@dataclass(frozen=True)
class SyntheticData:
    """A simulated dataset and the parameters that generated it."""

    frame: pd.DataFrame
    truth: Mapping[str, Any]


def linear_data(
    n: int = 500,
    beta: Sequence[float] = (1.0, 0.5, -0.8),
    *,
    heteroskedastic: bool = False,
    error_ar: float = 0.0,
    n_clusters: int | None = None,
    seed: int = 0,
) -> SyntheticData:
    """Linear model ``y = b0 + b1 x1 + ... + e``.

    Parameters
    ----------
    n
        Observations.
    beta
        Intercept followed by slopes.
    heteroskedastic
        Let the error standard deviation grow with ``abs(x1)``.
    error_ar
        AR(1) coefficient of the error, with an equally persistent ``x1``.
    n_clusters
        Add a ``cluster`` column with common shocks in both ``x1`` and the error.
    seed
        Random seed.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, len(beta) - 1))
    error = rng.standard_normal(n)
    if error_ar:
        error = _ar1_filter(error, error_ar)
        X[:, 0] = _ar1_filter(X[:, 0], error_ar)
    frame = pd.DataFrame(X, columns=[f"x{j}" for j in range(1, len(beta))])
    if n_clusters is not None:
        cluster = np.arange(n) % n_clusters
        frame["x1"] += rng.standard_normal(n_clusters)[cluster]
        error = error + rng.standard_normal(n_clusters)[cluster]
        frame["cluster"] = cluster
    if heteroskedastic:
        error = error * (0.3 + np.abs(frame["x1"].to_numpy()))
    slopes = frame[[f"x{j}" for j in range(1, len(beta))]].to_numpy() @ np.asarray(beta[1:])
    frame.insert(0, "y", beta[0] + slopes + error)
    names = ["Intercept", *[f"x{j}" for j in range(1, len(beta))]]
    return SyntheticData(frame, dict(zip(names, beta, strict=True)))


def arma_data(
    n: int = 1000,
    ar: Sequence[float] = (0.6,),
    ma: Sequence[float] = (),
    *,
    constant: float = 0.0,
    sigma: float = 1.0,
    burn: int = 500,
    seed: int = 0,
) -> SyntheticData:
    """ARMA process with mean ``constant / (1 - sum(ar))``."""
    from scipy.signal import lfilter

    rng = np.random.default_rng(seed)
    shocks = sigma * rng.standard_normal(n + burn)
    values = lfilter([1.0, *ma], [1.0, *[-a for a in ar]], shocks)[burn:]
    mean = constant / (1 - sum(ar))
    frame = pd.DataFrame({"y": values + mean}, index=_month_index(n))
    return SyntheticData(
        frame, {"ar": tuple(ar), "ma": tuple(ma), "mean": mean, "sigma2": sigma**2}
    )


def random_walk(n: int = 500, *, drift: float = 0.0, seed: int = 0) -> SyntheticData:
    """Random walk, the textbook process with a unit root."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"y": np.cumsum(drift + rng.standard_normal(n))}, index=_month_index(n))
    return SyntheticData(frame, {"drift": drift})


def cointegrated_data(
    n: int = 800, *, beta: float = 2.0, adjustment: float = -0.2, seed: int = 0
) -> SyntheticData:
    """Two I(1) series with ``y - beta * x`` stationary.

    ``x`` is a random walk and ``y`` closes the gap at speed ``adjustment``.
    """
    rng = np.random.default_rng(seed)
    dx, ey = rng.standard_normal(n), 0.5 * rng.standard_normal(n)
    x = np.cumsum(dx)
    gap = np.zeros(n)
    for t in range(1, n):
        gap[t] = (1 + adjustment) * gap[t - 1] + ey[t]
    frame = pd.DataFrame({"y": beta * x + gap, "x": x}, index=_month_index(n))
    return SyntheticData(frame, {"beta": beta, "adjustment": adjustment})


def var_data(
    n: int = 1000,
    coefficients: Sequence[Sequence[float]] = ((0.5, 0.0), (0.3, 0.4)),
    covariance: Sequence[Sequence[float]] = ((1.0, 0.3), (0.3, 1.0)),
    *,
    names: Sequence[str] = ("epu", "ret"),
    burn: int = 200,
    seed: int = 0,
) -> SyntheticData:
    """VAR(1) with zero mean. The default has causality from the first to the second."""
    A, sigma = np.asarray(coefficients, dtype=float), np.asarray(covariance, dtype=float)
    if np.abs(np.linalg.eigvals(A)).max() >= 1:
        raise DataError("the VAR is not stable")
    rng = np.random.default_rng(seed)
    shocks = rng.multivariate_normal(np.zeros(len(A)), sigma, size=n + burn)
    values = np.zeros_like(shocks)
    for t in range(1, n + burn):
        values[t] = A @ values[t - 1] + shocks[t]
    frame = pd.DataFrame(values[burn:], columns=list(names), index=_month_index(n))
    return SyntheticData(frame, {"coefficients": A, "covariance": sigma})


def garch_data(
    n: int = 3000,
    *,
    mu: float = 0.0003,
    omega: float = 2e-6,
    alpha: float = 0.08,
    beta: float = 0.90,
    gamma: float = 0.0,
    degrees_of_freedom: float | None = None,
    burn: int = 1000,
    seed: int = 0,
) -> SyntheticData:
    """Daily returns (decimal) from a GARCH(1,1) or GJR-GARCH(1,1,1).

    ``variance`` in the frame is the true conditional variance, which is never observed
    in real data. ``degrees_of_freedom`` switches to standardised Student-t innovations.
    """
    persistence = alpha + beta + gamma / 2
    if persistence >= 1:
        raise DataError("alpha + beta + gamma/2 must be below one")
    rng = np.random.default_rng(seed)
    if degrees_of_freedom is None:
        z = rng.standard_normal(n + burn)
    else:
        z = rng.standard_t(degrees_of_freedom, n + burn)
        z *= np.sqrt((degrees_of_freedom - 2) / degrees_of_freedom)
    variance = np.empty(n + burn)
    shock = np.empty(n + burn)
    variance[0] = omega / (1 - persistence)
    shock[0] = np.sqrt(variance[0]) * z[0]
    for t in range(1, n + burn):
        leverage = gamma * (shock[t - 1] < 0)
        variance[t] = omega + (alpha + leverage) * shock[t - 1] ** 2 + beta * variance[t - 1]
        shock[t] = np.sqrt(variance[t]) * z[t]
    index = pd.bdate_range("2010-01-04", periods=n, name="date")
    frame = pd.DataFrame({"ret": mu + shock[burn:], "variance": variance[burn:]}, index=index)
    return SyntheticData(
        frame,
        {
            "mu": mu,
            "omega": omega,
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "nu": degrees_of_freedom,
            "persistence": persistence,
        },
    )


def corporate_panel(
    n_firms: int = 300,
    n_years: int = 12,
    *,
    beta_q: float = 0.03,
    beta_cash_flow: float = 0.10,
    beta_uncertainty: float = -0.02,
    missing_share: float = 0.0,
    seed: int = 0,
) -> SyntheticData:
    r"""Firm-year panel for corporate investment and policy uncertainty.

    .. math::
        I_{it} = \alpha_i + \lambda_t + \beta_q Q_{it} + \beta_c CF_{it}
                 + \beta_u\,(EPU_t \times s_i) + \varepsilon_{it}

    ``exposure`` (:math:`s_i`) is firm specific and ``epu`` varies only over time, so the
    level of ``epu`` is absorbed by year effects and only the interaction is identified.
    Firm effects are correlated with Q, which biases pooled OLS, and errors are serially
    correlated within firms, which invalidates conventional standard errors.
    """
    rng = np.random.default_rng(seed)
    firm = np.repeat(np.arange(n_firms), n_years)
    year = np.tile(np.arange(n_years), n_firms)
    firm_effect = 0.04 * rng.standard_normal(n_firms)
    year_effect = 0.01 * rng.standard_normal(n_years)
    epu = 1.2 + _ar1_filter(0.3 * rng.standard_normal(n_years), 0.6)
    exposure = rng.uniform(0, 1, n_firms)
    industry = rng.integers(0, 8, n_firms)

    q = 1.5 + 8.0 * firm_effect[firm] + _entity_ar1(rng, n_firms, n_years, 0.5, 0.4)
    cash_flow = 0.08 + _entity_ar1(rng, n_firms, n_years, 0.3, 0.06)
    size = 7.0 + 1.2 * rng.standard_normal(n_firms)[firm] + 0.03 * year
    error = _entity_ar1(rng, n_firms, n_years, 0.6, 0.03)
    size = size + _entity_ar1(rng, n_firms, n_years, 0.6, 0.15)
    interaction = epu[year] * exposure[firm]
    investment = (
        0.02
        + firm_effect[firm]
        + year_effect[year]
        + beta_q * q
        + beta_cash_flow * cash_flow
        + beta_uncertainty * interaction
        + error
    )
    frame = pd.DataFrame(
        {
            "firm": firm,
            "year": 2010 + year,
            "industry": industry[firm],
            "investment": investment,
            "tobin_q": q,
            "cash_flow": cash_flow,
            "size": size,
            "epu": epu[year],
            "exposure": exposure[firm],
            "epu_exposure": interaction,
        }
    )
    if missing_share > 0:
        frame = frame[rng.uniform(size=len(frame)) >= missing_share].reset_index(drop=True)
    return SyntheticData(
        frame,
        {"tobin_q": beta_q, "cash_flow": beta_cash_flow, "epu_exposure": beta_uncertainty},
    )


def did_data(
    n_units: int = 200,
    n_periods: int = 10,
    *,
    cohorts: Mapping[int, float] | None = None,
    effect: float = 1.0,
    effect_growth: float = 0.0,
    cohort_effects: Mapping[int, float] | None = None,
    trend_violation: float = 0.0,
    noise: float = 0.5,
    seed: int = 0,
) -> SyntheticData:
    """Panel with treated and never-treated units, possibly with staggered adoption.

    Parameters
    ----------
    n_units, n_periods
        Panel dimensions; periods are numbered from 1.
    cohorts
        Share of units first treated in each period. The remaining units are never
        treated and have ``first_treated = 0``. Default: half treated from the middle.
    effect
        Treatment effect in the adoption period, unless ``cohort_effects`` overrides it.
    effect_growth
        Increase of the effect with every period of exposure.
    cohort_effects
        Adoption-period effect for each cohort.
    trend_violation
        Extra linear trend of ever-treated units, which violates parallel trends.
    noise
        Standard deviation of the idiosyncratic error.
    seed
        Random seed.
    """
    if cohorts is None:
        cohorts = {n_periods // 2 + 1: 0.5}
    if sum(cohorts.values()) >= 1:
        raise DataError("cohort shares must leave some never-treated units")
    rng = np.random.default_rng(seed)
    first_treated = np.zeros(n_units, dtype=int)
    start = 0
    for adoption, share in cohorts.items():
        stop = start + round(share * n_units)
        first_treated[start:stop] = adoption
        start = stop
    unit = np.repeat(np.arange(n_units), n_periods)
    period = np.tile(np.arange(1, n_periods + 1), n_units)
    first = first_treated[unit]
    ever = first > 0
    treated = ever & (period >= first)
    base = np.full(len(unit), effect, dtype=float)
    for cohort, value in (cohort_effects or {}).items():
        base[first == cohort] = value
    effects = np.where(treated, base + effect_growth * (period - first), 0.0)
    y = (
        rng.standard_normal(n_units)[unit]
        + ever * 0.5
        + (0.2 * np.arange(n_periods) + 0.3 * rng.standard_normal(n_periods))[period - 1]
        + trend_violation * ever * period
        + effects
        + noise * rng.standard_normal(len(unit))
    )
    frame = pd.DataFrame(
        {
            "unit": unit,
            "period": period,
            "first_treated": first,
            "ever_treated": ever.astype(int),
            "treated": treated.astype(int),
            "y": y,
            "true_effect": effects,
        }
    )
    return SyntheticData(frame, {"att": float(effects[treated].mean())})


def iv_data(
    n: int = 2000,
    *,
    beta: float = 0.5,
    first_stage: Sequence[float] = (0.6, 0.4),
    endogeneity: float = 0.6,
    direct_effect: float = 0.0,
    seed: int = 0,
) -> SyntheticData:
    """Structural equation with one endogenous regressor ``x`` and instruments ``z1, z2...``.

    Parameters
    ----------
    n
        Observations.
    beta
        Causal effect of ``x`` on ``y``.
    first_stage
        Effect of each instrument on ``x``; small values create weak instruments.
    endogeneity
        Correlation between the structural and first-stage errors.
    direct_effect
        Effect of ``z1`` on ``y`` that violates the exclusion restriction.
    seed
        Random seed.
    """
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, len(first_stage)))
    control = rng.standard_normal(n)
    v = rng.standard_normal(n)
    u = endogeneity * v + np.sqrt(1 - endogeneity**2) * rng.standard_normal(n)
    x = Z @ np.asarray(first_stage) + 0.3 * control + v
    y = 1.0 + beta * x + 0.4 * control + direct_effect * Z[:, 0] + u
    frame = pd.DataFrame({"y": y, "x": x, "control": control})
    for j in range(len(first_stage)):
        frame[f"z{j + 1}"] = Z[:, j]
    return SyntheticData(frame, {"x": beta, "control": 0.4, "Intercept": 1.0})


def rdd_data(
    n: int = 3000,
    *,
    effect: float = 0.4,
    cutoff: float = 0.0,
    compliance: float = 1.0,
    noise: float = 0.3,
    seed: int = 0,
) -> SyntheticData:
    """Regression discontinuity data; ``compliance < 1`` makes the design fuzzy."""
    rng = np.random.default_rng(seed)
    score = rng.uniform(-1, 1, n)
    eligible = score >= 0
    base_rate = (1 - compliance) / 2
    probability = np.where(eligible, base_rate + compliance, base_rate)
    treated = rng.uniform(size=n) < probability
    y = 0.5 + 0.8 * score - 0.6 * score**2 + 0.3 * score**3 + effect * treated
    y = y + noise * rng.standard_normal(n)
    covariate = 0.3 * score + rng.standard_normal(n)
    frame = pd.DataFrame(
        {
            "score": score + cutoff,
            "eligible": eligible.astype(int),
            "treated": treated.astype(int),
            "covariate": covariate,
            "y": y,
        }
    )
    return SyntheticData(frame, {"effect": effect, "cutoff": cutoff})


def event_study_returns(
    n_firms: int = 40,
    n_days: int = 400,
    *,
    abnormal_return: float = 0.02,
    event_volatility: float = 1.0,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, Mapping[str, float]]:
    """Daily stock returns with an abnormal return on each firm's event day.

    Returns
    -------
    returns, market, events, truth
        Wide returns, market return, a frame with ``firm`` and ``date`` of each event,
        and the true effect. ``event_volatility`` multiplies the residual standard
        deviation on the event day, which breaks tests that assume constant variance.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n_days, name="date")
    market = 0.0004 + 0.01 * rng.standard_normal(n_days)
    betas = rng.uniform(0.6, 1.4, n_firms)
    noise = 0.015 * rng.standard_normal((n_days, n_firms))
    event_rows = rng.integers(250, n_days - 30, n_firms)
    columns = np.arange(n_firms)
    noise[event_rows, columns] = noise[event_rows, columns] * event_volatility + abnormal_return
    firms = [f"firm{j:03d}" for j in range(n_firms)]
    returns = pd.DataFrame(market[:, None] * betas + noise, index=dates, columns=firms)
    events = pd.DataFrame({"firm": firms, "date": dates[event_rows]})
    return returns, pd.Series(market, dates, name="market"), events, {"day0": abnormal_return}


def factor_model_returns(
    n_months: int = 480,
    n_assets: int = 25,
    *,
    premia: Sequence[float] = (0.006, 0.002, 0.003),
    alpha: float = 0.0,
    residual_volatility: float = 0.02,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, Mapping[str, Any]]:
    """Monthly excess returns of test assets driven by three traded factors.

    Returns
    -------
    excess_returns, factors, truth
        ``truth`` holds betas (assets x factors), premia and alphas. A non-zero ``alpha``
        is given to every second asset with alternating sign.
    """
    rng = np.random.default_rng(seed)
    names = ["MKT", "SMB", "HML"][: len(premia)]
    volatility = np.array([0.045, 0.03, 0.03])[: len(premia)]
    dates = pd.date_range("1980-01-31", periods=n_months, freq="ME", name="date")
    factors = np.asarray(premia) + volatility * rng.standard_normal((n_months, len(premia)))
    betas = np.column_stack(
        [rng.uniform(0.7, 1.3, n_assets)]
        + [rng.uniform(-0.6, 1.0, n_assets) for _ in range(len(premia) - 1)]
    )
    alphas = alpha * np.where(np.arange(n_assets) % 2 == 0, 1.0, -1.0)
    noise = residual_volatility * rng.standard_normal((n_months, n_assets))
    assets = [f"P{j + 1:02d}" for j in range(n_assets)]
    returns = pd.DataFrame(alphas + factors @ betas.T + noise, index=dates, columns=assets)
    truth = {
        "betas": pd.DataFrame(betas, index=assets, columns=names),
        "premia": pd.Series(premia, index=names),
        "alphas": pd.Series(alphas, index=assets),
    }
    return returns, pd.DataFrame(factors, index=dates, columns=names), truth


def stock_panel(
    n_stocks: int = 300,
    n_months: int = 120,
    *,
    premium_value: float = 0.004,
    premium_size: float = -0.002,
    seed: int = 0,
) -> SyntheticData:
    """Stock-month panel in which characteristics known at t-1 predict returns at t.

    ``log_size`` and ``book_to_market`` are the end-of-previous-month values, so they can
    be used directly as sorting variables for ``ret_excess``. ``market_equity`` is also
    lagged and serves as value weight. ``exchange`` marks NYSE stocks, which are larger.
    """
    rng = np.random.default_rng(seed)
    stock = np.tile(np.arange(n_stocks), n_months)
    month = np.repeat(np.arange(n_months), n_stocks)
    size_level = rng.standard_normal(n_stocks)
    value_level = rng.standard_normal(n_stocks)
    size = _ar1_panel_by_month(rng, size_level, n_months, 0.95)
    value = _ar1_panel_by_month(rng, value_level, n_months, 0.90)
    market = 0.006 + 0.045 * rng.standard_normal(n_months)
    beta = rng.uniform(0.6, 1.4, n_stocks)
    returns = (
        beta[stock] * market[month]
        + premium_size * size
        + premium_value * value
        + 0.08 * rng.standard_normal(len(stock))
    )
    dates = pd.date_range("2005-01-31", periods=n_months, freq="ME")
    frame = pd.DataFrame(
        {
            "stock": stock,
            "date": dates[month],
            "ret_excess": returns,
            "log_size": size,
            "book_to_market": value,
            "market_equity": np.exp(6 + 1.5 * size),
            "exchange": np.where(size_level[stock] > 0, "NYSE", "NASDAQ"),
        }
    )
    truth = {"log_size": premium_size, "book_to_market": premium_value}
    return SyntheticData(frame, truth)


def _month_index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("1960-01-31", periods=n, freq="ME", name="date")


def _ar1_filter(shocks: np.ndarray, rho: float) -> np.ndarray:
    """Stationary AR(1) with the unconditional variance of the shocks."""
    values = np.empty_like(shocks)
    values[0] = shocks[0]
    scale = np.sqrt(1 - rho**2)
    for t in range(1, len(shocks)):
        values[t] = rho * values[t - 1] + scale * shocks[t]
    return values


def _entity_ar1(
    rng: np.random.Generator, n_entities: int, n_periods: int, rho: float, sigma: float
) -> np.ndarray:
    """AR(1) deviations for each entity, stacked by entity then period."""
    shocks = sigma * rng.standard_normal((n_periods, n_entities))
    return _ar1_filter(shocks, rho).T.ravel()


def _ar1_panel_by_month(
    rng: np.random.Generator, level: np.ndarray, n_months: int, rho: float
) -> np.ndarray:
    """Persistent characteristic, standardised within months and stacked by month."""
    values = level + _ar1_filter(0.7 * rng.standard_normal((n_months, len(level))), rho)
    values = (values - values.mean(axis=1, keepdims=True)) / values.std(axis=1, keepdims=True)
    return values.ravel()
