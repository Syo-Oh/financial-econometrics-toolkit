"""Time-series methods against known processes, hand calculations and other packages."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa import stattools

from fin_econometrics import time_series as ts
from fin_econometrics.data import synthetic as syn
from fin_econometrics.utils import (
    DataError,
    EstimationError,
    EstimationWarning,
    SpecificationError,
)


@pytest.fixture(scope="module")
def walk():
    return syn.random_walk(600, seed=1).frame["y"]


@pytest.fixture(scope="module")
def stationary():
    return syn.arma_data(600, ar=(0.5,), seed=1).frame["y"]


@pytest.fixture(scope="module")
def var():
    simulated = syn.var_data(3000, seed=4)
    return simulated, ts.fit_var(simulated.frame, lags=1)


# --- unit roots -------------------------------------------------------------------------


@pytest.mark.parametrize("test", [ts.adf, ts.phillips_perron, ts.dfgls, ts.zivot_andrews])
def test_unit_root_tests_separate_known_processes(test, walk, stationary):
    assert test(stationary).rejects(0.01)
    assert not test(walk).rejects(0.05)
    assert test(walk).null.startswith("unit root")


def test_kpss_has_the_opposite_null(walk, stationary):
    assert ts.kpss(walk).rejects(0.01)
    assert not ts.kpss(stationary).rejects(0.05)
    assert "stationary" in ts.kpss(walk).null


@pytest.mark.crosscheck
@pytest.mark.parametrize("trend", ["n", "c", "ct"])
def test_adf_matches_statsmodels(walk, trend):
    ours = ts.adf(walk, trend=trend, lags=3)
    other = stattools.adfuller(walk, maxlag=3, regression=trend, autolag=None, result_object=False)
    assert ours.statistic == pytest.approx(other[0])
    # arch and statsmodels approximate the same distribution with different surfaces.
    assert ours.pvalue == pytest.approx(other[1], abs=0.006)
    assert ours.critical_values["5%"] == pytest.approx(other[4]["5%"], abs=0.02)


@pytest.mark.crosscheck
def test_kpss_statistic_by_hand(stationary):
    lags, y = 6, stationary.to_numpy()
    e = y - y.mean()
    n = len(e)
    long_run = e @ e / n + sum(
        2 * (1 - j / (lags + 1)) * (e[j:] @ e[:-j]) / n for j in range(1, lags + 1)
    )
    expected = np.sum(np.cumsum(e) ** 2) / n**2 / long_run
    assert ts.kpss(stationary, lags=lags).statistic == pytest.approx(expected)


@pytest.mark.crosscheck
def test_phillips_perron_by_hand(stationary):
    y, lags = stationary.to_numpy(), 5
    X = sm.add_constant(y[:-1])
    fit = sm.OLS(y[1:], X).fit()
    e, n = fit.resid, len(y) - 1
    gamma0 = e @ e / n
    lam2 = gamma0 + sum(2 * (1 - j / (lags + 1)) * (e[j:] @ e[:-j]) / n for j in range(1, lags + 1))
    s2 = e @ e / (n - 2)
    t = (fit.params[1] - 1) / fit.bse[1]
    expected = np.sqrt(gamma0 / lam2) * t - 0.5 * (lam2 - gamma0) / np.sqrt(lam2) * (
        n * fit.bse[1] / np.sqrt(s2)
    )
    assert ts.phillips_perron(stationary, lags=lags).statistic == pytest.approx(expected)


def test_trend_matters_for_trend_stationary_series():
    noise = syn.arma_data(300, ar=(0.3,), seed=2).frame["y"]
    trending = noise + 0.1 * np.arange(300)
    assert not ts.adf(trending, trend="c").rejects()
    assert ts.adf(trending, trend="ct").rejects(0.01)


def test_stationarity_summary_readings(walk, stationary):
    table = ts.stationarity_summary(pd.DataFrame({"rw": walk, "ar": stationary}))
    assert table["reading"].to_dict() == {"rw": "unit root", "ar": "stationary"}


def test_invalid_series_are_rejected(walk):
    with pytest.raises(DataError, match="missing"):
        ts.adf(walk.where(walk > walk.median()))
    with pytest.raises(DataError, match="constant"):
        ts.adf(np.ones(100))
    with pytest.raises(DataError, match="at least 20"):
        ts.kpss(walk.head(10))


@pytest.mark.slow
def test_adf_has_the_right_size():
    rejections = [
        ts.adf(syn.random_walk(200, seed=s).frame["y"], lags=1).rejects(0.05) for s in range(1000)
    ]
    assert np.mean(rejections) == pytest.approx(0.05, abs=0.02)


# --- correlogram ------------------------------------------------------------------------


def test_correlogram_theory():
    y = syn.arma_data(20_000, ar=(0.7,), seed=3).frame["y"]
    table = ts.correlogram(y, 5)
    np.testing.assert_allclose(table["acf"], 0.7 ** np.arange(1, 6), atol=0.03)
    assert table.loc[1, "pacf"] == pytest.approx(0.7, abs=0.02)
    assert (table.loc[2:, "pacf"].abs() < 0.03).all()
    assert table.loc[1, "bound"] == pytest.approx(1.96 / np.sqrt(20_000), rel=1e-3)
    with pytest.raises(SpecificationError, match="too many"):
        ts.correlogram(y.head(20), 15)


# --- ARIMA ------------------------------------------------------------------------------


def test_arma_recovers_parameters():
    simulated = syn.arma_data(5000, ar=(0.6,), ma=(0.3,), constant=1.0, sigma=2.0, seed=5)
    result = ts.fit_arima(simulated.frame["y"], (1, 0, 1))
    truth = {"const": 2.5, "ar.L1": 0.6, "ma.L1": 0.3, "sigma2": 4.0}
    for name, value in truth.items():
        assert abs(result.params[name] - value) < 4 * result.std_errors[name], name
    assert result.estimator == "ARMA(1,1)"
    assert result.converged


def test_ar_forecast_follows_the_closed_form():
    y = syn.arma_data(500, ar=(0.8,), constant=1.0, seed=6).frame["y"]
    result = ts.fit_arima(y, (1, 0, 0))
    forecast = result.forecast(3, level=0.90)
    mean, phi, sigma2 = result.params[["const", "ar.L1", "sigma2"]]
    steps = np.arange(1, 4)
    np.testing.assert_allclose(forecast["mean"], mean + phi**steps * (y.iloc[-1] - mean))
    variance = sigma2 * np.cumsum(phi ** (2 * (steps - 1)))
    np.testing.assert_allclose(forecast["std_error"], np.sqrt(variance), rtol=1e-5)
    width = stats.norm.ppf(0.95) * forecast["std_error"]
    np.testing.assert_allclose(forecast["upper"] - forecast["mean"], width)
    assert forecast.index[0] == y.index[-1] + pd.offsets.MonthEnd()


@pytest.mark.crosscheck
def test_ar_estimates_agree_with_conditional_least_squares():
    y = syn.arma_data(4000, ar=(0.5, 0.2), seed=7).frame["y"]
    mle = ts.fit_arima(y, (2, 0, 0))
    from statsmodels.tsa.ar_model import AutoReg

    ols = AutoReg(y.to_numpy(), lags=2).fit()
    np.testing.assert_allclose(mle.params[["ar.L1", "ar.L2"]], ols.params[1:], atol=2e-3)


def test_integrated_models_and_drift():
    y = syn.random_walk(2000, drift=0.2, seed=8).frame["y"]
    result = ts.fit_arima(y, (0, 1, 0), trend="t")
    assert result.params.iloc[0] == pytest.approx(y.diff().mean(), abs=2e-3)
    assert len(result.residuals) == 1999
    np.testing.assert_allclose(
        result.residuals, y.diff().dropna() - result.params.iloc[0], atol=0.01
    )


def test_seasonal_and_exogenous_models():
    rng = np.random.default_rng(9)
    n = 600
    shocks = rng.standard_normal(n + 12)
    x = pd.DataFrame({"x": rng.standard_normal(n)})
    y = pd.Series(shocks[12:] + 0.6 * shocks[:-12] + 1.5 * x["x"], name="y")
    result = ts.fit_arima(y, (0, 0, 0), seasonal_order=(0, 0, 1, 12), exog=x)
    assert result.params["x"] == pytest.approx(1.5, abs=0.12)
    assert result.params["ma.S.L12"] == pytest.approx(0.6, abs=0.1)
    assert result.estimator == "SARIMAX(0,0,0)(0,0,1,12)"
    with pytest.raises(SpecificationError, match="future values"):
        result.forecast(2)
    future = result.forecast(1, exog=pd.DataFrame({"x": [10.0]}))
    assert future["mean"].iloc[0] > 10


def test_selection_finds_the_true_order_and_keeps_failures(monkeypatch):
    y = syn.arma_data(1200, ar=(0.5, 0.3), seed=10).frame["y"]
    selection = ts.select_arima(y, d=0, max_p=3, max_q=1)
    assert selection.best.order == (2, 0, 0)
    assert len(selection.table) == 8
    assert selection.table["bic"].is_monotonic_increasing

    from fin_econometrics.time_series import arima

    original = arima.fit_arima

    def sometimes(series, order, **kwargs):
        if order[0] == 1:
            raise EstimationError("planted failure")
        return original(series, order, **kwargs)

    monkeypatch.setattr(arima, "fit_arima", sometimes)
    with pytest.warns(EstimationWarning, match="1 of 2 models failed"):
        table = ts.select_arima(y.head(300), d=0, max_p=1, max_q=0).table
    assert table.loc[table["p"] == 1, "status"].item() == "planted failure"


def test_residual_diagnostics_react_to_a_wrong_model():
    y = syn.arma_data(1500, ar=(0.5, 0.3), seed=11).frame["y"]
    good = ts.residual_diagnostics(ts.fit_arima(y, (2, 0, 0)))
    bad = ts.residual_diagnostics(ts.fit_arima(y, (0, 0, 1)))
    assert good["pvalue"].iloc[0] > 0.01
    assert bad["pvalue"].iloc[0] < 1e-6
    assert good["distribution"].iloc[0] == "chi2(8)"


def test_near_unit_root_is_noted(walk):
    assert any("unit circle" in note for note in ts.fit_arima(walk, (1, 0, 0)).notes)


def test_rolling_forecast_has_no_look_ahead():
    y = syn.arma_data(140, ar=(0.7,), seed=12).frame["y"]
    table = ts.rolling_arima_forecast(y, (1, 0, 0), initial=100, refit_every=20)
    changed = y.copy()
    changed.iloc[130:] += 50
    again = ts.rolling_arima_forecast(changed, (1, 0, 0), initial=100, refit_every=20)
    pd.testing.assert_series_equal(table["forecast"].iloc[:31], again["forecast"].iloc[:31])
    first = ts.fit_arima(y.iloc[:100], (1, 0, 0)).forecast(1)["mean"].iloc[0]
    assert table["forecast"].iloc[0] == pytest.approx(first)
    assert table["naive"].iloc[0] == y.iloc[99]


# --- forecast evaluation ------------------------------------------------------------------


@pytest.mark.crosscheck
@pytest.mark.parametrize("horizon", [1, 4])
def test_diebold_mariano_matches_statsmodels(horizon):
    rng = np.random.default_rng(13)
    actual = rng.standard_normal(200)
    a, b = actual + rng.normal(0, 1.0, 200), actual + rng.normal(0, 1.2, 200)
    ours = ts.diebold_mariano((actual - a) ** 2, (actual - b) ** 2, horizon=horizon)
    other = stattools.diebold_mariano_test(actual, a, b, harvey_adj=True, horizon=horizon)
    assert ours.statistic == pytest.approx(other.statistic)
    assert ours.pvalue == pytest.approx(other.pvalue)
    assert ours.statistic < 0


def test_forecast_accuracy_by_hand():
    frame = pd.DataFrame({"actual": [1.0, 2.0], "a": [0.0, 4.0], "b": [1.0, 2.0]})
    table = ts.forecast_accuracy(frame)
    assert table.loc["a", "rmse"] == pytest.approx(np.sqrt(2.5))
    assert table.loc["a", "bias"] == pytest.approx(-0.5)
    assert table.loc["b", "relative_rmse"] == 0


# --- VAR ----------------------------------------------------------------------------------


def test_var_recovers_coefficients(var):
    simulated, result = var
    estimated = np.vstack([result.equations[n].params.iloc[1:] for n in result.names])
    np.testing.assert_allclose(estimated, simulated.truth["coefficients"], atol=0.05)
    assert result.stable
    assert result.max_root == pytest.approx(0.5, abs=0.05)


@pytest.mark.crosscheck
def test_var_equations_equal_single_equation_ols(var):
    simulated, _ = var
    frame = simulated.frame.head(300)
    result = ts.fit_var(frame, lags=2)
    lagged = pd.concat([frame.shift(1), frame.shift(2)], axis=1).iloc[2:]
    X = sm.add_constant(lagged.to_numpy())
    for name in result.names:
        single = sm.OLS(frame[name].iloc[2:].to_numpy(), X).fit()
        np.testing.assert_allclose(result.equations[name].params, single.params)
        np.testing.assert_allclose(result.equations[name].std_errors, single.bse)
        assert result.equations[name].fit_stats["r2"] == pytest.approx(single.rsquared)


@pytest.mark.crosscheck
def test_granger_test_equals_restricted_regression(var):
    simulated, _ = var
    frame = simulated.frame.head(400)
    result = ts.fit_var(frame, lags=2)
    test = ts.granger_causality(result, "ret", "epu")
    y = frame["ret"].iloc[2:].to_numpy()
    own = [frame["ret"].shift(j).iloc[2:] for j in (1, 2)]
    other = [frame["epu"].shift(j).iloc[2:] for j in (1, 2)]
    small = sm.OLS(y, sm.add_constant(np.column_stack(own))).fit()
    large = sm.OLS(y, sm.add_constant(np.column_stack([*own, *other]))).fit()
    assert test.statistic == pytest.approx(large.compare_f_test(small)[0])


def test_granger_direction(var):
    _, result = var
    assert ts.granger_causality(result, "ret", "epu").rejects(0.001)
    assert not ts.granger_causality(result, "epu", "ret").rejects(0.01)
    with pytest.raises(SpecificationError, match="not in the VAR"):
        ts.granger_causality(result, "ret", "gdp")


def test_impulse_responses_and_fevd_by_hand(var):
    _, result = var
    A = np.vstack([result.equations[n].params.iloc[1:] for n in result.names])
    sigma = np.asarray(result.native.sigma_u)
    P = np.linalg.cholesky(sigma)
    theta = np.array([np.linalg.matrix_power(A, h) @ P for h in range(5)])
    responses = ts.impulse_responses(result, 4)
    chosen = responses[(responses["impulse"] == "epu") & (responses["response"] == "ret")]
    np.testing.assert_allclose(chosen["estimate"], theta[:, 1, 0])
    cumulative = ts.impulse_responses(result, 4, cumulative=True)
    picked = cumulative[(cumulative["impulse"] == "epu") & (cumulative["response"] == "ret")]
    np.testing.assert_allclose(picked["estimate"], np.cumsum(theta[:, 1, 0]))

    shares = ts.variance_decomposition(result, 5)
    contributions = (theta**2).cumsum(axis=0)
    expected = contributions / contributions.sum(axis=2, keepdims=True)
    np.testing.assert_allclose(shares.loc["ret"], expected[:, 1, :])
    np.testing.assert_allclose(shares.sum(axis=1), 1)


def test_band_methods_agree_and_are_reproducible():
    frame = syn.var_data(300, seed=5).frame
    result = ts.fit_var(frame, lags=1)
    asymptotic = ts.impulse_responses(result, 5)
    simulated = ts.impulse_responses(result, 5, bands="monte_carlo", repetitions=300, seed=1)
    again = ts.impulse_responses(result, 5, bands="monte_carlo", repetitions=300, seed=1)
    pd.testing.assert_frame_equal(simulated, again)
    np.testing.assert_allclose(asymptotic["upper"], simulated["upper"], atol=0.06)


def test_lag_selection_and_diagnostics(var):
    simulated, result = var
    chosen = ts.fit_var(simulated.frame, criterion="bic", max_lags=6)
    assert chosen.lags == 1
    assert chosen.lag_table is not None
    table = ts.var_diagnostics(result)
    assert table.loc["Portmanteau test", "pvalue"] > 0.01
    forecast = result.forecast(3)
    assert forecast.index.names == ["variable", "date"]
    A = np.vstack([result.equations[n].params for n in result.names])
    expected = A[:, 0] + A[:, 1:] @ simulated.frame.iloc[-1].to_numpy()
    assert forecast.loc["ret", "mean"].iloc[0] == pytest.approx(expected[1])


def test_var_input_problems():
    frame = syn.var_data(100, seed=1).frame
    with pytest.raises(DataError, match="at least two"):
        ts.fit_var(frame[["epu"]])
    with pytest.raises(DataError, match="constant"):
        ts.fit_var(frame.assign(c=1.0))
    with pytest.raises(DataError, match="time order"):
        ts.fit_var(frame.iloc[::-1], lags=1)
    with pytest.raises(DataError, match="too few"):
        ts.fit_var(frame.head(8), lags=4)


# --- cointegration ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pair():
    return syn.cointegrated_data(4000, seed=3)


@pytest.mark.crosscheck
def test_engle_granger(pair):
    from arch.unitroot.cointegration import engle_granger

    ours = ts.engle_granger(pair.frame, "y")
    assert ours.rejects(0.01)
    assert ours.details["long-run coefficients"]["x"] == pytest.approx(2.0, abs=0.02)
    fixed = ts.engle_granger(pair.frame, "y", max_lags=0)
    other = engle_granger(pair.frame["y"], pair.frame["x"], trend="c", lags=0)
    assert fixed.statistic == pytest.approx(other.stat)
    independent = pd.DataFrame(
        {
            "y": syn.random_walk(800, seed=20).frame["y"],
            "x": syn.random_walk(800, seed=21).frame["y"],
        }
    )
    assert not ts.engle_granger(independent, "y").rejects(0.05)


@pytest.mark.crosscheck
def test_johansen_statistics_by_hand(pair):
    y = pair.frame.to_numpy()
    dy = np.diff(y, axis=0)
    lags = 1
    Z0, Z1 = dy[lags:], y[lags:-1]
    Z2 = np.column_stack([np.ones(len(Z0)), dy[:-1]])

    def partial(Z):
        return Z - Z2 @ np.linalg.lstsq(Z2, Z, rcond=None)[0]

    R0, R1 = partial(Z0), partial(Z1)
    T = len(R0)
    S00, S11, S01 = R0.T @ R0 / T, R1.T @ R1 / T, R0.T @ R1 / T
    eigenvalues = np.linalg.eigvals(np.linalg.solve(S11, S01.T) @ np.linalg.solve(S00, S01))
    eigenvalues = np.sort(eigenvalues.real)[::-1]
    logs = -T * np.log(1 - eigenvalues)
    result = ts.johansen(pair.frame, lags=lags)
    np.testing.assert_allclose(result.trace["statistic"], np.cumsum(logs[::-1])[::-1], rtol=1e-3)
    np.testing.assert_allclose(result.max_eigenvalue["statistic"], logs, rtol=1e-3)
    assert result.rank(level="1%") == 1
    assert result.rank("max_eigenvalue", "1%") == 1


def test_johansen_rank_zero_for_independent_walks():
    frame = pd.DataFrame({f"w{s}": syn.random_walk(800, seed=s).frame["y"] for s in (30, 31, 32)})
    assert ts.johansen(frame, lags=1).rank() == 0


def test_vecm_recovers_long_run_relation_and_adjustment(pair):
    result = ts.fit_vecm(pair.frame, rank=1, lags=1)
    assert result.beta.loc["y"].item() == pytest.approx(1)
    assert result.beta.loc["x"].item() == pytest.approx(-2.0, abs=0.02)
    assert result.alpha.loc["y"].item() == pytest.approx(-0.2, abs=0.12)
    assert result.alpha_pvalues.loc["y"].item() < 0.01
    assert abs(result.alpha.loc["x"].item()) < 3 * result.alpha_std_errors.loc["x"].item()
    forecast = result.forecast(200)
    gap = forecast.loc["y", "mean"].iloc[-1] - 2 * forecast.loc["x", "mean"].iloc[-1]
    assert abs(gap) < 0.6, "long-horizon forecasts must respect the long-run relation"
    responses = result.impulse_responses(50)
    last = responses[(responses["horizon"] == 50) & (responses["impulse"] == "x")]
    assert last["estimate"].iloc[0] / last["estimate"].iloc[1] == pytest.approx(2, abs=0.05)
    with pytest.raises(SpecificationError, match="rank must be"):
        ts.fit_vecm(pair.frame, rank=2)


# --- structural breaks ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def broken():
    frame = syn.linear_data(300, seed=14).frame
    frame.loc[180:, "y"] += 1.0 * frame.loc[180:, "x1"] + 0.8
    return frame


@pytest.mark.crosscheck
def test_chow_equals_the_classical_f_test(broken):
    formula = "y ~ x1 + x2"
    ours = ts.chow_test(broken, formula, 180, cov_type="conventional")
    X, y = sm.add_constant(broken[["x1", "x2"]]), broken["y"]
    pooled = sm.OLS(y, X).fit().ssr
    split = sm.OLS(y[:180], X[:180]).fit().ssr + sm.OLS(y[180:], X[180:]).fit().ssr
    expected = (pooled - split) / 3 / (split / (300 - 6))
    assert ours.statistic == pytest.approx(expected)
    assert ours.pvalue == pytest.approx(stats.f.sf(expected, 3, 294))


def test_break_tests_find_the_break_and_respect_the_null(broken):
    from fin_econometrics.regression import ols

    formula = "y ~ x1 + x2"
    found = ts.sup_wald_test(broken, formula)
    assert found.rejects(0.01)
    assert abs(found.details["estimated first observation after the break"] - 180) <= 5
    assert ts.cusum_test(ols(broken, formula)).rejects(0.05)
    stable = syn.linear_data(300, seed=15).frame
    assert not ts.sup_wald_test(stable, formula).rejects(0.01)
    assert not ts.cusum_test(ols(stable, formula)).rejects(0.01)


@pytest.mark.crosscheck
@pytest.mark.parametrize(("k", "published"), [(1, (7.12, 8.68, 12.16)), (2, (10.0, 11.72, 15.56))])
def test_simulated_critical_values_match_published_tables(k, published):
    """Values for 15% trimming in Stock and Watson, Introduction to Econometrics (QLR table)."""
    formula = "y ~ x1" if k == 2 else "y ~ 1"
    test = ts.sup_wald_test(syn.linear_data(200, seed=1).frame, formula)
    np.testing.assert_allclose(list(test.critical_values.values()), published, rtol=0.035)
