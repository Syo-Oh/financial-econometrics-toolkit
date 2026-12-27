"""Volatility models against known processes and hand-coded recursions."""

import numpy as np
import pandas as pd
import pytest

from fin_econometrics import volatility as vol
from fin_econometrics.data.synthetic import garch_data
from fin_econometrics.utils import DataError, EstimationWarning, SpecificationError

GARCH = vol.VolatilitySpec("GARCH")
GJR = vol.VolatilitySpec("GJR")
EGARCH = vol.VolatilitySpec("EGARCH")


@pytest.fixture(scope="module")
def simulated():
    return garch_data(6000, seed=2)


@pytest.fixture(scope="module")
def fitted(simulated):
    return vol.fit_volatility(simulated.frame["ret"])


def test_garch_recovers_parameters(simulated, fitted):
    truth = simulated.truth
    expected = {"omega": truth["omega"] * 1e4, "alpha[1]": truth["alpha"], "beta[1]": truth["beta"]}
    for name, value in expected.items():
        assert abs(fitted.params[name] - value) < 4 * fitted.std_errors[name], name
    assert fitted.persistence == pytest.approx(0.98, abs=0.015)
    correlation = np.corrcoef(fitted.conditional_volatility**2, simulated.frame["variance"])[0, 1]
    assert correlation > 0.98
    assert fitted.half_life == pytest.approx(np.log(0.5) / np.log(fitted.persistence))
    level = fitted.conditional_volatility.mean() / np.sqrt(simulated.frame["variance"]).mean()
    assert level == pytest.approx(1, abs=0.03), "volatility must be in the unit of the input"


@pytest.mark.crosscheck
def test_variance_recursion_and_likelihood_by_hand(simulated, fitted):
    r = 100 * simulated.frame["ret"].to_numpy()
    mu, omega, alpha, beta = fitted.params[["mu", "omega", "alpha[1]", "beta[1]"]]
    e = r - mu
    h = np.empty(len(e))
    h[0] = (100 * fitted.conditional_volatility.iloc[0]) ** 2
    for t in range(1, len(e)):
        h[t] = omega + alpha * e[t - 1] ** 2 + beta * h[t - 1]
    np.testing.assert_allclose(np.sqrt(h) / 100, fitted.conditional_volatility, rtol=1e-8)
    loglik = -0.5 * np.sum(np.log(2 * np.pi) + np.log(h) + e**2 / h)
    assert fitted.fit_stats["loglik"] == pytest.approx(loglik)

    forecast = fitted.forecast(3)["variance"] * 1e4
    first = omega + alpha * e[-1] ** 2 + beta * h[-1]
    persistence = alpha + beta
    long_run = omega / (1 - persistence)
    expected = long_run + persistence ** np.arange(3) * (first - long_run)
    np.testing.assert_allclose(forecast, expected)
    assert fitted.unconditional_volatility == pytest.approx(np.sqrt(long_run) / 100)


def test_leverage_is_found_by_asymmetric_models_only_when_present(fitted):
    data = garch_data(6000, alpha=0.02, gamma=0.16, beta=0.88, seed=3).frame["ret"]
    symmetric = vol.fit_volatility(data)
    gjr = vol.fit_volatility(data, GJR)
    assert gjr.params["gamma[1]"] == pytest.approx(0.16, abs=0.05)
    assert gjr.pvalues["gamma[1]"] < 0.001
    assert gjr.persistence == pytest.approx(0.98, abs=0.02)
    assert vol.sign_bias_test(symmetric).rejects(0.05)
    assert not vol.sign_bias_test(gjr).rejects(0.01)
    assert not vol.sign_bias_test(fitted).rejects(0.01)
    egarch = vol.fit_volatility(data, EGARCH)
    assert egarch.params["gamma[1]"] < 0, "negative shocks raise volatility"
    curve = vol.news_impact_curve(egarch, [-0.03, 0.03])["volatility"]
    assert curve.iloc[0] > curve.iloc[1]


def test_news_impact_curves(fitted):
    curve = vol.news_impact_curve(fitted)["volatility"]
    np.testing.assert_allclose(curve.to_numpy(), curve.to_numpy()[::-1])
    assert curve.idxmin() == pytest.approx(0, abs=1e-12)
    with pytest.raises(SpecificationError, match="single lags"):
        vol.news_impact_curve(
            vol.fit_volatility(fitted.residuals.head(1000), vol.VolatilitySpec("GARCH", p=2))
        )


def test_egarch_news_impact_matches_the_arch_recursion():
    data = garch_data(1500, alpha=0.02, gamma=0.12, beta=0.90, seed=4).frame["ret"]
    result = vol.fit_volatility(data, EGARCH)
    average = float((result.conditional_volatility**2).mean())
    z = result.residuals.iloc[-1] / result.conditional_volatility.iloc[-1]
    curve = vol.news_impact_curve(result, [z * np.sqrt(average)])["volatility"].iloc[0]
    actual = result.forecast(1)["volatility"].iloc[0]
    # The two differ only in the lagged variance, whose log enters with weight beta.
    ratio = result.conditional_volatility.iloc[-1] ** 2 / average
    assert actual**2 == pytest.approx(curve**2 * ratio ** result.params["beta[1]"])


def test_student_t_innovations_and_skewed_persistence():
    data = garch_data(6000, degrees_of_freedom=6, seed=5).frame["ret"]
    student = vol.fit_volatility(data, vol.VolatilitySpec("GARCH", distribution="t"))
    assert abs(student.params["nu"] - 6) < 4 * student.std_errors["nu"]
    normal = vol.fit_volatility(data)
    assert student.fit_stats["bic"] < normal.fit_stats["bic"]
    skewed = vol.fit_volatility(data, vol.VolatilitySpec("GJR", distribution="skewt"))
    symmetric = vol.fit_volatility(data, vol.VolatilitySpec("GJR", distribution="t"))
    assert skewed.persistence == pytest.approx(symmetric.persistence, abs=0.01)


def test_arch_and_mean_models():
    data = garch_data(3000, alpha=0.4, beta=0.0, omega=1e-4, seed=6).frame["ret"]
    result = vol.fit_volatility(data, vol.VolatilitySpec("ARCH", p=1))
    assert result.estimator == "ARCH(1)"
    assert result.persistence == pytest.approx(0.4, abs=0.08)
    with_ar = vol.fit_volatility(data, vol.VolatilitySpec("ARCH", mean="ar", ar_lags=1))
    assert with_ar.nobs == 2999
    assert with_ar.standardized_residuals.notna().all()


def test_diagnostics_separate_good_and_bad_models(simulated, fitted):
    good = vol.volatility_diagnostics(fitted)
    assert good.loc["ARCH-LM (10)", "pvalue"] > 0.01
    from fin_econometrics.diagnostics import arch_lm

    raw = simulated.frame["ret"] - simulated.frame["ret"].mean()
    assert arch_lm(raw, 10).rejects(1e-6)


def test_comparison_table(simulated):
    data = simulated.frame["ret"].head(2000)
    table, results = vol.compare_volatility_models(data, [vol.VolatilitySpec("ARCH"), GARCH])
    assert table.index[0] == "GARCH(1,1)"
    assert set(results) == {"ARCH(1)", "GARCH(1,1)"}
    with pytest.raises(SpecificationError, match="same ar_lags"):
        vol.compare_volatility_models(data, [GARCH, vol.VolatilitySpec(mean="ar", ar_lags=1)])


def test_simulated_forecasts_are_reproducible():
    data = garch_data(1000, seed=7).frame["ret"]
    result = vol.fit_volatility(data, EGARCH)
    first, second = result.forecast(5, seed=1), result.forecast(5, seed=1)
    pd.testing.assert_frame_equal(first, second)
    assert np.isnan(result.unconditional_volatility)
    assert first["cumulative_volatility"].is_monotonic_increasing


@pytest.mark.parametrize("window", ["expanding", "rolling"])
def test_rolling_forecasts_have_no_look_ahead(window):
    returns = garch_data(700, seed=8).frame["ret"]
    options = {"initial": 500, "refit_every": 50, "window": window}
    table = vol.rolling_volatility_forecast(returns, [GARCH, GJR], **options)
    assert len(table) == 200
    assert table.notna().all(axis=None)
    shocked = returns.copy()
    shocked.iloc[600] = 0.15
    again = vol.rolling_volatility_forecast(shocked, [GARCH, GJR], **options)
    names = ["GARCH(1,1)", "GJR-GARCH(1,1,1)"]
    pd.testing.assert_frame_equal(table[names].iloc[:101], again[names].iloc[:101])
    assert again["GARCH(1,1)"].iloc[101] > 3 * table["GARCH(1,1)"].iloc[101]
    first = vol.fit_volatility(returns.iloc[:500]).forecast(1)["variance"].iloc[0]
    assert table["GARCH(1,1)"].iloc[0] == pytest.approx(first)


def test_forecast_evaluation_prefers_the_true_variance(simulated):
    frame = simulated.frame.iloc[-2500:]
    forecasts = pd.DataFrame(
        {
            "constant": frame["ret"].var(),
            "truth": frame["variance"],
            "too high": 2 * frame["variance"],
            "squared_residual": (frame["ret"] - simulated.truth["mu"]) ** 2,
        }
    )
    table = vol.evaluate_volatility_forecasts(forecasts, benchmark="truth")
    assert table["qlike"].idxmin() == "truth"
    assert table.loc["constant", "dm_statistic"] > 2
    assert table.loc["too high", "mz_slope"] == pytest.approx(
        table.loc["truth", "mz_slope"] / 2, rel=1e-4
    )
    assert table.loc["truth", "mz_pvalue"] > 0.01
    assert table.loc["too high", "mz_pvalue"] < 0.001


def test_qlike_accepts_zero_returns_and_rejects_bad_variances():
    h = pd.Series([1.0, 2.0])
    loss = vol.volatility_loss(h, pd.Series([0.0, 2.0]))
    np.testing.assert_allclose(loss, [0.0, np.log(2) + 1])
    with pytest.raises(DataError, match="positive"):
        vol.volatility_loss(pd.Series([0.0, 1.0]), h)


def test_input_and_specification_problems(simulated):
    returns = simulated.frame["ret"]
    with pytest.raises(DataError, match="too few"):
        vol.fit_volatility(returns.head(50))
    with pytest.raises(DataError, match="constant"):
        vol.fit_volatility(pd.Series(np.zeros(200)))
    with pytest.raises(DataError, match="missing"):
        vol.fit_volatility(returns.where(returns > 0))
    with pytest.warns(EstimationWarning, match="percent"):
        vol.fit_volatility(100 * returns.head(1000))
    with pytest.raises(SpecificationError, match="asymmetric"):
        vol.VolatilitySpec("GARCH", o=1)
    with pytest.raises(SpecificationError, match="ar_lags"):
        vol.VolatilitySpec(mean="ar")


def test_convergence_failure_is_reported(simulated, monkeypatch):
    from arch.univariate.base import ARCHModelResult

    monkeypatch.setattr(ARCHModelResult, "convergence_flag", property(lambda self: 9))
    with pytest.warns(EstimationWarning, match="did not converge"):
        result = vol.fit_volatility(simulated.frame["ret"].head(500))
    assert not result.converged
    assert any("did not converge" in note for note in result.notes)
