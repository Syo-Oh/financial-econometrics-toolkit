"""Financial event studies and regression discontinuity designs."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from fin_econometrics import causal as cs
from fin_econometrics.data.synthetic import event_study_returns, rdd_data
from fin_econometrics.utils import (
    DataError,
    DataHandlingWarning,
    MissingDependencyError,
    SpecificationError,
)


@pytest.fixture(scope="module")
def market_data():
    return event_study_returns(60, 450, abnormal_return=0.02, seed=1)


@pytest.fixture(scope="module")
def result(market_data):
    returns, market, events, _ = market_data
    return cs.abnormal_returns(returns, events, market=market)


@pytest.mark.crosscheck
def test_market_model_by_hand(market_data, result):
    """One event against statsmodels, including the forecast-error variance."""
    returns, market, events, _ = market_data
    firm, date = events.loc[7, "firm"], events.loc[7, "date"]
    row = returns.index.get_loc(date)
    X = sm.add_constant(market.to_numpy())
    fit = sm.OLS(returns[firm].iloc[row - 250 : row - 20].to_numpy(), X[row - 250 : row - 20]).fit()
    prediction = fit.get_prediction(X[row - 10 : row + 11])
    expected = returns[firm].iloc[row - 10 : row + 11].to_numpy() - prediction.predicted_mean
    np.testing.assert_allclose(result.abnormal.loc[7], expected, atol=1e-12)
    np.testing.assert_allclose(np.diag(result._forecast_cov[7]), prediction.se_obs**2)
    one_day = result.standardized_car((0, 0))
    assert one_day[7] == pytest.approx(expected[10] / prediction.se_obs[10])
    assert result.parameters.loc[7, "n_estimation"] == 230


def test_effect_is_found_on_the_event_day_only(result):
    average = result.average()
    assert average.loc[0, "lower"] < 0.02 < average.loc[0, "upper"]
    assert average.drop(index=0)["coef"].abs().max() < 0.008
    cumulative = result.average(cumulative=True)
    assert cumulative.loc[10, "coef"] == pytest.approx(result.car((-10, 10)).mean())
    for method in ("cross_section", "patell", "bmp", "kolari_pynnonen", "rank"):
        assert result.test((0, 0), method).rejects(0.001), method
        assert not result.test((-10, -6), method).rejects(0.01), method


def test_statistics_by_hand(result):
    scar = result.standardized_car((-1, 1))
    bmp = result.test((-1, 1), "bmp")
    expected = stats.ttest_1samp(scar, 0)
    assert bmp.statistic == pytest.approx(expected.statistic)
    assert bmp.pvalue == pytest.approx(expected.pvalue)
    car = result.car((-1, 1))
    assert result.test((-1, 1), "cross_section").statistic == pytest.approx(
        stats.ttest_1samp(car, 0).statistic
    )
    patell = result.test((-1, 1), "patell").statistic
    assert patell == pytest.approx(scar.sum() / np.sqrt(60 * 228 / 226))


def test_models_agree_on_simulated_data(market_data):
    returns, market, events, _ = market_data
    factors = pd.DataFrame({"MKT": market, "noise": np.sin(np.arange(len(market)))})
    for options in (
        {"model": "mean"},
        {"model": "market_adjusted", "market": market},
        {"model": "factor", "factors": factors},
    ):
        other = cs.abnormal_returns(returns, events, **options)
        assert other.average().loc[0, "coef"] == pytest.approx(0.02, abs=0.008)
        assert other.test((0, 0), "bmp").rejects(0.01)
    # Subtracting a constant risk-free rate everywhere changes nothing but the intercept.
    rf = pd.Series(0.0001, index=returns.index)
    base = cs.abnormal_returns(returns, events, market=market)
    excess = cs.abnormal_returns(returns, events, market=market, risk_free=rf)
    np.testing.assert_allclose(base.abnormal, excess.abnormal, atol=1e-12)


def test_exclusions_and_moves_are_reported(market_data):
    returns, market, events, _ = market_data
    returns = returns.copy()
    returns.loc[events.loc[0, "date"], "firm000"] = np.nan
    extra = pd.DataFrame(
        {
            "firm": ["unknown", "firm001", "firm002"],
            "date": [events.loc[0, "date"], returns.index[5], returns.index[300]],
        }
    )
    saturday = returns.index[300] + pd.offsets.Week(weekday=5)
    extra.loc[2, "date"] = saturday
    with pytest.warns(DataHandlingWarning) as record:
        result = cs.abnormal_returns(returns, pd.concat([events, extra]), market=market)
    text = " ".join(str(w.message) for w in record)
    assert "3 of 63 events excluded" in text
    assert "1 events on non-trading days" in text
    assert set(result.excluded["reason"]) == {
        "missing returns in the event window",
        "no returns for this firm",
        "windows extend beyond the sample",
    }
    assert result.events["day0"].iloc[-1] == saturday + pd.Timedelta(days=2)


def _rejection_rate(method, *, volatility=1.0, common_date=False, correlated=0.0, repetitions=300):
    """Share of 5% rejections when the event has no effect on mean returns."""
    rejected = 0
    n_firms, n_days = 30, 180
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    for seed in range(repetitions):
        rng = np.random.default_rng(seed)
        market = 0.01 * rng.standard_normal(n_days)
        shared = rng.standard_normal((n_days, 1)) * np.sqrt(correlated)
        noise = shared + np.sqrt(1 - correlated) * rng.standard_normal((n_days, n_firms))
        rows = np.full(n_firms, 150) if common_date else rng.integers(140, 170, n_firms)
        noise[rows, np.arange(n_firms)] *= volatility
        returns = pd.DataFrame(market[:, None] + 0.02 * noise, dates).add_prefix("f")
        events = pd.DataFrame({"firm": returns.columns, "date": dates[rows]})
        result = cs.abnormal_returns(
            returns,
            events,
            market=pd.Series(market, dates),
            event_window=(-1, 1),
            estimation_window=(-130, -11),
        )
        rejected += result.test((0, 0), method).rejects(0.05)
    return rejected / repetitions


@pytest.mark.parametrize(
    ("method", "options", "low", "high"),
    [
        ("bmp", {"volatility": 2.0}, 0.02, 0.09),
        ("patell", {"volatility": 2.0}, 0.2, 1.0),
        ("rank", {}, 0.02, 0.09),
        ("kolari_pynnonen", {"common_date": True, "correlated": 0.2}, 0.02, 0.09),
        ("bmp", {"common_date": True, "correlated": 0.2}, 0.2, 1.0),
    ],
)
def test_size_under_the_conditions_each_test_is_made_for(method, options, low, high):
    assert low < _rejection_rate(method, **options) < high


def test_event_study_validation(market_data):
    returns, market, events, _ = market_data
    with pytest.raises(SpecificationError, match="needs the market"):
        cs.abnormal_returns(returns, events)
    with pytest.raises(SpecificationError, match="before the event window"):
        cs.abnormal_returns(returns, events, market=market, estimation_window=(-100, -5))
    with pytest.raises(DataError, match="missing on"):
        cs.abnormal_returns(returns, events, market=market.iloc[:-1])
    with pytest.raises(DataError, match="no usable events"):
        cs.abnormal_returns(returns, events.assign(firm="x"), market=market)


@pytest.fixture(scope="module")
def sharp():
    return rdd_data(4000, effect=0.4, seed=2).frame


@pytest.mark.crosscheck
def test_sharp_rdd_equals_kernel_weighted_regression(sharp):
    result = cs.rdd(sharp, "y", "score")
    assert result.lower < 0.4 < result.upper
    h = result.bandwidth[0]
    near = sharp[sharp["score"].abs() < h]
    right = (near["score"] >= 0).astype(float)
    X = np.column_stack([np.ones(len(near)), right, near["score"], right * near["score"]])
    fit = sm.WLS(near["y"], X, weights=1 - near["score"].abs() / h).fit()
    assert result.estimate == pytest.approx(fit.params.iloc[1])
    assert result.n_effective == (int((right == 0).sum()), int(right.sum()))


def test_fuzzy_rdd_is_the_ratio_of_jumps():
    frame = rdd_data(6000, effect=0.6, compliance=0.7, seed=3).frame
    fuzzy = cs.rdd(frame, "y", "score", treatment="treated")
    assert fuzzy.design == "fuzzy"
    assert fuzzy.lower < 0.6 < fuzzy.upper
    h = fuzzy.bandwidth
    numerator = cs.rdd(frame, "y", "score", bandwidth=h).estimate
    denominator = cs.rdd(frame, "treated", "score", bandwidth=h).estimate
    assert fuzzy.estimate == pytest.approx(numerator / denominator)
    assert denominator == pytest.approx(0.7, abs=0.1)


def test_rdd_robustness_tools(sharp):
    table = cs.rdd_bandwidth_sensitivity(sharp, "y", "score")
    assert ((table["lower"] < 0.4) & (table["upper"] > 0.4)).all()
    assert table["n_left"].is_monotonic_increasing
    baseline = cs.rdd(sharp, "y", "score").to_series()
    np.testing.assert_allclose(table.loc[1.0].astype(float), baseline.astype(float))
    placebo = cs.rdd_placebo_cutoffs(sharp, "y", "score", cutoffs=[-0.5, 0.5])
    assert (placebo["pvalue"] > 0.01).all()
    donut = cs.rdd_donut(sharp, "y", "score", radii=[0.0, 0.02])
    assert donut["coef"].between(0.25, 0.55).all()
    balance = cs.rdd_covariate_balance(sharp, ["covariate"], "score")
    assert balance.loc["covariate", "pvalue"] > 0.01


def test_density_test_detects_bunching(sharp):
    assert not cs.rdd_density_test(sharp, "score").rejects(0.01)
    rng = np.random.default_rng(0)
    just_below = sharp["score"].between(-0.1, 0)
    moved = sharp.assign(
        score=np.where(
            just_below & (rng.uniform(size=len(sharp)) < 0.6), -sharp["score"], sharp["score"]
        )
    )
    assert cs.rdd_density_test(moved, "score").rejects(0.001)


def test_rdd_validation(sharp, monkeypatch):
    with pytest.warns(DataHandlingWarning, match="5 of 4000"):
        cs.rdd(sharp.assign(y=sharp["y"].where(sharp.index >= 5)), "y", "score")
    with pytest.raises(DataError, match="too few observations"):
        cs.rdd(sharp, "y", "score", cutoff=2.0)
    with pytest.raises(SpecificationError, match="order"):
        cs.rdd(sharp, "y", "score", order=5)
    import sys

    monkeypatch.setitem(sys.modules, "rdrobust", None)
    with pytest.raises(MissingDependencyError, match="uv sync --extra rdd"):
        cs.rdd(sharp, "y", "score")
