"""Factor models, portfolio sorts and cross-sectional pricing."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from fin_econometrics import asset_pricing as ap
from fin_econometrics.data.synthetic import factor_model_returns, stock_panel
from fin_econometrics.regression import ols
from fin_econometrics.utils import (
    DataError,
    DataHandlingWarning,
    EstimationWarning,
    SpecificationError,
)

SORT = {"returns": "ret_excess", "entity": "stock", "time": "date"}


@pytest.fixture(scope="module")
def priced():
    return factor_model_returns(480, 10, seed=1)


@pytest.fixture(scope="module")
def stocks():
    return stock_panel(300, 120, seed=1)


# Factor data -----------------------------------------------------------------------

FRENCH = """This file was created by CMPT_ME_BEME_RETS.
The 1-month TBill return is from Ibbotson.

,Mkt-RF,SMB,HML,RF
192607,    2.96,   -2.56,   -2.43,    0.22
192608,    2.64,   -1.17,  -99.99,    0.25

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
  1927,   29.47,   -2.04,   -4.54,    3.12

Copyright
"""


def test_french_file_is_parsed(tmp_path):
    path = tmp_path / "F-F_Research_Data_Factors.csv"
    path.write_text(FRENCH, encoding="latin-1")
    monthly = ap.read_french_csv(path)
    assert list(monthly) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert monthly.index[0] == pd.Timestamp("1926-07-31")
    assert monthly.loc["1926-07-31", "SMB"] == pytest.approx(-0.0256)
    assert np.isnan(monthly.loc["1926-08-31", "HML"])
    annual = ap.read_french_csv(path, block=1)
    assert annual.index[0] == pd.Timestamp("1927-12-31")
    assert annual.iloc[0, 0] == pytest.approx(0.2947)
    with pytest.raises(DataError, match="2 blocks"):
        ap.read_french_csv(path, block=2)


def test_align_returns(priced):
    returns, factors, _ = priced
    factors = factors.assign(RF=0.002)
    trading_days = returns.copy()
    trading_days.index = trading_days.index - pd.Timedelta(days=1)
    with pytest.raises(DataError, match="share no dates"):
        ap.align_returns(trading_days, factors)
    with pytest.warns(DataHandlingWarning, match="0 of the returns, 2 of the factors"):
        excess, matched = ap.align_returns(
            trading_days.iloc[2:], factors, risk_free="RF", frequency="M"
        )
    np.testing.assert_allclose(excess, returns.iloc[2:] - 0.002)
    assert list(matched) == ["MKT", "SMB", "HML"]
    with pytest.warns(DataHandlingWarning, match="percent"):
        ap.align_returns(returns * 100, factors)


# Factor models ---------------------------------------------------------------------


def test_factor_regression_recovers_betas(priced):
    returns, factors, truth = priced
    result = ap.factor_regression(returns, factors)
    assert np.abs(result.betas - truth["betas"]).max().max() < 0.12
    assert (result.alphas["pvalue"] < 0.01).sum() <= 1
    one = ols(factors.assign(y=returns["P01"]), "y ~ MKT + SMB + HML", cov_type="HAC")
    assert result.alphas.loc["P01", "t"] == pytest.approx(one.statistics["Intercept"])
    assert result.regressions["P01"].params["SMB"] == pytest.approx(one.params["SMB"])
    assert {"alpha", "beta_MKT", "r2"} <= set(result.table())


def test_factor_names_need_not_be_identifiers(priced):
    returns, factors, _ = priced
    capm = ap.factor_regression(returns["P01"], factors["MKT"].rename("Mkt-RF"))
    beta = np.cov(returns["P01"], factors["MKT"])[0, 1] / factors["MKT"].var()
    assert capm.betas.loc["P01", "Mkt-RF"] == pytest.approx(beta)


def test_factor_regression_input_checks(priced):
    returns, factors, _ = priced
    with pytest.raises(DataError, match="align_returns"):
        ap.factor_regression(returns.iloc[1:], factors)
    gaps = returns.copy()
    gaps.iloc[3, 2] = np.nan
    with pytest.warns(DataHandlingWarning, match="1 of 480"):
        result = ap.factor_regression(gaps, factors)
    assert len(result.residuals) == 479


@pytest.mark.crosscheck
def test_grs_equals_the_multivariate_regression_test(priced):
    """GRS is the exact F test of zero intercepts in a multivariate regression."""
    from statsmodels.multivariate.multivariate_ols import _MultivariateOLS

    returns, factors, _ = priced
    test = ap.grs_test(ap.factor_regression(returns, factors))
    X = np.column_stack([np.ones(len(factors)), factors])
    table = (
        _MultivariateOLS(returns.to_numpy(), X)
        .fit()
        .mv_test([("alpha", np.eye(1, X.shape[1]))])
        .results["alpha"]["stat"]
    )
    assert test.statistic == pytest.approx(table.loc["Wilks' lambda", "F Value"])
    assert test.pvalue == pytest.approx(table.loc["Wilks' lambda", "Pr > F"])


def test_grs_size_and_power():
    pvalues = []
    for seed in range(200):
        returns, factors, _ = factor_model_returns(100, 5, seed=seed)
        X = np.column_stack([np.ones(100), factors])
        # Exact test: p-values must be uniform. The regressions are done here directly
        # because only the statistic is under test.
        coefficients = np.linalg.lstsq(X, returns.to_numpy(), rcond=None)[0]
        result = ap.FactorModelResult(
            alphas=pd.DataFrame({"alpha": coefficients[0]}),
            betas=pd.DataFrame(coefficients[1:].T),
            r2=pd.Series(dtype=float),
            residuals=returns - X @ coefficients,
            factors=factors,
            regressions={},
        )
        pvalues.append(ap.grs_test(result).pvalue)
    assert stats.kstest(pvalues, "uniform").pvalue > 0.01
    returns, factors, _ = factor_model_returns(480, 10, alpha=0.004, seed=1)
    assert ap.grs_test(ap.factor_regression(returns, factors)).rejects(0.001)
    with pytest.raises(SpecificationError, match="more periods"):
        ap.grs_test(ap.factor_regression(returns.iloc[:12], factors.iloc[:12]))


# Portfolios --------------------------------------------------------------------------


def test_assignment_by_hand():
    data = pd.DataFrame({"t": [1] * 6 + [2] * 6, "x": [1, 2, 3, 4, 5, 6, 60, 50, 40, 30, 20, 10]})
    groups = ap.assign_portfolios(data, "x", by="t", quantiles=3)
    assert groups.tolist() == [1, 1, 2, 2, 3, 3, 3, 3, 2, 2, 1, 1]
    with_gap = data.assign(x=data["x"].where(data.index != 0))
    assert ap.assign_portfolios(with_gap, "x", by="t", quantiles=3).isna().tolist()[0]
    # Breakpoints from a subset: everything above its maximum goes to the top.
    subset = data.index.isin([0, 1, 2])
    mask = pd.Series(subset, data.index)
    result = ap.assign_portfolios(data, "x", by="t", quantiles=2, breakpoint_sample=mask)
    assert result[:6].tolist() == [1, 1, 2, 2, 2, 2]
    assert result[6:].isna().all()
    with pytest.warns(DataHandlingWarning, match="equal values"):
        ap.assign_portfolios(data.assign(x=1.0), "x", by="t", quantiles=3)
    with pytest.raises(SpecificationError, match="quantiles"):
        ap.assign_portfolios(data, "x", by="t", quantiles=[0.7, 0.3])


def test_portfolio_returns_by_hand():
    data = pd.DataFrame(
        {
            "t": [1, 1, 1, 1],
            "p": [1, 1, 2, 2],
            "r": [0.10, 0.00, 0.02, 0.04],
            "w": [3.0, 1.0, 1.0, 1.0],
        }
    )
    equal = ap.portfolio_returns(data, "r", "p", time="t")
    assert equal.loc[1].tolist() == pytest.approx([0.05, 0.03])
    weighted = ap.portfolio_returns(data, "r", "p", time="t", weight="w")
    assert weighted.loc[1].tolist() == pytest.approx([0.075, 0.03])
    with pytest.warns(DataHandlingWarning, match="1 of 4"):
        ap.portfolio_returns(data.assign(r=data["r"].where(data.index > 0)), "r", "p", time="t")
    with pytest.raises(DataError, match="positive"):
        ap.portfolio_returns(data.assign(w=0.0), "r", "p", time="t", weight="w")


def test_sort_finds_the_value_premium(stocks):
    result = ap.sort_portfolios(
        stocks.frame, signal="book_to_market", signal_lag=0, quantiles=5, **SORT
    )
    table = result.summary()
    assert table.loc["High-Low", "t_mean"] > 4
    # Means of standard normal quintiles are +-1.40, so the spread is 2.8 premia.
    assert table.loc["High-Low", "mean"] == pytest.approx(2.8 * 0.004, abs=0.004)
    assert (result.counts == 60).all(axis=None)


def test_lagging_uses_last_periods_signal(stocks):
    """Sorting on the return itself is spectacular without a lag and worthless with one."""
    data = stocks.frame
    cheating = ap.sort_portfolios(data, signal="ret_excess", signal_lag=0, quantiles=5, **SORT)
    honest = ap.sort_portfolios(data, signal="ret_excess", frequency="M", quantiles=5, **SORT)
    assert cheating.returns["High-Low"].mean() > 0.15
    assert abs(honest.returns["High-Low"].mean()) < 0.02
    assert len(honest.returns) == 119
    # By hand for one month: assignments come from the month before.
    months = sorted(data["date"].unique())
    before = data[data["date"] == months[9]].set_index("stock")["ret_excess"]
    now = data[data["date"] == months[10]].set_index("stock")["ret_excess"]
    top = before[before > before.quantile(0.8)].index
    assert honest.returns.loc[months[10], "P5"] == pytest.approx(now[top].mean())
    with pytest.raises(SpecificationError, match="look-ahead"):
        ap.sort_portfolios(data, signal="log_size", signal_lag=-1, **SORT)


def test_nyse_breakpoints_and_value_weights(stocks):
    options = {"signal": "log_size", "signal_lag": 0, "quantiles": 5, **SORT}
    everything = ap.sort_portfolios(stocks.frame, **options)
    nyse = ap.sort_portfolios(
        stocks.frame, breakpoint_filter="exchange == 'NYSE'", weight="market_equity", **options
    )
    # NYSE stocks are larger, so more stocks fall into the smallest NYSE quintile.
    assert nyse.counts["P1"].mean() > 1.5 * everything.counts["P1"].mean()


def test_double_sorts(stocks):
    options = {"returns": "ret_excess", "time": "date", "quantiles": (3, 3)}
    independent = ap.double_sort(stocks.frame, first="log_size", second="book_to_market", **options)
    assert independent.shape == (120, 9)
    spread = independent.xs(3, axis=1, level=1) - independent.xs(1, axis=1, level=1)
    assert (spread.mean() > 0).all()
    conditional = ap.double_sort(
        stocks.frame, first="log_size", second="book_to_market", conditional=True, **options
    )
    month = stocks.frame[stocks.frame["date"] == stocks.frame["date"].min()]
    small = month[month["log_size"] <= month["log_size"].quantile(1 / 3)]
    cheap = small[small["book_to_market"] > small["book_to_market"].quantile(2 / 3)]
    assert conditional.iloc[0][(1, 3)] == pytest.approx(cheap["ret_excess"].mean())


def test_size_value_factors(stocks):
    factors = ap.size_value_factors(
        stocks.frame,
        returns="ret_excess",
        size="market_equity",
        value="book_to_market",
        time="date",
        weight="market_equity",
        breakpoint_filter="exchange == 'NYSE'",
    )
    by_hand = factors[["SL", "SM", "SH"]].mean(axis=1) - factors[["BL", "BM", "BH"]].mean(axis=1)
    np.testing.assert_allclose(factors["SMB"], by_hand)
    assert factors["HML"].mean() > 0


# Cross-section -----------------------------------------------------------------------


@pytest.mark.crosscheck
@pytest.mark.parametrize("lags", [0, 4])
def test_fama_macbeth_matches_linearmodels(stocks, lags):
    from linearmodels.panel import FamaMacBeth

    data = stocks.frame
    ours = ap.fama_macbeth(
        data, "ret_excess ~ log_size + book_to_market", time="date", hac_lags=lags
    )
    panel = data.set_index(["stock", "date"]).assign(Intercept=1.0)
    options = {"cov_type": "kernel", "bandwidth": lags} if lags else {}
    other = FamaMacBeth(
        panel["ret_excess"], panel[["Intercept", "log_size", "book_to_market"]]
    ).fit(**options)
    np.testing.assert_allclose(ours.params, other.params)
    np.testing.assert_allclose(ours.std_errors, other.std_errors)
    assert ours.nobs == 36000
    for name, value in stocks.truth.items():
        low, high = ours.conf_int().loc[name]
        assert low < value < high


def test_fama_macbeth_reports_skipped_periods(stocks):
    data = stocks.frame.copy()
    first = data["date"].min()
    data = data[(data["date"] != first) | (data["stock"] < 4)]
    with pytest.warns(EstimationWarning, match="skipped 1 periods"):
        result = ap.fama_macbeth(data, "ret_excess ~ log_size + book_to_market", time="date")
    assert result.n_periods == 119
    with pytest.raises(DataError, match="usable periods"):
        ap.fama_macbeth(
            data[data["date"] == data["date"].max()], "ret_excess ~ log_size", time="date"
        )


@pytest.mark.crosscheck
@pytest.mark.parametrize("constant", [True, False])
def test_two_pass_matches_linearmodels(constant):
    """Same premia; the errors agree closely because the data are homoskedastic."""
    from linearmodels.asset_pricing import LinearFactorModel

    returns, factors, truth = factor_model_returns(2000, 25, seed=2)
    ours = ap.two_pass_regression(returns, factors, constant=constant)
    other = LinearFactorModel(returns, factors, risk_free=constant).fit(debiased=False)
    premia = ours.premia
    np.testing.assert_allclose(premia["premium"], other.risk_premia)
    np.testing.assert_allclose(premia["se_shanken"], other.risk_premia_se, rtol=0.06)
    assert (premia["se_shanken"] >= premia["se_uncorrected"]).all()
    z = (premia["premium"].iloc[-3:] - list(truth["premia"])) / premia["se_shanken"].iloc[-3:]
    assert z.abs().max() < 3
    assert not ours.test.rejects(0.001)
    errors = ours.pricing_errors
    np.testing.assert_allclose(errors["average_return"] - errors["predicted"], errors["error"])


def test_two_pass_detects_mispricing():
    returns, factors, _ = factor_model_returns(480, 25, alpha=0.004, seed=2)
    assert ap.two_pass_regression(returns, factors).test.rejects(0.001)
    with pytest.raises(SpecificationError, match="cannot identify"):
        ap.two_pass_regression(returns.iloc[:, :3], factors)


# Performance --------------------------------------------------------------------------


def test_performance_by_hand():
    returns = pd.Series([0.10, -0.50, 0.20, 0.05], name="fund")
    summary = ap.performance_summary(returns, periods_per_year=12).loc["fund"]
    assert summary["max_drawdown"] == pytest.approx(-0.5)
    assert summary["sharpe"] == pytest.approx(returns.mean() / returns.std() * np.sqrt(12))
    assert ap.drawdowns(pd.Series([-0.1, 0.05])).iloc[0] == pytest.approx(-0.1)
    with pytest.raises(DataError, match="percent"):
        ap.performance_summary(returns * 100)


def test_sharpe_ratio_standard_error():
    rng = np.random.default_rng(0)
    draws = 0.01 + 0.04 * rng.standard_normal((240, 400))
    summary = ap.performance_summary(pd.DataFrame(draws))
    assert summary["sharpe"].std() == pytest.approx(summary["sharpe_se"].mean(), rel=0.1)
