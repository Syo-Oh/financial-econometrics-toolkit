"""Defects found in an independent review of the data, time-series and asset-pricing code.

Every test here failed before the corresponding fix; in parametrised tests at least one case
did.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from fin_econometrics import asset_pricing as ap
from fin_econometrics import regression as rg
from fin_econometrics import time_series as ts
from fin_econometrics import volatility as vol
from fin_econometrics.data import (
    handle_missing,
    lag,
    load,
    panel_shift,
    simple_returns,
    winsorize,
)
from fin_econometrics.data.synthetic import linear_data
from fin_econometrics.descriptive import distribution_analysis
from fin_econometrics.reporting import ResearchTable, table_from_frame
from fin_econometrics.utils import (
    DataError,
    DataHandlingWarning,
    EstimationWarning,
    SpecificationError,
)

ID = {"entity": "stock", "time": "month"}


@pytest.fixture(scope="module")
def stocks():
    """60 stocks over 48 months; returns rise with last month's signal."""
    rng = np.random.default_rng(3)
    months = pd.period_range("2005-01", periods=48, freq="M")
    signal = rng.normal(size=(48, 60))
    returns = rng.normal(scale=0.05, size=(48, 60))
    returns[1:] += 0.01 * signal[:-1]
    return pd.DataFrame(
        {
            "stock": np.tile(np.arange(60), 48),
            "month": months.repeat(60),
            "signal": signal.ravel(),
            "ret": returns.ravel(),
            "size": np.exp(rng.normal(size=48 * 60)),
        }
    )


def sort(data, **options):
    return ap.sort_portfolios(data, returns="ret", signal="signal", quantiles=5, **ID, **options)


# --- dates -------------------------------------------------------------------------------


def test_numeric_dates_need_a_format(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("date,x\n20240131,1\n20240229,2\n", encoding="utf-8")
    with pytest.raises(DataError, match="date_format"):
        load(path, date_columns=["date"])
    data = load(path, date_columns=["date"], date_format="%Y%m%d").frame
    assert data["date"].tolist() == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]
    path.write_text("date,x\n20240131,1\n,2\n", encoding="utf-8")
    data = load(path, date_columns=["date"], date_format="%Y%m%d").frame
    assert data["date"].isna().tolist() == [False, True]


@pytest.mark.parametrize(
    "encode",
    [
        lambda m: m.dt.year * 100 + m.dt.month,
        lambda m: (m.dt.year * 100 + m.dt.month).astype(float),
        lambda m: m.dt.to_timestamp(how="end").dt.normalize(),
        lambda m: m.astype(object),
    ],
    ids=["yyyymm", "yyyymm as float", "month end", "period objects"],
)
def test_lags_do_not_depend_on_how_months_are_written(stocks, encode):
    expected = panel_shift(stocks, "signal", **ID)
    pd.testing.assert_frame_equal(
        panel_shift(stocks.assign(month=encode(stocks["month"])), "signal", **ID), expected
    )


def test_calendar_codes_and_gaps(stocks):
    days = stocks["month"].dt.to_timestamp()
    codes = (days.dt.year * 10000 + days.dt.month * 100 + days.dt.day).rename("month")
    expected = sort(stocks).returns
    coded = sort(stocks.assign(month=codes)).returns
    np.testing.assert_allclose(coded, expected)
    assert len(coded) == 47

    assert panel_shift(stocks.head(0), "signal", **ID).empty

    gap = stocks[stocks["month"].dt.year != 2006]
    january = panel_shift(gap, "signal", **ID)[gap["month"] == pd.Period("2007-01", "M")]
    assert january["L1_signal"].isna().all()
    with pytest.warns(DataHandlingWarning, match="2007-01"):
        sort(gap)


@pytest.mark.parametrize("layout", ["%YM%m", "%m/%d/%Y"])
def test_text_dates_are_refused(stocks, layout):
    text = stocks.assign(month=stocks["month"].dt.to_timestamp().dt.strftime(layout))
    calls = [
        lambda: panel_shift(text, "signal", **ID),
        lambda: sort(text),
        lambda: ap.portfolio_returns(text, "ret", "stock", time="month"),
        lambda: ap.fama_macbeth(text, "ret ~ signal", time="month"),
        lambda: ap.align_returns(
            text.groupby("month")["ret"].mean(), text.groupby("month")[["size"]].mean()
        ),
    ]
    for call in calls:
        with pytest.raises(DataError, match="text"):
            call()


def test_series_methods_refuse_dates_out_of_order():
    dates = pd.date_range("2000-01-03", periods=400, freq="B")
    x = pd.Series(np.random.default_rng(0).normal(scale=0.01, size=400), dates, name="x")
    backwards = x[::-1]
    calls = [
        lambda s: ts.adf(s),
        lambda s: ts.kpss(s),
        lambda s: ts.correlogram(s),
        lambda s: ts.fit_arima(s, (1, 0, 0)),
        lambda s: ts.rolling_arima_forecast(s, (1, 0, 0), initial=300, refit_every=50),
        lambda s: vol.fit_volatility(s),
        lambda s: vol.rolling_volatility_forecast(s, [vol.VolatilitySpec()], initial=300),
        lambda s: rg.ols(s.to_frame(), "x ~ 1", cov_type="HAC"),
        lambda s: simple_returns(np.exp(s)),
        lambda s: lag(s),
    ]
    years = pd.Series(x.to_numpy(), range(2020, 1620, -1), name="x").iloc[:200]
    for call in calls[:4]:
        with pytest.raises(DataError, match="order"):
            call(years)
    for call in calls:
        with pytest.raises((DataError, SpecificationError), match="order"):
            call(backwards)
        with pytest.raises((DataError, SpecificationError), match="order"):
            call(backwards.set_axis(backwards.index.to_period("D")))
    text = backwards.set_axis(backwards.index.strftime("%m/%d/%Y"))
    with pytest.raises(DataError, match="to_datetime"):
        ts.adf(text)
    # Row numbers left over from sorting a table by date carry no information on order.
    shuffled = x.reset_index().sample(frac=1, random_state=0).sort_values("index")["x"]
    assert ts.adf(shuffled).statistic == pytest.approx(ts.adf(x).statistic)


def test_diebold_mariano_matches_dates():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2020", periods=200, freq="D")
    base = pd.Series(rng.chisquare(1, size=200), dates)
    worse = base + 0.1 + 0.1 * rng.normal(size=200)
    assert ts.diebold_mariano(worse, base).rejects()
    with pytest.raises(DataError, match="index"):
        ts.diebold_mariano(worse, base[::-1])


# --- missing values and outliers ---------------------------------------------------------


def test_filling_by_group_keeps_rows_without_a_group():
    data = pd.DataFrame({"f": ["a", None, "a", None], "x": [1.0, 5, np.nan, 3]})
    for method in ("ffill", "interpolate", "mean"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DataHandlingWarning)
            filled = handle_missing(data, method, by="f", columns=["x"])
        assert filled["x"].tolist()[1::2] == [5, 3]


def test_filling_reports_what_was_filled():
    data = pd.DataFrame({"x": [1.0, np.nan, 3.0], "s": ["u", None, None]})
    with pytest.warns(DataHandlingWarning, match="filled 1 of 3"):
        handle_missing(data, "mean")
    integers = pd.DataFrame({"x": pd.array([1, None, 4], dtype="Int64")})
    with pytest.warns(DataHandlingWarning, match="filled 1 of 1"):
        assert handle_missing(integers, "mean")["x"].tolist() == [1, 2.5, 4]
    many = pd.Series(range(100), dtype="Int64", name="x")
    assert winsorize(many, 0.05, 0.95).max() == pytest.approx(94.05)
    assert winsorize(many.to_frame(), 0.05, 0.95)["x"].max() == pytest.approx(94.05)


# --- results that must not depend on units -----------------------------------------------


@pytest.mark.parametrize("unit", [1e-4, 1.0, 1e4])
def test_student_t_fit_does_not_depend_on_units(unit):
    draws = pd.Series(np.random.default_rng(0).standard_t(5, size=4000), name="x")
    table = distribution_analysis(draws * unit)
    assert table["t_df"] == pytest.approx(5, abs=0.8)
    assert table["t_scale"] / unit == pytest.approx(1, abs=0.06)


@pytest.mark.parametrize("unit", [1e-6, 1e-4, 1e4])
def test_arima_does_not_depend_on_units(unit):
    rng = np.random.default_rng(2)
    shocks, y = rng.normal(size=400), np.zeros(400)
    for t in range(1, 400):
        y[t] = 0.6 * y[t - 1] + shocks[t]
    data = pd.DataFrame({"y": y + 0.5, "x": rng.normal(size=400)})
    data["y"] += 2 * data["x"]
    level = data["y"].cumsum()
    for series, order, trend in ((data["y"], (1, 0, 0), None), (level, (1, 1, 0), "t")):
        base = ts.fit_arima(series, order, trend=trend, exog=data[["x"]])
        other = ts.fit_arima(series * unit, order, trend=trend, exog=data[["x"]] * 1e5)
        assert other.converged
        factor = pd.Series(1.0, base.params.index)
        factor[factor.index.str.fullmatch("const|drift|x1")] = unit
        factor["x"], factor["sigma2"] = unit / 1e5, unit**2
        np.testing.assert_allclose(other.params / factor, base.params, rtol=1e-4)
        np.testing.assert_allclose(other.std_errors / factor, base.std_errors, rtol=1e-3)
        n = 400 - order[1]
        assert other.fit_stats["loglik"] == pytest.approx(
            base.fit_stats["loglik"] - n * np.log(unit), abs=1e-3
        )
        future = pd.DataFrame({"x": [0.1, 0.2, 0.3]})
        np.testing.assert_allclose(
            other.forecast(3, exog=future * 1e5) / unit,
            base.forecast(3, exog=future),
            rtol=1e-3,
        )
        np.testing.assert_allclose(other.residuals / unit, base.residuals, atol=1e-3)


def test_arima_selection_reports_excluded_models(monkeypatch):
    from dataclasses import replace

    from fin_econometrics.time_series import arima

    original = arima.fit_arima

    def failing(series, order, **options):
        result = original(series, order, **options)
        return replace(result, converged=order != (1, 0, 1))

    monkeypatch.setattr(arima, "fit_arima", failing)
    y = pd.Series(np.random.default_rng(0).normal(size=200))
    with pytest.warns(EstimationWarning, match=r"1 of 4 .*\(1, 0, 1\)"):
        ts.select_arima(y, d=0, max_p=1, max_q=1)


def test_cross_sections_and_breaks_do_not_depend_on_units(stocks):
    base = ap.fama_macbeth(stocks, "ret ~ signal + size", time="month")
    won = ap.fama_macbeth(
        stocks.assign(size=stocks["size"] * 1e15), "ret ~ signal + size", time="month"
    )
    np.testing.assert_allclose(won.statistics, base.statistics, rtol=1e-6)
    # A variable that is the same for all stocks cannot explain a cross-section.
    macro = stocks.assign(macro=stocks["month"].dt.month)
    with pytest.raises(DataError, match="collinear"):
        ap.fama_macbeth(macro, "ret ~ signal + macro", time="month")

    frame = linear_data(300, seed=2).frame
    large = frame.assign(x1=frame["x1"] * 1e9 + 1e10)
    small = ts.chow_test(frame.assign(x1=frame["x1"] + 10), "y ~ x1", 150)
    assert ts.chow_test(large, "y ~ x1", 150).statistic == pytest.approx(small.statistic, rel=1e-4)
    crisis = frame.assign(crisis=(frame.index > 250).astype(float))
    with pytest.raises(SpecificationError, match="collinear"):
        ts.sup_wald_test(crisis, "y ~ x1 + crisis")


# --- portfolios --------------------------------------------------------------------------


def test_alphas_for_any_column_labels(stocks):
    assigned = stocks.assign(
        p=ap.assign_portfolios(stocks, "signal", by="month", quantiles=3).astype(int),
        q=ap.assign_portfolios(stocks, "size", by="month", quantiles=2).astype(int),
    )
    one = ap.portfolio_returns(assigned, "ret", "p", time="month")
    factor = pd.DataFrame({"mkt": np.random.default_rng(0).normal(size=48)}, one.index)
    table = ap.average_returns(one, factor)
    assert table["alpha"].notna().all()
    assert table.index.tolist() == [1, 2, 3]
    named = ap.average_returns(one.rename(columns=lambda c: f"P{c}"), factor)
    np.testing.assert_allclose(table["alpha"], named["alpha"])

    two = ap.double_sort(
        stocks, returns="ret", first="signal", second="size", time="month", quantiles=(3, 2)
    )
    result = ap.average_returns(two, factor)
    assert result.index.names == ["signal", "size"]
    assert result.loc[(3, 1), "mean"] == pytest.approx(two[3, 1].mean())
    assert result["alpha"].notna().all()


def test_breakpoint_filter_has_no_look_ahead_and_ignores_missing(stocks):
    prices = np.exp(np.random.default_rng(5).normal(size=len(stocks)))
    data = stocks.assign(price=prices)
    result = sort(data, breakpoint_filter="price > 1")
    lagged = data.assign(big=(data["price"] > 1).astype(float))
    lagged["big"] = panel_shift(lagged, "big", **ID)["L1_big"] == 1
    lagged["old"] = panel_shift(lagged, "signal", **ID)["L1_signal"]
    expected = ap.assign_portfolios(
        lagged[lagged["old"].notna()], "old", by="month", quantiles=5,
        breakpoint_sample=lagged["big"][lagged["old"].notna()],
    )  # fmt: skip
    np.testing.assert_array_equal(result.assignments.to_numpy(), expected.to_numpy())

    flag = pd.Series(np.where(prices > 1, True, None), stocks.index, dtype=object)
    clean = sort(stocks.assign(flag=prices > 1), breakpoint_filter="flag").returns
    for column in (flag, flag.astype("boolean")):
        variant = sort(stocks.assign(flag=column), breakpoint_filter="flag").returns
        pd.testing.assert_frame_equal(variant, clean)


def test_counts_cover_the_stocks_that_are_used(stocks):
    data = stocks.copy()
    data.loc[np.random.default_rng(0).random(len(data)) < 0.4, "size"] = np.nan
    with pytest.warns(DataHandlingWarning):
        result = sort(data, weight="size")
    used = data["size"].notna().groupby(data["month"]).sum().shift(1).iloc[1:]
    np.testing.assert_array_equal(result.counts.sum(axis=1), used)


def test_stocks_that_disappear_are_reported(stocks):
    gone = stocks[(stocks["stock"] != 7) | (stocks["month"] < pd.Period("2006-01", "M"))]
    with pytest.warns(DataHandlingWarning, match=r"1 .*no row"):
        sort(gone)


def test_numpy_integers_are_quantiles(stocks):
    a = ap.assign_portfolios(stocks, "signal", by="month", quantiles=np.int64(5))
    pd.testing.assert_series_equal(
        a, ap.assign_portfolios(stocks, "signal", by="month", quantiles=5)
    )


def test_percent_factors_are_noticed_for_volatile_stocks():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2000-01-31", periods=200, freq="ME")
    returns = pd.DataFrame(rng.normal(0.01, 0.2, size=(200, 5)), dates, list("abcde"))
    factors = pd.DataFrame(
        {
            "mkt": rng.normal(0.6, 4.5, size=200),
            "smb": rng.normal(0.2, 3.0, size=200),
            "rf": rng.normal(0.3, 0.02, size=200),
        },
        dates,
    )
    with pytest.warns(DataHandlingWarning, match="percent"):
        ap.align_returns(returns, factors, risk_free="rf")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ap.align_returns(returns, factors / 100, risk_free="rf")


def test_french_firm_counts_are_not_percentages(tmp_path):
    path = tmp_path / "french.csv"
    path.write_text(
        "Created from CRSP\n\n  Average Value Weighted Returns -- Monthly\n,Lo,Hi\n"
        "200001, 1.50, 2.00\n200002, 0.50,-99.99\n\n  Number of Firms in Portfolios\n,Lo,Hi\n"
        "200001, 113, 98\n200002, 112, 97\n",
        encoding="latin-1",
    )
    assert ap.read_french_csv(path).iloc[0, 0] == pytest.approx(0.015)
    assert ap.read_french_csv(path, block=1).iloc[0, 0] == 113
    assert ap.read_french_csv(path, percent=False).iloc[0, 0] == pytest.approx(1.5)


# --- other models and tables -------------------------------------------------------------


def test_volatility_scale_and_var_labels():
    rng = np.random.default_rng(0)
    percent = pd.Series(rng.normal(size=600))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vol.fit_volatility(percent, vol.VolatilitySpec("ARCH", p=1), scale=1)
    assert not any("scale=1" in str(w.message) for w in caught)
    with pytest.warns(EstimationWarning, match="scale=1"):
        vol.fit_volatility(percent)

    system = pd.DataFrame(rng.normal(size=(300, 2)))
    named = ts.granger_causality(ts.fit_var(system.set_axis(["a", "b"], axis=1), lags=1), "a", "b")
    result = ts.granger_causality(ts.fit_var(system, lags=1), 0, 1)
    assert result.statistic == pytest.approx(named.statistic)


def test_tables_show_years_and_codes_as_they_are(tmp_path):
    frame = pd.DataFrame({"year": [2015], "code": [600000], "x": [1234.5]}, index=["[0, 1)"])
    table = table_from_frame(frame, decimals=0)
    assert table.to_frame().iloc[0].tolist()[:2] == ["2015", "600000"]
    assert table_from_frame(frame, group_integers=True).to_frame().iloc[0, 1] == "600,000"
    assert r"{[}0, 1) &" in table.to_latex()
    sheet = load_workbook(table.save(tmp_path / "t.xlsx")).active
    formats = [cell.number_format for cell in sheet[2]]
    assert formats[1:] == ["0", "0", "#,##0"]
    counts = ResearchTable(("", "n"), ((("N", 12345),),))
    assert "12,345" in counts.to_text()
