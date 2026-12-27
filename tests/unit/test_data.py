"""Data layer: loading, provenance, validation and transformations."""

import json

import numpy as np
import pandas as pd
import pytest

from fin_econometrics import data as fd
from fin_econometrics.utils import DataError, DataHandlingWarning


@pytest.fixture
def prices():
    index = pd.bdate_range("2024-01-01", periods=5, name="date")
    return pd.Series([100.0, 110.0, 99.0, 99.0, 108.9], index=index, name="price")


# --- loading and provenance -------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".csv", ".xlsx", ".parquet", ".json"])
def test_load_round_trip_for_every_format(tmp_path, suffix):
    frame = pd.DataFrame({"date": ["2024-01-31", "2024-02-29"], "x": [1.5, 2.5]})
    path = tmp_path / f"sample{suffix}"
    writer = {
        ".csv": lambda: frame.to_csv(path, index=False),
        ".xlsx": lambda: frame.to_excel(path, index=False),
        ".parquet": lambda: frame.to_parquet(path),
        ".json": lambda: frame.to_json(path),
    }
    writer[suffix]()
    loaded = fd.load(path, date_columns=["date"], index="date")
    assert loaded.frame.index.tolist() == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]
    assert loaded.frame["x"].tolist() == [1.5, 2.5]
    assert len(loaded.provenance.sha256) == 64


def test_load_rejects_bad_dates_and_unknown_formats(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("date,x\n2024-01-01,1\nnot a date,2\n", encoding="utf-8")
    with pytest.raises(DataError, match="cannot parse dates"):
        fd.load(path, date_columns=["date"])
    with pytest.raises(DataError, match="file not found"):
        fd.load(tmp_path / "absent.csv")
    other = tmp_path / "x.dta"
    other.write_text("")
    with pytest.raises(DataError, match="unsupported file type"):
        fd.load(other)


def test_load_keeps_leading_zeros_when_asked(tmp_path):
    path = tmp_path / "codes.csv"
    path.write_text("stkcd,x\n000001,1\n", encoding="utf-8")
    assert fd.load(path, dtype={"stkcd": str}).frame["stkcd"][0] == "000001"


def test_dataset_records_steps_and_never_mutates_the_source():
    original = pd.DataFrame({"x": [1.0, 2.0, 100.0]})
    dataset = fd.Dataset.from_frame(original)

    def damage(frame, value):
        frame["x"] = value
        return frame.iloc[:2]

    changed = dataset.apply(damage, value=0.0)
    assert original["x"].tolist() == [1.0, 2.0, 100.0]
    assert dataset.frame["x"].tolist() == [1.0, 2.0, 100.0]
    assert changed.frame["x"].tolist() == [0.0, 0.0]
    step = changed.history().iloc[0]
    assert (step["operation"], step["rows_before"], step["rows_after"]) == ("damage", 3, 2)
    assert step["parameters"] == {"value": 0.0}


def test_datastore_protects_raw_data_and_detects_tampering(tmp_path):
    store = fd.DataStore(tmp_path)
    dataset = fd.Dataset.from_frame(pd.DataFrame({"x": [1.0, 2.0]})).apply(fd.first_difference)
    with pytest.raises(DataError, match="read-only"):
        store.save(dataset, "raw", "sample")
    path = store.save(dataset, "processed", "sample")
    with pytest.raises(DataError, match="overwrite=True"):
        store.save(dataset, "processed", "sample")
    again = store.load("processed", "sample")
    pd.testing.assert_frame_equal(again.frame, dataset.frame)
    assert again.steps[0].operation == "first_difference"
    assert json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))["steps"]
    pd.DataFrame({"x": [9.0]}).to_parquet(path)
    with pytest.raises(DataError, match="checksum mismatch"):
        store.load("processed", "sample")


# --- validation ---------------------------------------------------------------------------


def test_validate_finds_each_planted_problem():
    frame = pd.DataFrame(
        {
            "firm": [1, 1, 2, 2, 3],
            "year": [2001, 2001, 2001, 2003, 2001],
            "x": [1.0, np.nan, np.inf, 2.0, 3.0],
            "c": 1.0,
            "s": ["a", "b", "c", "d", "e"],
        }
    )
    report = fd.validate(
        frame, required=["x", "absent"], dtypes={"s": "numeric"}, entity="firm", time="year"
    )
    found = set(report.to_frame()["check"])
    assert {"columns", "missing", "dtype", "duplicates", "infinite", "constant", "panel"} <= found
    assert not report.ok
    with pytest.raises(DataError, match="infinite"):
        report.raise_if_errors()


def test_validate_clean_data_has_no_findings():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    report = fd.validate(frame)
    assert report.ok
    assert report.issues == ()


def test_time_index_checks_order_duplicates_and_gaps():
    index = pd.bdate_range("2024-01-01", periods=6)
    checks = fd.check_time_index(pd.Series(range(5), index=index.delete(2)), frequency="B")
    assert [(issue.check, issue.count) for issue in checks] == [("continuity", 1)]
    messy = pd.Series(range(3), index=index[[1, 0, 0]])
    messages = " ".join(issue.message for issue in fd.check_time_index(messy))
    assert "repeated" in messages
    assert "increasing order" in messages
    assert fd.check_time_index(pd.Series([1, 2]))[0].severity == "error"


def test_panel_structure_counts_gaps_and_singletons():
    frame = pd.DataFrame({"i": [1, 1, 1, 2, 2, 3], "t": [1, 2, 3, 1, 3, 2]})
    structure = fd.panel_structure(frame, "i", "t")
    assert (structure.n_gaps, structure.n_singletons, structure.balanced) == (1, 1, False)
    balanced = pd.DataFrame({"i": [1, 1, 2, 2], "t": [1, 2, 1, 2]})
    assert fd.panel_structure(balanced, "i", "t").balanced


@pytest.mark.parametrize("method", ["iqr", "zscore", "mad"])
def test_outliers_flag_only_the_planted_value(method):
    values = np.append(np.linspace(-1, 1, 99), 50.0)
    flags = fd.detect_outliers(pd.DataFrame({"x": values}), method=method)["x"]
    assert flags.sum() == 1
    assert flags.iloc[-1]


def test_missing_summary_longest_run():
    summary = fd.missing_summary(pd.DataFrame({"x": [1, np.nan, np.nan, 4, np.nan]}))
    assert summary.loc["x", "n_missing"] == 3
    assert summary.loc["x", "longest_run"] == 2


# --- transformations ----------------------------------------------------------------------


def test_returns_by_hand(prices):
    simple = fd.simple_returns(prices)
    np.testing.assert_allclose(simple.dropna(), [0.10, -0.10, 0.0, 0.10])
    np.testing.assert_allclose(fd.log_returns(prices).dropna(), np.log1p(simple.dropna()))
    assert fd.cumulative_returns(simple).iloc[-1] == pytest.approx(108.9 / 100 - 1)
    log_based = fd.cumulative_returns(fd.log_returns(prices), kind="log")
    assert log_based.iloc[-1] == pytest.approx(108.9 / 100 - 1)


def test_missing_price_is_not_filled(prices):
    prices.iloc[2] = np.nan
    assert fd.simple_returns(prices).isna().tolist() == [True, False, True, True, False]
    with pytest.raises(DataError, match="missing returns inside"):
        fd.cumulative_returns(fd.simple_returns(prices))


def test_non_positive_prices_are_rejected(prices):
    prices.iloc[1] = 0.0
    with pytest.raises(DataError, match="must be positive"):
        fd.log_returns(prices)


def test_excess_returns_requires_full_coverage(prices):
    returns = fd.simple_returns(prices)
    risk_free = pd.Series(0.01, index=prices.index)
    np.testing.assert_allclose(fd.excess_returns(returns, risk_free), returns - 0.01)
    with pytest.raises(DataError, match="risk-free series has no value"):
        fd.excess_returns(returns, risk_free.iloc[1:])


def test_annualization():
    monthly = pd.Series([0.01] * 24)
    assert fd.annualize_return(monthly, 12) == pytest.approx(1.01**12 - 1)
    assert fd.annualize_return(monthly, 12, method="arithmetic") == pytest.approx(0.12)
    series = pd.Series([0.01, -0.01, 0.02])
    assert fd.annualize_volatility(series, 4) == pytest.approx(series.std() * 2)
    rolled = fd.rolling_std(series, 2, periods_per_year=4)
    np.testing.assert_allclose(rolled.dropna(), series.rolling(2).std().dropna() * 2)


def test_percentage_change_with_negative_base():
    change = fd.percentage_change(pd.Series([-10.0, 10.0, 0.0, 5.0]))
    np.testing.assert_allclose(change[1:3], [200.0, -100.0])
    assert np.isnan(change[3])


def test_panel_shift_respects_calendar_gaps_and_row_order():
    frame = pd.DataFrame(
        {"firm": [1, 1, 1, 2], "year": [2014, 2016, 2017, 2017], "x": [1.0, 2.0, 3.0, 9.0]}
    ).sample(frac=1, random_state=3)
    lagged = fd.panel_shift(frame, "x", entity="firm", time="year")["L1_x"].sort_index()
    assert np.isnan(lagged[1]), "2015 is absent, so the 2016 lag must be missing"
    assert lagged[2] == 2.0
    assert np.isnan(lagged[3]), "a lag must never cross firms"
    lead = fd.panel_shift(frame, "x", entity="firm", time="year", periods=-1)["F1_x"]
    assert lead.sort_index()[1] == 3.0


def test_panel_shift_with_dates_and_duplicates():
    dates = pd.to_datetime(["2020-03-31", "2020-06-30", "2020-12-31"])
    frame = pd.DataFrame({"firm": "a", "date": dates, "x": [1.0, 2.0, 3.0]})
    quarterly = fd.panel_shift(frame, "x", entity="firm", time="date", frequency="Q")["L1_x"]
    assert quarterly.isna().tolist() == [True, False, True]
    steps = fd.panel_shift(frame, "x", entity="firm", time="date")["L1_x"]
    assert steps.isna().tolist() == [True, False, False]
    with pytest.raises(DataError, match="uniquely"):
        fd.panel_shift(pd.concat([frame, frame]), "x", entity="firm", time="date")
    difference = fd.panel_difference(frame, "x", entity="firm", time="date", frequency="Q")
    assert difference["D_x"].iloc[1] == 1.0


def test_winsorize_matches_manual_quantiles_and_groups():
    values = pd.Series(np.arange(101.0))
    clipped = fd.winsorize(values, 0.05, 0.95)
    assert (clipped.min(), clipped.max()) == (5.0, 95.0)
    assert values.max() == 100.0, "input must stay untouched"
    year = pd.Series([1] * 5 + [2] * 5)
    grouped = pd.Series([0, 1, 2, 3, 100, 0, 10, 20, 30, 1000.0])
    result = fd.winsorize(grouped, 0.0, 0.75, by=year)
    assert result.groupby(year).max().tolist() == [3.0, 30.0]


def test_handle_missing_reports_what_it_did():
    frame = pd.DataFrame({"g": [1, 1, 2, 2], "x": [1.0, np.nan, np.nan, 4.0]})
    with pytest.warns(DataHandlingWarning, match="dropped 2 of 4"):
        assert len(fd.handle_missing(frame, "drop")) == 2
    with pytest.warns(DataHandlingWarning, match="filled 1 of 2"):
        filled = fd.handle_missing(frame, "ffill", by="g")
    assert filled["x"].isna().tolist() == [False, False, True, False]
    with pytest.warns(DataHandlingWarning):
        assert fd.handle_missing(frame, "mean")["x"].tolist() == [1.0, 2.5, 2.5, 4.0]
    with pytest.warns(DataHandlingWarning):
        assert fd.handle_missing(frame, "interpolate")["x"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert frame["x"].isna().sum() == 2


def test_synthetic_data_are_deterministic():
    first = fd.synthetic.corporate_panel(20, 5, seed=1).frame
    pd.testing.assert_frame_equal(first, fd.synthetic.corporate_panel(20, 5, seed=1).frame)
    assert not first.equals(fd.synthetic.corporate_panel(20, 5, seed=2).frame)
