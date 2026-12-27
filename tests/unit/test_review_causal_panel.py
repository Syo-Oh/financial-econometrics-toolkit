"""Defects found in an independent review of the causal, panel and regression code.

Every test here failed before the corresponding fix (constants of 0.3, 1 and 1e6 were
already refused; 0.05 and 0.1 were not).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from fin_econometrics import causal as cs
from fin_econometrics import panel as pn
from fin_econometrics import regression as rg
from fin_econometrics.data.synthetic import (
    did_data,
    event_study_returns,
    iv_data,
    linear_data,
    rdd_data,
)
from fin_econometrics.time_series import adf
from fin_econometrics.utils import (
    DataError,
    DataHandlingWarning,
    EstimationWarning,
    ExperimentRecord,
    IdentificationWarning,
    SpecificationError,
)

IDS = {"entity": "unit", "time": "period"}


@pytest.fixture(scope="module")
def staggered():
    return did_data(200, 10, cohorts={5: 0.3, 8: 0.3}, effect=1.0, seed=1).frame


@pytest.fixture(scope="module")
def with_always_treated():
    """50 never treated, 50 treated in period 5 and 50 before the sample; growing effects."""
    rng = np.random.default_rng(0)
    rows = []
    for unit in range(150):
        start = (0, 5, -3)[unit // 50]
        for period in range(1, 11):
            treated = start != 0 and period >= start
            effect = 0.5 + 0.4 * (period - start) if treated else 0.0
            y = 0.1 * period + effect + rng.normal(scale=0.2)
            rows.append((unit, period, start, float(treated), y))
    return pd.DataFrame(rows, columns=["unit", "period", "start", "treated", "y"])


# --- timing of treatment -----------------------------------------------------------------


def test_period_zero_is_never_confused_with_never_treated(staggered):
    shifted = staggered.assign(period=staggered["period"] - 5)
    with pytest.raises(DataError, match="0 marks never-treated"):
        cs.first_treatment_period(shifted, "treated", **IDS)
    with pytest.raises(DataError, match="0 marks never-treated"):
        cs.describe_treatment(shifted, "first_treated", **IDS)
    # The regression itself does not depend on how periods are numbered.
    with pytest.warns(IdentificationWarning, match="different dates"):
        moved = cs.twfe_did(shifted, "y", "treated", **IDS)
    with pytest.warns(IdentificationWarning):
        original = cs.twfe_did(staggered, "y", "treated", **IDS)
    assert moved.params["treated"] == pytest.approx(original.params["treated"])


def test_dates_are_refused_where_zero_marks_never_treated(staggered):
    dated = staggered.assign(
        period=pd.to_datetime((2000 + staggered["period"]).astype(str), format="%Y")
    )
    with pytest.raises(DataError, match="integer"):
        cs.first_treatment_period(dated, "treated", **IDS)
    with pytest.warns(IdentificationWarning, match="different dates"):
        cs.twfe_did(dated, "y", "treated", **IDS)


def test_month_codes_are_not_used_as_event_time():
    data = did_data(60, 24, cohorts={12: 0.5}, seed=1).frame

    def month(period):
        return 200500 + (period - 1) // 12 * 100 + (period - 1) % 12 + 1

    data["month"] = month(data["period"])
    data["first"] = month(data["first_treated"]).where(data["first_treated"] > 0, 0)
    with pytest.raises(DataError, match="year \\* 12"):
        cs.event_study(data, "y", "first", entity="unit", time="month", window=(-3, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        coded = pn.first_difference(data, "y ~ treated", entity="unit", time="month")
    assert coded.params["treated"] == pytest.approx(
        pn.first_difference(data, "y ~ treated", **IDS).params["treated"]
    )


def test_always_treated_units_are_reported_and_not_used_as_events(with_always_treated):
    data = with_always_treated
    with pytest.warns(IdentificationWarning, match="50 units are treated in every period"):
        result = cs.twfe_did(data, "y", "treated", **IDS)
    assert any("treated in every period" in note for note in result.notes)

    first = cs.first_treatment_period(data, "treated", **IDS)
    with pytest.warns(DataHandlingWarning, match="50 always-treated units"):
        dynamic = cs.event_study(data.assign(first=first), "y", "first", window=(-4, 5), **IDS)
    clean = cs.event_study(
        data[data["start"] >= 0].assign(first=first), "y", "first", window=(-4, 5), **IDS
    )
    pd.testing.assert_frame_equal(dynamic.estimates, clean.estimates)
    assert dynamic.estimates.loc[0, "coef"] == pytest.approx(0.5, abs=0.15)
    assert dynamic.regression.sample.n_dropped == 500


def test_bacon_separates_always_treated_controls(with_always_treated):
    pytest.importorskip("diff_diff")
    data = with_always_treated
    data = data.assign(first=cs.first_treatment_period(data, "treated", **IDS))
    result = cs.bacon_decomposition(data, "y", "first", **IDS)
    table = result.by_type
    assert table.loc["treated vs always treated", "weight"] == pytest.approx(0.5)
    assert result.forbidden_weight == pytest.approx(0.5)
    total = (table["weight"] * table["average_estimate"]).sum()
    with pytest.warns(IdentificationWarning):
        twfe = cs.twfe_did(data, "y", "treated", **IDS).params["treated"]
    assert total == pytest.approx(twfe) == pytest.approx(result.estimate)
    post = data["period"] >= 5
    means = data.groupby(["start", post])["y"].mean()
    change = means.xs(True, level=1) - means.xs(False, level=1)
    never = table.loc["treated vs never treated", "average_estimate"]
    assert never == pytest.approx(change[5] - change[0])


def test_units_treated_after_the_sample_are_valid_controls(staggered):
    pytest.importorskip("diff_diff")
    late = staggered.assign(
        first=staggered["first_treated"].where(staggered["first_treated"] > 0, 99)
    )
    expected = cs.callaway_santanna(staggered, "y", "first_treated", **IDS)
    result = cs.callaway_santanna(late, "y", "first", **IDS)
    assert result.overall["coef"] == pytest.approx(expected.overall["coef"])
    assert result.n_units == expected.n_units


def test_placebo_refuses_uncoded_never_treated_units(staggered):
    uncoded = staggered.assign(
        first=staggered["first_treated"].where(staggered["first_treated"] > 0)
    )
    with pytest.raises(DataError, match="code never-treated units as 0"):
        cs.placebo_timing_test(uncoded, "y", "first", shift=2, **IDS)
    result = cs.placebo_timing_test(staggered, "y", "first_treated", shift=2, **IDS)
    assert result.sample.n_input == len(staggered)
    assert "after treatment" in result.sample.describe()


def test_did_accepts_booleans_and_reserved_column_names():
    data = did_data(100, 6, seed=2).frame
    data["after"], data["exposed"] = data["period"] >= 4, data["ever_treated"] == 1
    numeric = data.assign(after=data["after"] * 1, exposed=data["exposed"] * 1)
    arguments = {"group": "exposed", "post": "after"}
    expected = cs.did_two_by_two(numeric, "y", **arguments).params["did"]
    assert cs.did_two_by_two(data, "y", **arguments).params["did"] == pytest.approx(expected)
    flagged = data.assign(treated=data["treated"] == 1)
    assert "treated" in cs.twfe_did(flagged, "y", "treated", **IDS).params
    renamed = data.rename(columns={"y": "return"})
    assert cs.twfe_did(renamed, "return", "treated", **IDS).nobs == len(data)


def test_event_study_counts_used_rows_and_permutation_checks_duplicates():
    data = did_data(60, 8, seed=3).frame
    gaps = data.copy()
    gaps.loc[gaps["period"] == gaps["first_treated"], "y"] = np.nan
    with pytest.warns(DataHandlingWarning):
        table = cs.event_study(gaps, "y", "first_treated", window=(-3, 3), **IDS).estimates
    assert 0 not in table.index
    data.loc[data.index[data["period"] == data["first_treated"]][:5], "y"] = np.nan
    with pytest.warns(DataHandlingWarning):
        fewer = cs.event_study(data, "y", "first_treated", window=(-3, 3), **IDS)
    assert (
        fewer.estimates.loc[0, "n_treated"]
        == data["ever_treated"].groupby(data["unit"]).first().sum() - 5
    )
    data = did_data(60, 8, seed=3).frame
    broken = pd.concat([data.iloc[1:], data.iloc[[5]]])
    with pytest.raises(DataError, match=r"balanced|repeated"):
        cs.permutation_test(broken, "y", "treated", repetitions=9, **IDS)


# --- event studies -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def announcement():
    returns, market, events, _ = event_study_returns(40, 500, seed=6)
    return returns, market, events


def test_time_of_day_does_not_move_the_event(announcement):
    returns, market, events = announcement
    expected = cs.abnormal_returns(returns, events, market=market)
    morning = events.assign(date=events["date"] + pd.Timedelta(hours=9))
    with pytest.warns(DataHandlingWarning, match="time of day"):
        result = cs.abnormal_returns(returns, morning, market=market)
    pd.testing.assert_frame_equal(result.abnormal, expected.abnormal)
    zoned = events.assign(date=events["date"].dt.tz_localize("Asia/Shanghai"))
    with pytest.raises(DataError, match="time zone"):
        cs.abnormal_returns(returns, zoned, market=market)


def test_abnormal_returns_keep_the_labels_of_the_events(announcement):
    returns, market, events = announcement
    subset = events.sort_values("firm", ascending=False).iloc[::2]
    car = cs.abnormal_returns(returns, subset, market=market).car((-1, 1))
    assert car.index.equals(subset.index)
    alone = cs.abnormal_returns(returns, events.loc[[subset.index[0]]], market=market)
    assert car.iloc[0] == pytest.approx(alone.car((-1, 1)).iloc[0])


def test_infinite_returns_are_refused(announcement):
    returns, market, events = announcement
    broken = returns.copy()
    broken.iloc[300, 3] = np.inf
    with pytest.raises(DataError, match="infinite"):
        cs.abnormal_returns(broken, events, market=market)


# --- regression and panel ----------------------------------------------------------------


@pytest.mark.parametrize("value", [0.05, 0.1, 0.3, 1.0, 1e6])
def test_constant_regressor_is_always_refused_with_fixed_effects(value):
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"unit": np.repeat(np.arange(60), 7), "period": np.tile(np.arange(7), 60)})
    frame = frame[rng.random(len(frame)) > 0.2].copy()
    frame["x"] = rng.normal(size=len(frame))
    frame["y"] = frame["x"] + rng.normal(size=len(frame))
    frame["c"] = value
    for effects in (False, True):
        with pytest.raises(SpecificationError, match="absorb"):
            pn.fixed_effects(frame, "y ~ x + c", time_effects=effects, **IDS)


def test_model_comparison_requires_the_same_rows_and_effects():
    frame = linear_data(400, seed=1).frame
    first, second = frame.iloc[:300], frame.iloc[100:]
    small, large = rg.ols(first, "y ~ 1"), rg.ols(second, "y ~ x1")
    with pytest.raises(SpecificationError, match="observations"):
        rg.compare_models([small, large])
    with pytest.raises(SpecificationError, match="sample"):
        rg.likelihood_ratio_test(small, large)
    shuffled = rg.ols(first.sample(frac=1, random_state=0), "y ~ x1")
    assert rg.likelihood_ratio_test(small, shuffled).rejects()

    data = did_data(80, 6, seed=1).frame
    data["x"] = np.random.default_rng(0).normal(size=len(data))
    one = pn.fixed_effects(data, "y ~ treated", **IDS)
    two = pn.fixed_effects(data, "y ~ treated + x", time_effects=True, **IDS)
    with pytest.raises(SpecificationError, match="effects"):
        rg.likelihood_ratio_test(one, two)


def test_nullable_and_object_columns_give_the_same_estimates():
    frame = linear_data(300, seed=2).frame
    frame["flag"] = frame["x1"] > 0
    frame["count"] = np.arange(300) % 4
    frame["sector"] = np.where(frame["x2"] > 0, "a", "b")
    formula = "y ~ x1 + count + flag + C(sector)"
    frame.loc[3, "x1"] = np.nan
    with pytest.warns(DataHandlingWarning):
        expected = rg.ols(frame, formula)
    for variant in (frame.convert_dtypes(), frame.assign(x1=frame["x1"].astype(object))):
        with pytest.warns(DataHandlingWarning):
            result = rg.ols(variant, formula)
        np.testing.assert_allclose(result.params, expected.params)
    missing = frame.convert_dtypes()
    missing.loc[7, "flag"] = pd.NA
    missing.loc[8, "sector"] = pd.NA
    with pytest.warns(DataHandlingWarning):
        assert rg.ols(missing, formula).nobs == 297


def test_tests_do_not_depend_on_units():
    frame = linear_data(300, seed=2).frame.assign(big=lambda d: d["x2"] * 1e10 + 5e10)
    small = rg.ols(frame, "y ~ x1 + x2")
    large = rg.ols(frame, "y ~ x1 + big")
    assert large.fit_stats["f"] == pytest.approx(small.fit_stats["f"], rel=1e-6)
    data = iv_data(500, seed=1).frame
    scaled = data.assign(z2=data["z2"] * 1e9)
    options = {"endogenous": "x", "instruments": ["z1", "z2"]}
    plain, other = (cs.iv_2sls(d, "y ~ control", **options) for d in (data, scaled))
    assert other.fit_stats["first_stage_f"] == pytest.approx(
        plain.fit_stats["first_stage_f"], rel=1e-6
    )
    expected = cs.first_stage_summary(plain)["partial_f"].iloc[0]
    assert cs.first_stage_summary(other)["partial_f"].iloc[0] == pytest.approx(expected, rel=1e-6)
    np.testing.assert_allclose(
        cs.anderson_rubin(other).intervals, cs.anderson_rubin(plain).intervals
    )


def test_iv_accepts_user_functions_and_booleans():
    data = iv_data(600, seed=1).frame

    def square(values):
        return values**2

    options = {"endogenous": "x", "instruments": ["z1"]}
    own = cs.iv_2sls(data, "y ~ square(control)", **options)
    built_in = cs.iv_2sls(data, "y ~ I(control**2)", **options)
    assert own.params["x"] == pytest.approx(built_in.params["x"])
    assert np.isfinite(cs.first_stage_summary(own)["partial_f"]).all()
    np.testing.assert_allclose(
        cs.anderson_rubin(own).intervals, cs.anderson_rubin(built_in).intervals
    )

    binary = data.assign(x=data["x"] > 0, z1=data["z1"] > 0)
    number = binary.assign(x=binary["x"] * 1.0, z1=binary["z1"] * 1.0)
    first, second = (cs.iv_2sls(d, "y ~ control", **options) for d in (binary, number))
    pd.testing.assert_series_equal(first.params, second.params)
    keyword = data.rename(columns={"x": "return", "z1": "lambda"})
    renamed = cs.iv_2sls(keyword, "y ~ control", endogenous="return", instruments="lambda")
    assert renamed.params["return"] == pytest.approx(
        cs.iv_2sls(data, "y ~ control", **options).params["x"]
    )


def test_rdd_reports_missing_scores_and_clusters_by_score():
    data = rdd_data(2000, seed=1).frame
    data["score"] = data["score"].round(2)
    assert cs.rdd(data, "y", "score", cluster="score").std_error > 0
    data.loc[:9, "score"] = np.nan
    with pytest.raises(DataError, match="missing"):
        cs.rdd_donut(data, "y", "score", radii=[0.0], missing="raise")
    with pytest.raises(DataError, match="missing"):
        cs.rdd_placebo_cutoffs(data, "y", "score", cutoffs=[0.5], missing="raise")


def test_first_differences_warn_when_nobody_is_observed_in_a_period():
    data = did_data(60, 8, seed=3).frame
    with pytest.warns(DataHandlingWarning, match="span"):
        pn.first_difference(data[data["period"] != 4], "y ~ treated", **IDS)


def test_undefined_two_way_standard_errors_are_announced():
    rng = np.random.default_rng(0)
    for seed in range(200):
        rng = np.random.default_rng(seed)
        frame = pd.DataFrame({"g": rng.integers(0, 3, 40), "h": rng.integers(0, 3, 40)})
        frame["x"], frame["y"] = rng.normal(size=(2, 40))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = rg.ols(frame, "y ~ x", cluster=["g", "h"])
        if result.std_errors.isna().any():
            messages = [str(w.message) for w in caught if w.category is EstimationWarning]
            assert any("not positive" in message for message in messages)
            assert any("not positive" in note for note in result.notes)
            return
    pytest.fail("no example with a negative variance was found")


def test_series_input_and_prediction_edge_cases():
    walk = pd.DataFrame(np.random.default_rng(0).normal(size=(200, 2)), columns=["a", "b"])
    with pytest.raises(DataError, match="one column"):
        adf(walk)
    assert adf(walk[["a"]]).statistic == pytest.approx(adf(walk["a"]).statistic)

    frame = linear_data(100, seed=1).frame.assign(sector=["a", "b"] * 50)
    model = rg.ols(frame, "y ~ x1 + C(sector)")
    new = frame.head(4).copy()
    new.loc[1, "sector"], new.loc[2, "x1"] = None, np.nan
    assert model.predict(new).isna().tolist() == [False, True, True, False]


def test_experiment_record_keeps_numbers(tmp_path):
    record = ExperimentRecord("x", seed=1, settings={"n": np.int64(5), "grid": np.array([1.5])})
    assert ExperimentRecord.load(record.save(tmp_path / "r.json")).settings == {
        "n": 5,
        "grid": [1.5],
    }
