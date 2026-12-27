"""Difference-in-differences estimators against hand calculations and known effects."""

import warnings

import numpy as np
import pandas as pd
import pytest

from fin_econometrics import causal as cs
from fin_econometrics.data.synthetic import did_data
from fin_econometrics.utils import (
    DataError,
    IdentificationWarning,
    MissingDependencyError,
    SpecificationError,
)

IDS = {"entity": "unit", "time": "period"}


@pytest.fixture(scope="module")
def simple():
    """One adoption date, constant effect of 1."""
    return did_data(200, 10, seed=1).frame


@pytest.fixture(scope="module")
def staggered():
    """Two cohorts whose effects grow with exposure, so that TWFE is biased."""
    return did_data(300, 12, cohorts={4: 0.35, 8: 0.35}, effect_growth=0.5, seed=2)


def test_two_by_two_equals_difference_of_means(simple):
    data = simple.assign(post=(simple["period"] >= 6).astype(int))
    result = cs.did_two_by_two(data, "y", group="ever_treated", post="post", cluster="unit")
    m = data.groupby(["ever_treated", "post"])["y"].mean()
    by_hand = (m[1, 1] - m[1, 0]) - (m[0, 1] - m[0, 0])
    assert result.params["did"] == pytest.approx(by_hand)
    assert abs(by_hand - 1) < 0.1
    # Balanced panel with one adoption date: identical to two-way fixed effects.
    twfe = cs.twfe_did(data, "y", "treated", **IDS)
    assert twfe.params["treated"] == pytest.approx(by_hand)
    assert not any("already treated" in note for note in twfe.notes)


def test_two_by_two_validates_input(simple):
    data = simple.assign(post=(simple["period"] >= 6).astype(int))
    with pytest.raises(DataError, match="only 0 and 1"):
        cs.did_two_by_two(data.assign(post=data["period"]), "y", group="ever_treated", post="post")
    with pytest.raises(DataError, match="does not vary"):
        cs.did_two_by_two(data.assign(post=1), "y", group="ever_treated", post="post")
    with pytest.raises(DataError, match="four combinations"):
        cs.did_two_by_two(
            data[(data["ever_treated"] == 1) | (data["post"] == 0)],
            "y",
            group="ever_treated",
            post="post",
        )


def test_treatment_must_be_absorbing(simple):
    data = simple.copy()
    data.loc[(data["unit"] == 0) & (data["period"] == 10), "treated"] = 0
    with pytest.raises(SpecificationError, match="leave treatment"):
        cs.twfe_did(data, "y", "treated", **IDS)
    start = cs.first_treatment_period(simple, "treated", **IDS)
    pd.testing.assert_series_equal(start, simple["first_treated"], check_dtype=False)


def test_describe_treatment_counts():
    data = did_data(100, 8, cohorts={1: 0.1, 4: 0.3, 6: 0.2}).frame
    design = cs.describe_treatment(data, "first_treated", **IDS)
    assert design.cohorts.to_dict() == {4: 30, 6: 20}
    assert (design.n_never_treated, design.n_always_treated) == (40, 10)
    assert design.staggered


@pytest.mark.crosscheck
def test_event_study_matches_pyfixest_and_means(simple):
    import pyfixest as pf

    result = cs.event_study(simple, "y", "first_treated", window=(-5, 4), **IDS)
    data = simple.assign(
        rel=np.where(simple["first_treated"] > 0, simple["period"] - simple["first_treated"], -1)
    )
    other = pf.feols(
        "y ~ i(rel, ever_treated, ref=-1) | unit + period", data, vcov={"CRV1": "unit"}
    )
    ours = result.estimates.drop(index=-1)
    np.testing.assert_allclose(ours["coef"], other.coef(), rtol=1e-6)
    np.testing.assert_allclose(ours["std_error"], other.se(), rtol=1e-6)
    # With one cohort every coefficient is a two-by-two DID against period -1.
    m = simple.groupby(["ever_treated", "period"])["y"].mean()
    assert ours.loc[2, "coef"] == pytest.approx((m[1, 8] - m[1, 5]) - (m[0, 8] - m[0, 5]))
    assert result.estimates.loc[-1, "coef"] == 0
    assert result.binned is None
    average = result.average_effect(0, 4)
    assert average["lower"] < 1 < average["upper"]


def test_pretrend_test_and_binning(simple):
    result = cs.event_study(simple, "y", "first_treated", window=(-3, 2), **IDS)
    assert result.binned == (-3, 2)
    assert list(result.estimates.index) == [-3, -2, -1, 0, 1, 2]
    assert not result.pretrend_test().rejects(0.01)
    violated = did_data(200, 10, trend_violation=0.15, seed=1).frame
    test = cs.event_study(violated, "y", "first_treated", **IDS).pretrend_test()
    assert test.rejects(0.001)


def test_event_study_requirements(simple):
    treated_only = simple[simple["ever_treated"] == 1]
    with pytest.raises(SpecificationError, match="never-treated"):
        cs.event_study(treated_only, "y", "first_treated", **IDS)
    with pytest.raises(SpecificationError, match="reference"):
        cs.event_study(simple, "y", "first_treated", reference=0, **IDS)
    with pytest.raises(DataError, match="constant within"):
        cs.event_study(simple.assign(first_treated=simple["period"]), "y", "first_treated", **IDS)


def test_twfe_is_biased_under_staggered_growing_effects(staggered):
    """The robust estimator recovers the effect, TWFE does not, and a warning says so."""
    truth = staggered.truth["att"]
    with pytest.warns(IdentificationWarning, match="already treated"):
        twfe = cs.twfe_did(staggered.frame, "y", "treated", **IDS)
    robust = cs.callaway_santanna(staggered.frame, "y", "first_treated", **IDS)
    assert twfe.params["treated"] < truth - 0.4
    assert robust.overall["lower"] < truth < robust.overall["upper"]
    # The effect is 1 on adoption and grows by 0.5 per period.
    effects = robust.by_event_time.loc[0:4, "coef"]
    np.testing.assert_allclose(effects, 1 + 0.5 * np.arange(5), atol=0.2)


def test_callaway_santanna_by_hand(staggered):
    data = staggered.frame
    result = cs.callaway_santanna(data, "y", "first_treated", **IDS)
    m = data.groupby(["first_treated", "period"])["y"].mean()
    table = result.group_time.set_index(["group", "time"])["effect"]
    for cohort, period in [(4, 4), (4, 9), (8, 10)]:
        expected = (m[cohort, period] - m[cohort, cohort - 1]) - (m[0, period] - m[0, cohort - 1])
        assert table[cohort, period] == pytest.approx(expected)
    not_yet = cs.callaway_santanna(
        data, "y", "first_treated", control_group="not_yet_treated", **IDS
    )
    controls = data[(data["first_treated"] == 0) | (data["first_treated"] > 5)]
    c = controls.groupby("period")["y"].mean()
    expected = (m[4, 5] - m[4, 3]) - (c[5] - c[3])
    table = not_yet.group_time.set_index(["group", "time"])["effect"]
    assert table[4, 5] == pytest.approx(expected)


def test_callaway_santanna_options(staggered):
    data = staggered.frame
    boot = [
        cs.callaway_santanna(data, "y", "first_treated", bootstrap=199, seed=3, **IDS)
        for _ in range(2)
    ]
    pd.testing.assert_frame_equal(boot[0].by_event_time, boot[1].by_event_time)
    table = boot[0].by_event_time.dropna()
    assert (table["sup_lower"] <= table["lower"] + 1e-9).all(), "simultaneous bands are wider"
    with pytest.raises(SpecificationError, match="not_yet_treated"):
        cs.callaway_santanna(data[data["first_treated"] > 0], "y", "first_treated", **IDS)
    with pytest.raises(DataError, match="missing values"):
        cs.callaway_santanna(
            data.assign(y=data["y"].where(data.index != 3)), "y", "first_treated", **IDS
        )


def test_bacon_decomposition_adds_up(staggered, simple):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdentificationWarning)
        twfe = cs.twfe_did(staggered.frame, "y", "treated", **IDS).params["treated"]
    result = cs.bacon_decomposition(staggered.frame, "y", "first_treated", **IDS)
    table = result.by_type
    assert table["weight"].sum() == pytest.approx(1)
    assert (table["weight"] * table["average_estimate"]).sum() == pytest.approx(twfe)
    assert result.estimate == pytest.approx(twfe)
    assert result.forbidden_weight > 0.1
    # Growing effects of the early cohort are subtracted from the late cohort's effect.
    forbidden = table.loc["later vs earlier treated", "average_estimate"]
    assert forbidden < table.loc["treated vs never treated", "average_estimate"] - 0.5
    assert cs.bacon_decomposition(simple, "y", "first_treated", **IDS).forbidden_weight == 0
    with pytest.raises(DataError, match="balanced"):
        cs.bacon_decomposition(simple.iloc[1:], "y", "first_treated", **IDS)


def test_missing_optional_dependency_is_explained(monkeypatch, simple):
    import sys

    monkeypatch.setitem(sys.modules, "diff_diff", None)
    with pytest.raises(MissingDependencyError, match="uv sync --extra did"):
        cs.callaway_santanna(simple, "y", "first_treated", **IDS)


def test_placebo_timing(simple):
    result = cs.placebo_timing_test(simple, "y", "first_treated", shift=2, **IDS)
    assert result.pvalues["placebo"] > 0.05
    untreated = simple[(simple["first_treated"] == 0) | (simple["period"] < 6)]
    assert result.nobs == len(untreated)
    violated = did_data(200, 10, trend_violation=0.15, seed=1).frame
    result = cs.placebo_timing_test(violated, "y", "first_treated", shift=2, **IDS)
    assert result.pvalues["placebo"] < 0.01
    with pytest.raises(SpecificationError, match="no periods remain"):
        cs.placebo_timing_test(simple, "y", "first_treated", shift=5, **IDS)


def test_permutation_estimate_and_power(simple):
    rng = np.random.default_rng(0)
    data = simple.assign(x=rng.standard_normal(len(simple)))
    result = cs.permutation_test(data, "y", "treated", controls="x", repetitions=199, seed=1, **IDS)
    twfe = cs.twfe_did(data, "y", "treated", controls="x", **IDS)
    assert result.estimate == pytest.approx(twfe.params["treated"])
    assert result.pvalue == pytest.approx(1 / 200)
    assert abs(result.placebo_estimates.mean()) < 0.05
    with pytest.raises(DataError, match="balanced"):
        cs.permutation_test(data.iloc[1:], "y", "treated", **IDS)


def test_permutation_test_has_exact_size_with_few_units():
    """Ten units: too few for clustered errors, but randomisation inference stays valid."""
    rejected = 0
    for seed in range(200):
        data = did_data(10, 6, effect=0.0, seed=seed).frame
        test = cs.permutation_test(data, "y", "treated", repetitions=99, seed=seed, **IDS)
        rejected += test.pvalue <= 0.10
    # Two binomial standard deviations around 10% are 4 percentage points.
    assert 0.04 < rejected / 200 < 0.16
