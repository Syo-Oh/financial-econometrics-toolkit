"""Panel estimators against LSDV, pyfixest, hand calculations and known parameters."""

import contextlib

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from fin_econometrics import panel as pn
from fin_econometrics.data.synthetic import corporate_panel
from fin_econometrics.regression import ols
from fin_econometrics.utils import (
    DataError,
    DataHandlingWarning,
    EstimationWarning,
    SpecificationError,
)

IDS = {"entity": "firm", "time": "year"}
FORMULA = "investment ~ tobin_q + cash_flow"
FULL = FORMULA + " + epu_exposure"


@pytest.fixture(scope="module")
def simulated():
    return corporate_panel(400, 12, seed=5)


@pytest.fixture(scope="module")
def unbalanced():
    return corporate_panel(80, 8, missing_share=0.2, seed=1).frame


def test_two_way_fe_recovers_parameters_where_pooled_ols_fails(simulated):
    fe = pn.fixed_effects(simulated.frame, FULL, time_effects=True, **IDS)
    for name, value in simulated.truth.items():
        assert abs(fe.params[name] - value) < 4 * fe.std_errors[name], name
    pooled = pn.pooled_ols(simulated.frame, FULL, **IDS)
    bias = pooled.params["tobin_q"] - simulated.truth["tobin_q"]
    assert bias > 10 * pooled.std_errors["tobin_q"]


@pytest.mark.crosscheck
@pytest.mark.parametrize("effects", [("firm",), ("year",), ("firm", "year")])
def test_fe_equals_dummy_variable_regression(unbalanced, effects):
    result = pn.fixed_effects(
        unbalanced,
        FORMULA,
        entity_effects="firm" in effects,
        time_effects="year" in effects,
        cov_type="conventional",
        **IDS,
    )
    dummies = [pd.get_dummies(unbalanced[e], drop_first=True, prefix=e) for e in effects]
    X = pd.concat([unbalanced[["tobin_q", "cash_flow"]], *dummies], axis=1).astype(float)
    lsdv = sm.OLS(unbalanced["investment"], sm.add_constant(X)).fit()
    names = ["tobin_q", "cash_flow"]
    np.testing.assert_allclose(result.params[names], lsdv.params[names])
    np.testing.assert_allclose(result.std_errors[names], lsdv.bse[names])
    np.testing.assert_allclose(result.residuals, lsdv.resid, atol=1e-10)
    assert result.fit_stats["r2"] == pytest.approx(lsdv.rsquared)


@pytest.mark.crosscheck
@pytest.mark.parametrize("fixed", ["firm", "year", "firm + year"])
@pytest.mark.parametrize("cluster", ["firm", "year", "industry", "firm + year"])
def test_clustered_errors_match_pyfixest(unbalanced, fixed, cluster):
    import pyfixest as pf

    with pytest.warns(EstimationWarning) if cluster != "firm" else contextlib.nullcontext():
        ours = pn.fixed_effects(
            unbalanced,
            FORMULA,
            entity_effects="firm" in fixed,
            time_effects="year" in fixed,
            cluster=cluster.split(" + "),
            **IDS,
        )
    other = pf.feols(f"{FORMULA} | {fixed}", unbalanced, vcov={"CRV1": cluster})
    np.testing.assert_allclose(ours.params, other.coef(), rtol=1e-6)
    np.testing.assert_allclose(ours.std_errors, other.se(), rtol=1e-6)
    np.testing.assert_allclose(ours.pvalues, other.pvalue(), rtol=1e-4, atol=1e-12)


@pytest.mark.crosscheck
def test_pooled_ols_equals_the_regression_module(unbalanced):
    pooled = pn.pooled_ols(unbalanced, FORMULA, **IDS)
    plain = ols(unbalanced, FORMULA, cluster="firm")
    np.testing.assert_allclose(pooled.params, plain.params)
    np.testing.assert_allclose(pooled.std_errors, plain.std_errors)
    assert pooled.df_inference == plain.df_inference


@pytest.mark.crosscheck
def test_between_and_first_difference_by_hand(unbalanced):
    means = unbalanced.groupby("firm")[["investment", "tobin_q", "cash_flow"]].mean()
    between = pn.between_ols(unbalanced, FORMULA, **IDS)
    expected = ols(means, FORMULA)
    np.testing.assert_allclose(between.params, expected.params)
    assert between.nobs == means.shape[0]

    from fin_econometrics.data import panel_difference

    columns = ["investment", "tobin_q", "cash_flow"]
    differences = panel_difference(unbalanced, columns, **IDS)
    differences["firm"] = unbalanced["firm"]
    complete = differences.dropna()
    by_hand = ols(complete, "D_investment ~ 0 + D_tobin_q + D_cash_flow", cluster="firm")
    result = pn.first_difference(unbalanced, FORMULA, **IDS)
    np.testing.assert_allclose(result.params, by_hand.params)
    assert result.nobs == len(complete), "differences across gaps must not be used"
    np.testing.assert_allclose(result.std_errors, by_hand.std_errors, rtol=1e-6)


def test_two_periods_make_fe_and_fd_identical(simulated):
    two = simulated.frame[simulated.frame["year"].isin([2010, 2011])]
    fe = pn.fixed_effects(two, FORMULA, **IDS)
    fd = pn.first_difference(two, FORMULA, **IDS)
    np.testing.assert_allclose(fe.params, fd.params)


@pytest.mark.crosscheck
def test_random_effects_is_quasi_demeaned_ols():
    frame = corporate_panel(100, 6, seed=2).frame
    result = pn.random_effects(frame, FORMULA, cov_type="conventional", **IDS)
    theta = float(result.native.theta.iloc[0].item())
    assert 0 < theta < 1
    columns = ["investment", "tobin_q", "cash_flow"]
    quasi = frame[columns] - theta * frame.groupby("firm")[columns].transform("mean")
    X = quasi[["tobin_q", "cash_flow"]].assign(Intercept=1 - theta)
    expected = sm.OLS(quasi["investment"], X).fit()
    np.testing.assert_allclose(result.params[X.columns], expected.params)


def _random_effects_data(correlated: bool, seed: int = 0, n: int = 300, periods: int = 5):
    rng = np.random.default_rng(seed)
    firm = np.repeat(np.arange(n), periods)
    alpha = rng.standard_normal(n)[firm]
    x = rng.standard_normal(n * periods) + (0.7 * alpha if correlated else 0)
    y = 1 + 0.5 * x + alpha + rng.standard_normal(n * periods)
    return pd.DataFrame({"firm": firm, "year": np.tile(range(periods), n), "x": x, "y": y})


def test_hausman_and_mundlak_tests_detect_correlated_effects():
    for correlated in (True, False):
        frame = _random_effects_data(correlated)
        fixed = pn.fixed_effects(frame, "y ~ x", cov_type="conventional", **IDS)
        random = pn.random_effects(frame, "y ~ x", cov_type="conventional", **IDS)
        hausman = pn.hausman_test(fixed, random)
        mundlak = pn.mundlak_test(frame, "y ~ x", **IDS)
        gap = fixed.params["x"] - random.params["x"]
        variance = fixed.std_errors["x"] ** 2 - random.std_errors["x"] ** 2
        assert hausman.statistic == pytest.approx(gap**2 / variance)
        assert hausman.rejects(0.01) is correlated
        assert mundlak.rejects(0.01) is correlated
        assert "not a model-selection rule" in hausman.notes[0]


@pytest.mark.crosscheck
def test_mundlak_coefficient_reproduces_the_fe_estimate(unbalanced):
    """With entity means included, random effects returns the within estimate."""
    means = unbalanced.groupby("firm")[["tobin_q", "cash_flow"]].transform("mean")
    frame = unbalanced.assign(mq=means["tobin_q"], mc=means["cash_flow"])
    augmented = pn.random_effects(frame, FORMULA + " + mq + mc", **IDS)
    fixed = pn.fixed_effects(frame, FORMULA, **IDS)
    np.testing.assert_allclose(augmented.params[["tobin_q", "cash_flow"]], fixed.params)
    test = pn.mundlak_test(unbalanced, FORMULA + " + size", **IDS)
    assert test.details["entity means tested"] == ["tobin_q", "cash_flow", "size"]


def test_hausman_refuses_invalid_use(simulated):
    robust = pn.fixed_effects(simulated.frame, FORMULA, **IDS)
    random = pn.random_effects(simulated.frame, FORMULA, cov_type="conventional", **IDS)
    with pytest.raises(SpecificationError, match="mundlak_test"):
        pn.hausman_test(robust, random)
    with pytest.raises(SpecificationError, match="expected a model"):
        pn.hausman_test(random, random)


def test_f_test_of_effects(simulated):
    fixed = pn.fixed_effects(simulated.frame, FORMULA, cov_type="conventional", **IDS)
    assert pn.effects_f_test(fixed).rejects(0.001)
    with pytest.raises(SpecificationError, match="fixed_effects"):
        pn.effects_f_test(pn.pooled_ols(simulated.frame, FORMULA, **IDS))


# --- transformation -----------------------------------------------------------------------


@pytest.mark.crosscheck
def test_within_transform_matches_dummy_projection(unbalanced):
    columns = unbalanced[["investment", "tobin_q"]]
    result = pn.within_transform(columns, [unbalanced["firm"], unbalanced["year"]])
    D = pd.concat([pd.get_dummies(unbalanced[c]) for c in ("firm", "year")], axis=1).astype(float)
    projection = D.to_numpy() @ np.linalg.lstsq(D.to_numpy(), columns.to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(result, columns - projection, atol=1e-10)


def test_variation_decomposition(simulated):
    table = pn.variation(simulated.frame, "firm", ["tobin_q", "exposure", "epu"])
    assert table.loc["exposure", "within_share"] == pytest.approx(0, abs=1e-12)
    assert table.loc["epu", "within_share"] == pytest.approx(1)
    assert 0 < table.loc["tobin_q", "within_share"] < 1


# --- data problems --------------------------------------------------------------------------


def test_absorbed_regressors_are_named(simulated):
    with pytest.raises(SpecificationError, match=r"absorb \['epu'\]"):
        pn.fixed_effects(simulated.frame, FORMULA + " + epu", time_effects=True, **IDS)
    with pytest.raises(SpecificationError, match=r"absorb \['exposure'\]"):
        pn.fixed_effects(simulated.frame, FORMULA + " + exposure", **IDS)
    with pytest.raises(SpecificationError, match="do not vary over time"):
        pn.first_difference(simulated.frame, FORMULA + " + exposure", **IDS)


def test_singletons_are_removed_and_reported(simulated):
    frame = simulated.frame.head(120)
    frame = pd.concat([frame, simulated.frame[simulated.frame["firm"] == 50].head(1)])
    with pytest.warns(DataHandlingWarning, match="1 singleton"):
        result = pn.fixed_effects(frame, FORMULA, cov_type="conventional", **IDS)
    assert result.sample.reasons["singleton groups"] == 1
    assert result.nobs == 120
    kept = pn.fixed_effects(frame, FORMULA, cov_type="conventional", drop_singletons=False, **IDS)
    assert kept.nobs == 121
    np.testing.assert_allclose(kept.params, result.params)


def test_duplicates_and_bad_identifiers(simulated):
    frame = simulated.frame.head(48)
    with pytest.raises(DataError, match="repeated"):
        pn.fixed_effects(pd.concat([frame, frame.head(2)]), FORMULA, **IDS)
    with pytest.raises(DataError, match="numeric or datetime"):
        pn.fixed_effects(frame.assign(year=frame["year"].astype(str)), FORMULA, **IDS)
    with pytest.raises(DataError, match="two periods"):
        pn.pooled_ols(simulated.frame[simulated.frame["year"] == 2010], FORMULA, **IDS)


def test_result_describes_the_panel_and_questionable_errors(unbalanced):
    result = pn.fixed_effects(unbalanced, FORMULA, cov_type="robust", **IDS)
    assert not result.structure.balanced
    assert any("Stock and Watson" in note for note in result.notes)
    kraay = pn.fixed_effects(unbalanced, FORMULA, cov_type="driscoll-kraay", **IDS)
    assert any("many periods" in note for note in kraay.notes)
    with pytest.raises(SpecificationError, match="cov_type='cluster'"):
        pn.fixed_effects(unbalanced, FORMULA, cov_type="robust", cluster="firm", **IDS)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("cov_type", "low", "high"), [("robust", 0.12, 1.0), ("cluster", 0.02, 0.09)]
)
def test_clustered_fe_inference_has_correct_size(cov_type, low, high):
    """Serially correlated data: robust errors over-reject, clustered ones do not."""
    rejected = 0
    repetitions = 300
    rng = np.random.default_rng(0)
    for _ in range(repetitions):
        shape = (100, 8)
        x, e = rng.standard_normal(shape), rng.standard_normal(shape)
        for t in range(1, 8):
            x[:, t] = 0.8 * x[:, t - 1] + 0.6 * x[:, t]
            e[:, t] = 0.8 * e[:, t - 1] + 0.6 * e[:, t]
        frame = pd.DataFrame(
            {"firm": np.repeat(range(100), 8), "year": np.tile(range(8), 100)}
        ).assign(x=x.ravel(), y=e.ravel())
        result = pn.fixed_effects(frame, "y ~ x", cov_type=cov_type, **IDS)
        rejected += result.pvalues["x"] < 0.05
    assert low < rejected / repetitions < high
