"""OLS, WLS, robust covariances and diagnostics against hand-coded formulas."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from fin_econometrics import diagnostics as dg
from fin_econometrics import regression as rg
from fin_econometrics.data.synthetic import linear_data
from fin_econometrics.utils import (
    DataError,
    DataHandlingWarning,
    EstimationWarning,
    SpecificationError,
)

FORMULA = "y ~ x1 + x2"


@pytest.fixture(scope="module")
def sample():
    return linear_data(200, heteroskedastic=True, n_clusters=50, seed=11).frame


def design(frame):
    X = np.column_stack([np.ones(len(frame)), frame["x1"], frame["x2"]])
    y = frame["y"].to_numpy()
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ y
    return X, bread, beta, y - X @ beta


def test_recovers_known_coefficients():
    simulated = linear_data(20_000, seed=1)
    result = rg.ols(simulated.frame, FORMULA)
    for name, value in simulated.truth.items():
        assert abs(result.params[name] - value) < 4 * result.std_errors[name]
        assert result.params[name] == pytest.approx(value, abs=0.03)


@pytest.mark.crosscheck
@pytest.mark.parametrize("kind", ["conventional", "HC0", "HC1", "HC2", "HC3"])
def test_covariances_match_textbook_formulas(sample, kind):
    X, bread, beta, e = design(sample)
    n, k = X.shape
    leverage = np.einsum("ij,jk,ik->i", X, bread, X)
    weights = {
        "HC0": e**2,
        "HC1": e**2 * n / (n - k),
        "HC2": e**2 / (1 - leverage),
        "HC3": e**2 / (1 - leverage) ** 2,
    }
    if kind == "conventional":
        expected = bread * (e @ e) / (n - k)
    else:
        expected = bread @ (X.T * weights[kind]) @ X @ bread
    result = rg.ols(sample, FORMULA, cov_type=kind)
    np.testing.assert_allclose(result.params, beta)
    np.testing.assert_allclose(result.cov, expected, rtol=1e-10)
    assert result.df_inference == n - k
    t = beta / np.sqrt(np.diag(expected))
    np.testing.assert_allclose(result.pvalues, 2 * stats.t.sf(np.abs(t), n - k), rtol=1e-8)
    np.testing.assert_allclose(result.conf_int(), result.native.conf_int(), rtol=1e-10)


@pytest.mark.crosscheck
def test_newey_west_matches_textbook_formula(sample):
    X, bread, _, e = design(sample)
    n, k = X.shape
    scores = X * e[:, None]
    lags = 5
    meat = scores.T @ scores
    for j in range(1, lags + 1):
        gamma = scores[j:].T @ scores[:-j]
        meat += (1 - j / (lags + 1)) * (gamma + gamma.T)
    expected = n / (n - k) * bread @ meat @ bread
    result = rg.ols(sample, FORMULA, cov_type="HAC", hac_lags=lags)
    np.testing.assert_allclose(result.cov, expected, rtol=1e-10)
    assert "5 lags" in result.cov_description


@pytest.mark.crosscheck
def test_cluster_covariance_matches_formula_and_pyfixest(sample):
    import pyfixest as pf

    X, bread, _, e = design(sample)
    n, k = X.shape
    G = sample["cluster"].nunique()
    sums = pd.DataFrame(X * e[:, None]).groupby(sample["cluster"].to_numpy()).sum().to_numpy()
    expected = G / (G - 1) * (n - 1) / (n - k) * bread @ sums.T @ sums @ bread
    result = rg.ols(sample, FORMULA, cluster="cluster")
    np.testing.assert_allclose(result.cov, expected, rtol=1e-10)
    assert result.df_inference == G - 1
    other = pf.feols(FORMULA, sample, vcov={"CRV1": "cluster"})
    np.testing.assert_allclose(result.std_errors, other.se(), rtol=1e-8)
    np.testing.assert_allclose(result.pvalues, other.pvalue(), rtol=1e-6)


def test_two_way_clustering_uses_the_smaller_dimension(sample):
    frame = sample.assign(period=np.arange(len(sample)) // 4)
    result = rg.ols(frame, FORMULA, cluster=["cluster", "period"])
    assert result.df_inference == 49
    one_way = [rg.ols(frame, FORMULA, cluster=c).cov for c in ("cluster", "period")]
    both = rg.ols(frame.assign(both=range(len(frame))), FORMULA, cluster="both").cov
    # Cameron, Gelbach and Miller: V = V_1 + V_2 - V_12, up to small-sample factors.
    np.testing.assert_allclose(result.cov, one_way[0] + one_way[1] - both, rtol=0.03, atol=1e-4)


def test_few_clusters_warn_and_are_noted(sample):
    frame = sample.assign(group=sample["cluster"] % 5)
    with pytest.warns(EstimationWarning, match="only 5 clusters"):
        result = rg.ols(frame, FORMULA, cluster="group")
    assert any("5 clusters" in note for note in result.notes)


def test_wls_equals_ols_on_transformed_data(sample):
    frame = sample.assign(w=np.exp(sample["x2"]))
    result = rg.wls(frame, FORMULA, weights="w", cov_type="conventional")
    root = np.sqrt(frame["w"])
    X = np.column_stack([root, root * frame["x1"], root * frame["x2"]])
    expected = np.linalg.lstsq(X, root * frame["y"], rcond=None)[0]
    np.testing.assert_allclose(result.params, expected)
    with pytest.raises(SpecificationError, match="positive"):
        rg.wls(frame.assign(w=-1.0), FORMULA, weights="w")


def test_formula_features_and_user_functions(sample):
    def half(x):
        return x / 2

    result = rg.ols(sample, "y ~ half(x1) * x2 + I(x2**2) + np.abs(x2) + C(cluster % 3)")
    plain = rg.ols(sample, "y ~ x1 * x2 + I(x2**2) + np.abs(x2) + C(cluster % 3)")
    assert result.params["half(x1)"] == pytest.approx(2 * plain.params["x1"])
    assert result.fit_stats["r2"] == pytest.approx(plain.fit_stats["r2"])


# --- sample construction and edge cases -------------------------------------------------


def test_missing_values_are_reported_not_hidden(sample):
    frame = sample.copy()
    frame.loc[[3, 7], "x1"] = np.nan
    frame["cluster"] = frame["cluster"].astype(float)
    frame.loc[9, "cluster"] = np.nan
    with pytest.warns(DataHandlingWarning, match="dropped 3 of 200"):
        result = rg.ols(frame, FORMULA, cluster="cluster")
    assert (result.nobs, result.sample.n_dropped) == (197, 3)
    assert 3 not in result.residuals.index
    with pytest.raises(DataError, match="missing values"):
        rg.ols(frame, FORMULA, missing="raise")


def test_duplicate_index_labels_do_not_confuse_the_sample(sample):
    doubled = sample.set_axis([0] * len(sample), axis=0)
    result = rg.ols(doubled, FORMULA)
    np.testing.assert_allclose(result.params, rg.ols(sample, FORMULA).params)


def test_collinear_constant_and_infinite_regressors_give_clear_errors(sample):
    with pytest.raises(SpecificationError, match=r"\['x3'\]"):
        rg.ols(sample.assign(x3=sample["x1"] - 2 * sample["x2"]), "y ~ x1 + x2 + x3")
    with pytest.raises(SpecificationError, match="collinearity"):
        rg.ols(sample.assign(c=5.0), "y ~ x1 + c")
    with pytest.raises(SpecificationError, match="identically zero"):
        rg.ols(sample.assign(z=0.0), "y ~ x1 + z")
    with np.errstate(divide="ignore"), pytest.raises(DataError, match="infinite"):
        rg.ols(sample.assign(s=0.0), "y ~ x1 + np.log(s)")
    with pytest.raises(SpecificationError, match="cannot identify"):
        rg.ols(sample.head(3), FORMULA)
    with pytest.raises(SpecificationError, match="cannot evaluate"):
        rg.ols(sample, "y ~ nothing")


def test_scaling_of_regressors_does_not_trigger_the_rank_check(sample):
    tiny = sample.assign(x1=sample["x1"] * 1e-9)
    result = rg.ols(tiny, FORMULA)
    assert result.params["x1"] == pytest.approx(rg.ols(sample, FORMULA).params["x1"] * 1e9)


def test_hac_requires_time_order(sample):
    frame = sample.set_axis(pd.date_range("2000", periods=len(sample))[::-1], axis=0)
    with pytest.raises(SpecificationError, match="time order"):
        rg.ols(frame, FORMULA, cov_type="HAC")


# --- hypothesis tests -------------------------------------------------------------------


@pytest.mark.crosscheck
def test_wald_forms_agree_with_statsmodels(sample):
    result = rg.ols(sample, FORMULA, cov_type="HC3")
    ours = rg.wald_test(result, "x1 = x2, Intercept = 1")
    native = result.native.wald_test("x1 = x2, Intercept = 1", use_f=True, scalar=True)
    assert ours.statistic == pytest.approx(native.statistic)
    assert ours.pvalue == pytest.approx(native.pvalue)
    single = rg.wald_test(result, ["x1"])
    assert single.statistic == pytest.approx(result.statistics["x1"] ** 2)
    assert single.pvalue == pytest.approx(result.pvalues["x1"])
    assert rg.wald_test(result, {"x1": 0.5}).null == "x1 = 0.5"
    with pytest.raises(SpecificationError, match="unknown"):
        rg.wald_test(result, ["x9"])
    with pytest.raises(SpecificationError, match="redundant"):
        rg.wald_test(result, "x1 = 0, 2 * x1 = 0")


def test_nested_f_equals_wald_f_under_homoskedasticity(sample):
    small = rg.ols(sample, "y ~ x1", cov_type="conventional")
    large = rg.ols(sample, FORMULA + " + I(x2**2)", cov_type="conventional")
    classical = rg.f_test_nested(small, large)
    wald = rg.wald_test(large, ["x2", "I(x2 ** 2)"])
    assert classical.statistic == pytest.approx(wald.statistic)
    lr = rg.likelihood_ratio_test(small, large)
    expected = len(sample) * np.log(small.native.ssr / large.native.ssr)
    assert lr.statistic == pytest.approx(expected)
    assert lr.distribution == "chi2(2)"


def test_comparisons_reject_models_that_are_not_comparable(sample):
    first, second = rg.ols(sample, "y ~ x1"), rg.ols(sample, "y ~ x2 + I(x2**2)")
    with pytest.raises(SpecificationError, match="not nested"):
        rg.likelihood_ratio_test(first, second)
    shorter = rg.ols(sample.head(100), "y ~ x1 + x2")
    with pytest.raises(SpecificationError, match="not comparable"):
        rg.compare_models([first, shorter])
    table = rg.compare_models({"a": first, "b": second})
    assert list(table.index) == ["a", "b"]
    assert table.loc["b", "k"] == 3


# --- diagnostics ------------------------------------------------------------------------


def test_breusch_pagan_and_white_match_auxiliary_regressions(sample):
    result = rg.ols(sample, FORMULA)
    X, _, _, e = design(sample)

    def n_r2(Z):
        fitted = Z @ np.linalg.lstsq(Z, e**2, rcond=None)[0]
        return len(e) * (1 - np.sum((e**2 - fitted) ** 2) / np.sum((e**2 - np.mean(e**2)) ** 2))

    bp = dg.breusch_pagan(result)
    assert bp.statistic == pytest.approx(n_r2(X))
    assert bp.pvalue == pytest.approx(stats.chi2.sf(n_r2(X), 2))
    a, b = X[:, 1], X[:, 2]
    white = dg.white(result)
    assert white.statistic == pytest.approx(n_r2(np.column_stack([X, a**2, b**2, a * b])))
    assert white.distribution == "chi2(5)"
    assert white.pvalue == pytest.approx(stats.chi2.sf(white.statistic, 5))


def test_serial_correlation_diagnostics_detect_ar_errors():
    ar = rg.ols(linear_data(500, error_ar=0.6, seed=2).frame, FORMULA)
    iid = rg.ols(linear_data(500, seed=2).frame, FORMULA)
    assert dg.breusch_godfrey(ar, 2).rejects(0.001)
    assert not dg.breusch_godfrey(iid, 2).rejects(0.01)
    e = ar.residuals.to_numpy()
    assert dg.durbin_watson(ar).statistic == pytest.approx(np.sum(np.diff(e) ** 2) / np.sum(e**2))
    assert dg.ljung_box(ar, 5).rejects()
    with pytest.raises(SpecificationError, match="no finite p-value"):
        dg.durbin_watson(ar).rejects()


def test_ljung_box_and_jarque_bera_by_hand(sample):
    x = sample["x1"].to_numpy()
    n, d = len(x), x - x.mean()
    rho = [d[k:] @ d[:-k] / (d @ d) for k in range(1, 4)]
    q = n * (n + 2) * sum(r**2 / (n - k) for k, r in enumerate(rho, start=1))
    test = dg.ljung_box(sample["x1"], 3, model_df=1)
    other = acorr_ljungbox(x, lags=[3], model_df=1).iloc[0]
    assert test.statistic == pytest.approx(other["lb_stat"])
    assert test.pvalue == pytest.approx(other["lb_pvalue"])
    assert test.statistic == pytest.approx(q)
    assert test.pvalue == pytest.approx(stats.chi2.sf(q, 2))
    s, k = stats.skew(x), stats.kurtosis(x)
    assert dg.jarque_bera(sample["x1"]).statistic == pytest.approx(n / 6 * (s**2 + k**2 / 4))
    with pytest.raises(SpecificationError, match="must exceed"):
        dg.ljung_box(sample["x1"], 1, model_df=1)


def test_reset_detects_neglected_curvature():
    frame = linear_data(500, seed=4).frame
    assert not dg.reset(rg.ols(frame, FORMULA)).rejects(0.01)
    index = 0.5 * frame["x1"] - 0.8 * frame["x2"]
    curved = rg.ols(frame.assign(y=frame["y"] + 0.4 * index**2), FORMULA)
    assert dg.reset(curved).rejects(0.001)
    augmented = curved.fitted.to_frame("f").join(frame[["x1", "x2"]])
    augmented["y"] = curved.fitted + curved.residuals
    larger = rg.ols(augmented, "y ~ x1 + x2 + I(f**2) + I(f**3)", cov_type="HC3")
    by_hand = rg.wald_test(larger, ["I(f ** 2)", "I(f ** 3)"])
    assert dg.reset(curved).statistic == pytest.approx(by_hand.statistic, rel=1e-6)


def test_vif_matches_auxiliary_r_squared():
    frame = linear_data(300, seed=5).frame
    frame["x3"] = frame["x1"] + 0.3 * frame["x2"] + np.random.default_rng(0).normal(size=300) * 0.2
    table = dg.variance_inflation(rg.ols(frame, "y ~ x1 + x2 + x3"))
    auxiliary = rg.ols(frame, "x3 ~ x1 + x2").fit_stats["r2"]
    assert table.loc["x3", "VIF"] == pytest.approx(1 / (1 - auxiliary))


def test_influence_flags_a_planted_outlier():
    frame = linear_data(100, seed=6).frame.set_axis([f"obs{i}" for i in range(100)], axis=0)
    frame.loc["obs42", ["x1", "y"]] = [6.0, -20.0]
    table = dg.influence(rg.ols(frame, FORMULA))
    assert table["cooks_distance"].idxmax() == "obs42"
    assert table.loc["obs42", "flagged"]
    assert table["leverage"].sum() == pytest.approx(3)


def test_diagnostics_table_covers_the_battery(sample):
    table = dg.regression_diagnostics(rg.ols(sample, FORMULA), serial_lags=2)
    assert len(table) == 6
    assert table["pvalue"].between(0, 1).sum() == 5


def test_predict_applies_the_formula_to_new_data(sample):
    result = rg.ols(sample, "y ~ np.exp(x1) + C(cluster % 3)")
    np.testing.assert_allclose(result.predict(sample), result.fitted)
    new = pd.DataFrame({"x1": [0.0, np.nan], "cluster": [0, 1]}, index=["a", "b"])
    prediction = result.predict(new)
    assert prediction["a"] == pytest.approx(
        result.params["Intercept"] + result.params["np.exp(x1)"]
    )
    assert np.isnan(prediction["b"])


@pytest.mark.slow
def test_monte_carlo_size_of_robust_and_clustered_tests():
    """With clustered data, conventional tests over-reject and clustered ones do not."""
    rejections = {"HC1": 0, "cluster": 0}
    repetitions = 400
    for seed in range(repetitions):
        frame = linear_data(400, beta=(0.0, 0.0), n_clusters=50, seed=seed).frame
        naive = rg.ols(frame, "y ~ x1")
        robust = rg.ols(frame, "y ~ x1", cluster="cluster")
        rejections["HC1"] += naive.pvalues["x1"] < 0.05
        rejections["cluster"] += robust.pvalues["x1"] < 0.05
    assert rejections["HC1"] / repetitions > 0.15
    assert 0.02 < rejections["cluster"] / repetitions < 0.10


@pytest.mark.slow
def test_reset_has_correct_size_under_heteroskedasticity():
    """HC1 would reject about 18% of the time here: powers of the fit have high leverage."""
    rng = np.random.default_rng(0)
    rejections = 0
    for _ in range(400):
        frame = pd.DataFrame(rng.normal(size=(100, 2)), columns=["x1", "x2"])
        noise = rng.normal(size=100) * np.sqrt(0.3 + frame["x1"] ** 2)
        frame["y"] = 1 + 0.5 * frame["x1"] - 0.8 * frame["x2"] + noise
        rejections += dg.reset(rg.ols(frame, "y ~ x1 + x2")).rejects(0.05)
    assert 0.02 < rejections / 400 < 0.11
