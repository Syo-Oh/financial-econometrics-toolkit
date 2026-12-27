"""Instrumental-variable estimators and diagnostics."""

import warnings

import numpy as np
import pytest
from scipy import stats

from fin_econometrics import causal as cs
from fin_econometrics.data.synthetic import iv_data
from fin_econometrics.regression import ols
from fin_econometrics.utils import (
    DataHandlingWarning,
    IdentificationWarning,
    SpecificationError,
)

MODEL = {"endogenous": "x", "instruments": ["z1", "z2"]}
ONE = {"endogenous": "x", "instruments": "z1"}


@pytest.fixture(scope="module")
def frame():
    data = iv_data(2000, seed=1).frame
    rng = np.random.default_rng(0)
    return data.assign(
        group=rng.integers(0, 60, len(data)), industry=rng.choice(list("abc"), len(data))
    )


def test_recovers_the_effect_where_ols_fails(frame):
    iv = cs.iv_2sls(frame, "y ~ control", **MODEL)
    low, high = iv.conf_int().loc["x"]
    assert low < 0.5 < high
    plain = ols(frame, "y ~ x + control")
    assert plain.params["x"] > 0.6
    assert cs.endogeneity_test(iv).rejects(0.001)
    exogenous = iv_data(2000, endogeneity=0.0, seed=1).frame
    assert not cs.endogeneity_test(cs.iv_2sls(exogenous, "y ~ control", **MODEL)).rejects(0.05)


def test_one_instrument_is_the_wald_ratio(frame):
    result = cs.iv_2sls(frame, "y ~ 1", cov_type="conventional", **ONE)
    ratio = np.cov(frame["z1"], frame["y"])[0, 1] / np.cov(frame["z1"], frame["x"])[0, 1]
    assert result.params["x"] == pytest.approx(ratio)


@pytest.mark.crosscheck
@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        ({"cov_type": "conventional"}, "iid"),
        ({"cov_type": "HC1"}, "hetero"),
        ({"cluster": "group"}, {"CRV1": "group"}),
    ],
)
def test_matches_pyfixest(frame, ours, theirs):
    import pyfixest as pf

    result = cs.iv_2sls(frame, "y ~ control + C(industry)", **ONE, **ours)
    other = pf.feols("y ~ control + C(industry) + [x ~ z1]", frame, vcov=theirs)
    for name in ("x", "control"):
        assert result.params[name] == pytest.approx(other.coef()[name], rel=1e-7)
        assert result.std_errors[name] == pytest.approx(other.se()[name], rel=1e-6)
        assert result.pvalues[name] == pytest.approx(other.pvalue()[name], rel=1e-4, abs=1e-12)


@pytest.mark.crosscheck
def test_effective_f_matches_pyfixest_and_robust_f(frame):
    import pyfixest as pf

    result = cs.iv_2sls(frame, "y ~ control", **ONE)
    other = pf.feols("y ~ control + [x ~ z1]", frame, vcov="hetero")
    other.IV_Diag()
    strength = cs.weak_instrument_test(result)
    robust_f = cs.first_stage_summary(result).loc["x", "partial_f"]
    assert strength.statistic == pytest.approx(robust_f)
    assert strength.statistic == pytest.approx(other.first_stage.diagnostics.eff_f, rel=2e-3)


def test_effective_f_critical_values():
    """23.1 is the published value for one instrument and a 10% bias (threshold tau)."""
    frame = iv_data(3000, first_stage=(0.6,), seed=3).frame
    test = cs.weak_instrument_test(cs.iv_2sls(frame, "y ~ control", **ONE))
    assert test.critical_values["bias 10%"] == pytest.approx(23.1, abs=0.05)
    # Conventional errors with K instruments: the effective F is the usual F and the
    # critical value comes from a noncentral chi2 with K degrees of freedom.
    frame = iv_data(3000, seed=3).frame
    result = cs.iv_2sls(frame, "y ~ control", cov_type="conventional", **MODEL)
    test = cs.weak_instrument_test(result)
    assert test.statistic == pytest.approx(cs.first_stage_summary(result).loc["x", "partial_f"])
    assert test.critical_values["bias 10%"] == pytest.approx(stats.ncx2.ppf(0.95, 2, 20) / 2)


def test_partial_r2_by_hand(frame):
    result = cs.iv_2sls(frame, "y ~ control", **MODEL)
    full = ols(frame, "x ~ control + z1 + z2").fit_stats["r2"]
    short = ols(frame, "x ~ control").fit_stats["r2"]
    expected = (full - short) / (1 - short)
    assert cs.first_stage_summary(result).loc["x", "partial_r2"] == pytest.approx(expected)


def test_anderson_rubin_closed_form(frame):
    """One instrument and conventional errors: the set solves a quadratic equation."""
    result = cs.iv_2sls(frame, "y ~ 1", cov_type="conventional", **ONE)
    y, x, z = (frame[c] - frame[c].mean() for c in ("y", "x", "z1"))
    n = len(frame)
    c = stats.f.ppf(0.95, 1, n - 2) / (n - 2)
    # (z'(y-bx))^2 / z'z <= c * SSR(b), with SSR(b) = |y-bx|^2 - (z'(y-bx))^2 / z'z.
    a2 = (z @ x) ** 2 / (z @ z) * (1 + c) - c * (x @ x)
    a1 = -2 * (z @ y) * (z @ x) / (z @ z) * (1 + c) + 2 * c * (x @ y)
    a0 = (z @ y) ** 2 / (z @ z) * (1 + c) - c * (y @ y)
    expected = np.sort(np.roots([a2, a1, a0]))
    ((low, high),) = cs.anderson_rubin(result).intervals
    np.testing.assert_allclose([low, high], expected, rtol=1e-7)


@pytest.mark.parametrize("options", [{}, {"cluster": "group"}])
def test_anderson_rubin_set_inverts_the_test(frame, options):
    result = cs.iv_2sls(frame, "y ~ control", **MODEL, **options)
    confidence = cs.anderson_rubin(result)
    assert confidence.bounded
    ((low, high),) = confidence.intervals
    for bound in (low, high):
        assert cs.anderson_rubin(result, null_value=bound).test.pvalue == pytest.approx(0.05)
    assert confidence.contains(0.5)
    assert not confidence.contains(high + 0.01)


def test_irrelevant_instrument_gives_warning_and_unbounded_set():
    frame = iv_data(500, first_stage=(0.0,), seed=4).frame
    with pytest.warns(IdentificationWarning, match="weak instruments"):
        result = cs.iv_2sls(frame, "y ~ control", **ONE)
    confidence = cs.anderson_rubin(result)
    assert not confidence.bounded
    assert "inf" in str(confidence)


def _weak_design(seed):
    """Four nearly irrelevant instruments and strong endogeneity; the true effect is 0.5."""
    frame = iv_data(200, first_stage=(0.08,) * 4, endogeneity=0.95, seed=seed).frame
    return frame, ["z1", "z2", "z3", "z4"]


@pytest.mark.parametrize("first_seed", [0, 60, 120])
def test_2sls_t_test_over_rejects_with_weak_instruments(first_seed):
    rejected = 0
    for seed in range(first_seed, first_seed + 60):
        frame, instruments = _weak_design(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IdentificationWarning)
            result = cs.iv_2sls(frame, "y ~ 1", endogenous="x", instruments=instruments)
        rejected += abs(result.params["x"] - 0.5) / result.std_errors["x"] > 1.97
    assert rejected / 60 > 0.25


def test_anderson_rubin_keeps_its_size_with_weak_instruments():
    """The AR test is the F test of the instruments in a regression of y - 0.5 x."""
    rejected, repetitions = 0, 500
    for seed in range(repetitions):
        frame, instruments = _weak_design(seed)
        adjusted = frame.assign(e=frame["y"] - 0.5 * frame["x"])
        reduced = ols(adjusted, "e ~ z1 + z2 + z3 + z4")
        rejected += reduced.fit_stats["f_pvalue"] < 0.05
        if seed < 3:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", IdentificationWarning)
                result = cs.iv_2sls(frame, "y ~ 1", endogenous="x", instruments=instruments)
            test = cs.anderson_rubin(result, null_value=0.5).test
            assert test.pvalue == pytest.approx(reduced.fit_stats["f_pvalue"])
    assert 0.03 < rejected / repetitions < 0.08


def test_overidentification(frame):
    conventional = cs.iv_2sls(frame, "y ~ control", cov_type="conventional", **MODEL)
    sargan = cs.overidentification_test(conventional)
    residual = frame.assign(u=conventional.residuals)
    r2 = ols(residual, "u ~ control + z1 + z2").fit_stats["r2"]
    assert sargan.statistic == pytest.approx(len(frame) * r2)
    robust = cs.overidentification_test(cs.iv_2sls(frame, "y ~ control", **MODEL))
    assert robust.name.startswith("Hansen")
    assert not robust.rejects(0.01)
    invalid = iv_data(2000, direct_effect=0.2, seed=1).frame
    for options in ({"cov_type": "conventional"}, {"cov_type": "HC1"}):
        bad = cs.iv_2sls(invalid, "y ~ control", **MODEL, **options)
        assert cs.overidentification_test(bad).rejects(0.001)
    with pytest.raises(SpecificationError, match="exactly identified"):
        cs.overidentification_test(cs.iv_2sls(frame, "y ~ control", **ONE))


def test_hansen_j_by_hand(frame):
    """Two-step GMM criterion computed from its definition."""
    result = cs.overidentification_test(cs.iv_2sls(frame, "y ~ control", **MODEL))
    n = len(frame)
    y = frame["y"].to_numpy()
    X = np.column_stack([np.ones(n), frame[["control", "x"]]])
    Z = np.column_stack([np.ones(n), frame[["control", "z1", "z2"]]])

    def gmm(W):
        A = X.T @ Z @ W @ Z.T
        return np.linalg.solve(A @ X, A @ y)

    u = y - X @ gmm(np.linalg.inv(Z.T @ Z))
    W = np.linalg.inv((Z * u[:, None] ** 2).T @ Z / n)
    g = Z.T @ (y - X @ gmm(W)) / n
    assert result.statistic == pytest.approx(n * g @ W @ g, rel=1e-5)


def test_specification_errors(frame):
    with pytest.raises(SpecificationError, match="not identified"):
        cs.iv_2sls(frame, "y ~ 1", endogenous=["x", "control"], instruments="z1")
    with pytest.raises(SpecificationError, match="collinearity"):
        cs.iv_2sls(
            frame.assign(z3=frame["z1"] * 2), "y ~ 1", endogenous="x", instruments=["z1", "z3"]
        )
    two = cs.iv_2sls(frame, "y ~ 1", endogenous=["x", "control"], instruments=["z1", "z2"])
    assert set(two.first_stage) == {"x", "control"}
    with pytest.raises(SpecificationError, match="one endogenous"):
        cs.anderson_rubin(two)


def test_missing_instruments_are_reported(frame):
    data = frame.assign(z1=frame["z1"].where(frame.index >= 10))
    with pytest.warns(DataHandlingWarning, match="10 of 2000"):
        result = cs.iv_2sls(data, "y ~ control", **ONE)
    assert result.nobs == 1990
    assert result.first_stage["x"].nobs == 1990
    complete = cs.iv_2sls(frame.iloc[10:], "y ~ control", **ONE)
    assert result.params["x"] == pytest.approx(complete.params["x"])
