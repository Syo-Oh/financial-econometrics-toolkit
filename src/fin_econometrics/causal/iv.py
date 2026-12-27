r"""Instrumental variables: 2SLS, instrument strength, and weak-instrument-robust inference.

An instrument Z identifies the effect of X on Y if it is relevant (it moves X), as good
as randomly assigned given the controls, and affects Y only through X (exclusion). Only
relevance is testable. With heterogeneous effects and a binary instrument and treatment,
2SLS estimates the average effect on compliers (LATE), not on everybody.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from linearmodels.iv import IV2SLS, IVGMM
from scipy import optimize, stats

from fin_econometrics.causal.did import _named
from fin_econometrics.regression.linear import RegressionResult, _fit
from fin_econometrics.utils.design import (
    Design,
    MissingPolicy,
    as_list,
    build_design,
    plain_dtypes,
    require_columns,
)
from fin_econometrics.utils.exceptions import (
    EstimationWarning,
    IdentificationWarning,
    SpecificationError,
)
from fin_econometrics.utils.results import EstimationResult, HypothesisTest, wald_test

IVCovariance = Literal["conventional", "HC1", "cluster"]


@dataclass(frozen=True)
class IVResult(EstimationResult):
    """Two-stage least squares estimates with their first stages."""

    endogenous: tuple[str, ...] = ()
    instruments: tuple[str, ...] = ()
    first_stage: dict[str, RegressionResult] = field(default_factory=dict, repr=False)
    residuals: pd.Series = field(default_factory=pd.Series, repr=False, compare=False)
    design: Design | None = field(default=None, repr=False, compare=False)

    @property
    def exogenous_formula(self) -> str:
        """Right-hand side containing the intercept and controls."""
        return str(self.spec["formula"]).split("~", 1)[1].strip()

    @property
    def _estimation_data(self) -> pd.DataFrame:
        assert self.design is not None
        return self.design.data

    def _ols(self, data: pd.DataFrame, formula: str) -> RegressionResult:
        """Auxiliary regression on the same sample with the same kind of errors."""
        assert self.design is not None
        with warnings.catch_warnings():
            # The few-clusters warning was already given when the model was estimated.
            warnings.simplefilter("ignore", EstimationWarning)
            return _auxiliary(
                self.design, data, formula, self.spec["cov_type"], self.spec["cluster"]
            )

    def _single_endogenous(self) -> str:
        if len(self.endogenous) != 1:
            raise SpecificationError(
                "this diagnostic is only available for one endogenous regressor"
            )
        return self.endogenous[0]


def _auxiliary(
    design: Design,
    data: pd.DataFrame,
    formula: str,
    cov_type: IVCovariance = "conventional",
    cluster: list[str] | None = None,
) -> RegressionResult:
    """OLS that can see the functions the user's formula refers to."""
    return _fit(data, formula, None, cov_type, cluster, None, "raise", design.environment)


def iv_2sls(
    data: pd.DataFrame,
    formula: str,
    *,
    endogenous: str | Sequence[str],
    instruments: str | Sequence[str],
    cov_type: IVCovariance = "HC1",
    cluster: str | Sequence[str] | None = None,
    missing: MissingPolicy = "drop",
) -> IVResult:
    r"""Two-stage least squares.

    .. math::
        y = x\beta + w'\gamma + u, \qquad x = z'\pi + w'\delta + v

    Parameters
    ----------
    data
        One row per observation.
    formula
        Outcome and exogenous controls, for example ``"investment ~ size + C(industry)"``;
        ``"y ~ 1"`` without controls.
    endogenous, instruments
        Column names. At least as many instruments as endogenous regressors are needed.
    cov_type, cluster
        ``"conventional"``, ``"HC1"`` or clustered standard errors. The first stages and
        all diagnostics use the same choice.
    missing
        ``"drop"`` (with a warning) or ``"raise"``.

    Returns
    -------
    IVResult
        ``native`` is the linearmodels result. R-squared is omitted because it has no
        useful interpretation for 2SLS.

    Warns
    -----
    IdentificationWarning
        If instruments are weak by the criterion in :func:`weak_instrument_test`. The
        t-tests are then unreliable; use :func:`anderson_rubin`.
    """
    x_names, z_names = as_list(endogenous), as_list(instruments)
    if not x_names or not z_names:
        raise SpecificationError("name at least one endogenous regressor and one instrument")
    if len(z_names) < len(x_names):
        raise SpecificationError(
            f"not identified: {len(z_names)} instruments for {len(x_names)} endogenous regressors"
        )
    if set(x_names) & set(z_names):
        raise SpecificationError("a variable cannot be both endogenous and an instrument")
    if cov_type not in ("conventional", "HC1", "cluster"):
        raise SpecificationError(f"unknown cov_type {cov_type!r}")
    clusters = as_list(cluster)
    if clusters:
        cov_type = "cluster"
    elif cov_type == "cluster":
        raise SpecificationError("cov_type='cluster' needs the cluster argument")

    require_columns(data, [*x_names, *z_names])
    numeric = plain_dtypes(data[[*x_names, *z_names]]).astype(float)
    design = build_design(
        data.assign(**{str(name): numeric[name] for name in numeric}),
        formula,
        also_required=[*x_names, *z_names, *clusters],
        missing=missing,
        caller_depth=2,
    )
    frame = design.data
    W = design.X.set_axis(frame.index, axis=0)
    y = design.y.set_axis(frame.index, axis=0)
    X, Z = frame[x_names], frame[z_names]
    # Checks collinearity of the instruments with the controls and with each other.
    controls = formula.split("~", 1)[1]
    _auxiliary(design, frame, f"{_named([x_names[0]])} ~ {controls} + {_named(z_names)}")

    name = {"conventional": "unadjusted", "HC1": "robust", "cluster": "clustered"}[cov_type]
    options: dict[str, Any] = {}
    description = {
        "conventional": "conventional (homoskedastic, uncorrelated errors)",
        "HC1": "heteroskedasticity-robust (HC1)",
    }.get(cov_type, "")
    if clusters:
        options["clusters"] = _cluster_codes(frame, clusters)
        counts = options["clusters"].nunique()
        description = "clustered by " + " and ".join(f"{n} (G={g})" for n, g in counts.items())
        degrees = float(counts.min() - 1)
    native = IV2SLS(y, W, X, Z).fit(cov_type=name, debiased=True, **options)
    if not clusters:
        degrees = float(native.df_resid)

    result = IVResult(
        estimator="2SLS",
        dependent=formula.split("~")[0].strip(),
        params=native.params.rename("coef"),
        cov=native.cov,
        nobs=int(native.nobs),
        cov_description=description,
        df_inference=degrees,
        fit_stats={"rmse": float(np.sqrt(native.s2))},
        spec={
            "formula": formula,
            "endogenous": x_names,
            "instruments": z_names,
            "cov_type": cov_type,
            "cluster": clusters or None,
            "missing": missing,
        },
        sample=design.sample,
        notes=("validity of the instruments (exogeneity and exclusion) is assumed, not tested",),
        native=native,
        endogenous=tuple(x_names),
        instruments=tuple(z_names),
        residuals=pd.Series(np.asarray(native.resids), frame.index, name="residual"),
        design=design,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", EstimationWarning)
        first_stage = {
            x: _auxiliary(
                design,
                frame,
                f"{_named([x])} ~ {result.exogenous_formula} + {_named(z_names)}",
                cov_type,
                clusters or None,
            )
            for x in x_names
        }
    for message in dict.fromkeys(str(w.message) for w in caught):
        warnings.warn(message, EstimationWarning, stacklevel=2)
        result = replace(result, notes=(*result.notes, message))
    result = replace(result, first_stage=first_stage)
    if len(x_names) > 1:
        return result

    strength = weak_instrument_test(result)
    stats_ = {**result.fit_stats, "first_stage_f": strength.statistic}
    notes = list(result.notes)
    if strength.statistic < strength.critical_values["bias 10%"]:
        notes.append(
            f"weak instruments cannot be ruled out: effective F = {strength.statistic:.1f} is "
            f"below {strength.critical_values['bias 10%']:.1f}; report causal.anderson_rubin"
        )
        warnings.warn(notes[-1], IdentificationWarning, stacklevel=2)
    return replace(result, fit_stats=stats_, notes=tuple(notes))


def _cluster_codes(frame: pd.DataFrame, clusters: list[str]) -> pd.DataFrame:
    codes = {name: pd.factorize(frame[name])[0] for name in clusters}
    return pd.DataFrame(codes, index=frame.index)


def _instrument_names(result: IVResult) -> list[str]:
    """Names of the instruments as they appear in the auxiliary regressions."""
    return [_named([name]) for name in result.instruments]


def _instrument_cross_product(result: IVResult) -> np.ndarray:
    """Cross product of the instruments after partialling out the controls."""
    assert result.design is not None
    W = result.design.X.to_numpy()
    Z = result._estimation_data[list(result.instruments)].to_numpy(dtype=float)
    residual = Z - W @ np.linalg.lstsq(W, Z, rcond=None)[0]
    return np.asarray(residual.T @ residual)


def first_stage_summary(result: IVResult) -> pd.DataFrame:
    """Partial F statistic and partial R-squared of the instruments, per first stage.

    With several endogenous regressors every partial F can be large although the model is
    not identified, for example when one instrument drives all of them.
    """
    assert result.design is not None
    names = _instrument_names(result)
    rows = {}
    for x, stage in result.first_stage.items():
        test = wald_test(stage, names, use_f=True)
        restricted = (
            _auxiliary(
                result.design,
                result._estimation_data,
                f"{_named([x])} ~ {result.exogenous_formula}",
            )
            if result.exogenous_formula != "0"
            else None
        )
        full = float(stage.native.ssr)
        base = float(restricted.native.ssr) if restricted else float(stage.native.uncentered_tss)
        rows[x] = {
            "partial_f": test.statistic,
            "pvalue": test.pvalue,
            "partial_r2": 1 - full / base,
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("endogenous")


def weak_instrument_test(result: IVResult) -> HypothesisTest:
    r"""Effective F statistic of Montiel Olea and Pflueger (2013).

    .. math:: F_{eff} = \frac{\hat\pi' Q \hat\pi}{\operatorname{tr}(\hat V_\pi Q)}

    where Q is the cross product of the instruments net of controls and
    :math:`\hat V_\pi` the covariance of the first-stage coefficients. It remains valid
    with heteroskedastic, serially correlated or clustered errors, unlike the
    homoskedastic first-stage F, and equals the robust F with one instrument.

    The critical values bound the worst-case bias of 2SLS at 5%, 10% or 20% of the
    benchmark, with 5% significance, using the conservative (simplified) procedure of the
    paper. With one instrument the 10% value is 23.1, well above the popular rule of 10.
    """
    x = result._single_endogenous()
    stage = result.first_stage[x]
    names = _instrument_names(result)
    pi = stage.params[names].to_numpy()
    V = stage.cov.loc[names, names].to_numpy()
    Q = _instrument_cross_product(result)
    scale = float(np.trace(V @ Q))
    statistic = float(pi @ Q @ pi) / scale

    eigenvalues, vectors = np.linalg.eigh(Q)
    root = vectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0))) @ vectors.T
    W = root @ V @ root / scale
    largest = float(np.linalg.eigvalsh(W).max())

    def critical(bias: float) -> tuple[float, float]:
        shift = 1 / bias
        effective = (1 + 2 * shift) / (float(np.trace(W @ W)) + 2 * shift * largest)
        value = stats.ncx2.ppf(0.95, effective, effective * shift) / effective
        return float(value), effective

    values = {f"bias {bias:.0%}": critical(bias)[0] for bias in (0.05, 0.1, 0.2)}
    _, dof = critical(0.1)
    pvalue = float(stats.ncx2.sf(statistic * dof, dof, dof * 10))
    return HypothesisTest(
        name="Effective first-stage F (Montiel Olea-Pflueger)",
        statistic=statistic,
        pvalue=pvalue,
        null="instruments are weak: worst-case bias above 10% of the benchmark",
        alternative="instruments are strong",
        distribution=f"scaled noncentral chi2({dof:.2f})",
        critical_values=values,
        notes=(
            "selecting specifications by this statistic distorts inference; report the "
            "Anderson-Rubin set in any case (Andrews, Stock and Sun, 2019)",
        ),
    )


@dataclass(frozen=True)
class AndersonRubinResult:
    """Weak-instrument-robust inference on the coefficient of the endogenous regressor.

    ``intervals`` is the confidence set. It may be unbounded (the data say little about
    the effect), consist of several pieces, or be empty (with several instruments, when
    the overidentifying restrictions fail).
    """

    test: HypothesisTest
    intervals: tuple[tuple[float, float], ...]
    level: float

    @property
    def bounded(self) -> bool:
        """Whether the confidence set is a bounded set."""
        return all(np.isfinite(bound) for interval in self.intervals for bound in interval)

    def contains(self, value: float) -> bool:
        """Whether ``value`` lies in the confidence set."""
        return any(low <= value <= high for low, high in self.intervals)

    def __str__(self) -> str:
        pieces = " or ".join(f"[{low:.4g}, {high:.4g}]" for low, high in self.intervals)
        return f"Anderson-Rubin {self.level:.0%} confidence set: {pieces or 'empty'}"


def anderson_rubin(
    result: IVResult, *, null_value: float = 0.0, level: float = 0.95
) -> AndersonRubinResult:
    r"""Anderson-Rubin (1949) test and confidence set, valid however weak the instruments.

    Under :math:`\beta=\beta_0` and valid instruments, :math:`y - x\beta_0` is unrelated to
    the instruments given the controls. The confidence set collects all :math:`\beta_0`
    that this test does not reject. The search covers the entire real line. With one
    instrument the test is efficient; with several it also rejects when the
    overidentifying restrictions fail.
    """
    x = result._single_endogenous()
    if not 0 < level < 1:
        raise SpecificationError("level must lie between 0 and 1")
    assert result.design is not None
    names = _instrument_names(result)
    frame = result._estimation_data
    formula = f"ar_outcome_ ~ {result.exogenous_formula} + {_named(result.instruments)}"

    def auxiliary(beta: float) -> RegressionResult:
        outcome = result.design.y.to_numpy() - beta * frame[x].to_numpy(dtype=float)  # type: ignore[union-attr]
        return result._ols(frame.assign(ar_outcome_=outcome), formula)

    test = wald_test(auxiliary(null_value), names, use_f=True)
    test = replace(
        test,
        name="Anderson-Rubin test",
        null=f"the coefficient of {x} is {null_value:g} and the instruments are valid",
        alternative=f"the coefficient of {x} differs from {null_value:g}",
    )

    # Coefficients are linear and their covariance quadratic in beta, so three
    # regressions determine the statistic for every beta = center + scale * u.
    center, scale = float(result.params[x]), float(result.std_errors[x])
    middle, right, left = (auxiliary(center + scale * u) for u in (0.0, 1.0, -1.0))
    g0 = middle.params[names].to_numpy()
    g1 = (right.params[names] - left.params[names]).to_numpy() / 2
    V0, Vr, Vl = (r.cov.loc[names, names].to_numpy() for r in (middle, right, left))
    linear, square = (Vr - Vl) / 2, (Vr + Vl) / 2 - V0
    df = middle.df_inference
    assert df is not None
    threshold = float(stats.f.ppf(level, len(names), df))

    def excess(angle: float) -> float:
        # Multiplying through by cos(angle) keeps everything finite as beta grows.
        c, s = np.cos(angle), np.sin(angle)
        g = c * g0 + s * g1
        V = c * c * V0 + c * s * linear + s * s * square
        return float(g @ np.linalg.solve(V, g)) / len(names) - threshold

    # Units of the instruments cancel in the statistic but could make V look singular.
    unit = np.sqrt(np.diag(V0))
    g0, g1 = g0 / unit, g1 / unit
    V0, linear, square = (V / np.outer(unit, unit) for V in (V0, linear, square))
    grid = np.linspace(-np.pi / 2, np.pi / 2, 4001)
    values = np.array([excess(angle) for angle in grid])
    inside = values <= 0
    crossings = [
        float(optimize.brentq(excess, grid[i], grid[i + 1], xtol=1e-14))
        for i in np.flatnonzero(inside[1:] != inside[:-1])
    ]
    bounds = [center + scale * float(np.tan(angle)) for angle in crossings]
    if inside[0]:
        bounds.insert(0, -np.inf)
    if inside[-1]:
        bounds.append(np.inf)
    intervals = tuple(zip(bounds[::2], bounds[1::2], strict=True))
    return AndersonRubinResult(test, intervals, level)


def overidentification_test(result: IVResult) -> HypothesisTest:
    """Test the overidentifying restrictions: Sargan, or Hansen J with robust errors.

    It asks whether different instruments give the same answer. It has no power if all
    instruments are invalid in the same way, and with heterogeneous effects valid
    instruments may legitimately disagree. Not rejecting never proves exogeneity.
    """
    excess = len(result.instruments) - len(result.endogenous)
    if excess == 0:
        raise SpecificationError("the model is exactly identified: nothing can be tested")
    if result.spec["cov_type"] == "conventional":
        name, native = "Sargan test", result.native.sargan
    else:
        name, native = "Hansen J test", _hansen_j(result)
    return HypothesisTest(
        name=name,
        statistic=float(native.stat),
        pvalue=float(native.pval),
        null="all instruments are valid and identify the same effect",
        alternative="at least one restriction fails",
        distribution=f"chi2({excess})",
        notes=("not rejecting does not establish that the instruments are valid",),
        native=native,
    )


def _hansen_j(result: IVResult) -> Any:
    """Minimised two-step GMM criterion with weights matching the chosen errors."""
    assert result.design is not None
    frame = result._estimation_data
    options: dict[str, Any] = {"weight_type": "robust"}
    if result.spec["cluster"]:
        codes = _cluster_codes(frame, result.spec["cluster"])
        if codes.shape[1] > 1:
            raise SpecificationError("Hansen's J supports one cluster dimension")
        options = {"weight_type": "clustered", "clusters": codes.to_numpy()}
    model = IVGMM(
        result.design.y.set_axis(frame.index),
        result.design.X.set_axis(frame.index),
        frame[list(result.endogenous)].astype(float),
        frame[list(result.instruments)].astype(float),
        **options,
    )
    return model.fit().j_stat


def endogeneity_test(result: IVResult) -> HypothesisTest:
    """Regression-based Durbin-Wu-Hausman test of whether OLS is consistent.

    First-stage residuals are added to the OLS regression; if the regressors are
    exogenous their coefficients are zero. The test assumes valid, strong instruments:
    with weak ones it has little power, so not rejecting does not justify OLS.
    """
    names = [f"first_stage_residual_{j}" for j in range(len(result.endogenous))]
    frame = result._estimation_data.assign(
        **{
            name: np.asarray(result.first_stage[x].residuals)
            for name, x in zip(names, result.endogenous, strict=True)
        }
    )
    outcome = str(result.spec["formula"]).split("~", 1)[0].strip()
    formula = (
        f"{outcome} ~ {result.exogenous_formula} + {_named(result.endogenous)} + {_named(names)}"
    )
    return replace(
        wald_test(result._ols(frame, formula), names, use_f=True),
        name="Durbin-Wu-Hausman test (control function)",
        null=f"{', '.join(result.endogenous)} exogenous, so OLS is consistent",
        alternative="OLS is inconsistent",
        notes=("assumes that the instruments are valid and strong",),
    )
