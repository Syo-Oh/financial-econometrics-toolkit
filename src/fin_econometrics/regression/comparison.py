"""Comparing models by information criteria and by tests of nested hypotheses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from fin_econometrics.utils.exceptions import SpecificationError
from fin_econometrics.utils.results import EstimationResult, HypothesisTest

# Largest relative residual norm accepted as "inside the column space".
_SPAN_TOLERANCE = 1e-8


def compare_models(
    models: Mapping[str, EstimationResult] | Sequence[EstimationResult],
) -> pd.DataFrame:
    """Return the fit statistics of several models side by side.

    Information criteria and log-likelihoods are comparable only for the same dependent
    variable and the same observations, so differing samples are an error here.
    """
    named = _named(models)
    samples = {(model.dependent, model.nobs, model.sample.fingerprint) for model in named.values()}
    if len(samples) > 1:
        raise SpecificationError(
            "the models differ in the dependent variable or the observations used, so their "
            "information criteria are not comparable. Estimate them on a common sample."
        )
    rows = {
        name: {"estimator": model.estimator, "nobs": model.nobs, "k": len(model.params)}
        | dict(model.fit_stats)
        for name, model in named.items()
    }
    return pd.DataFrame(rows).T.infer_objects()


def _named(
    models: Mapping[str, EstimationResult] | Sequence[EstimationResult],
) -> dict[str, EstimationResult]:
    if isinstance(models, Mapping):
        return dict(models)
    return {f"({position})": model for position, model in enumerate(models, start=1)}


def likelihood_ratio_test(
    restricted: EstimationResult, unrestricted: EstimationResult
) -> HypothesisTest:
    r"""Likelihood-ratio test :math:`LR = 2(\ell_u - \ell_r)` of nested models.

    The test relies on the likelihood being correct. With heteroskedastic or clustered
    errors use :func:`fin_econometrics.utils.wald_test` with robust covariance instead.
    """
    df = _check_nested(restricted, unrestricted)
    for model in (restricted, unrestricted):
        if "loglik" not in model.fit_stats:
            raise SpecificationError(f"{model.estimator} has no log-likelihood")
    statistic = 2 * (unrestricted.fit_stats["loglik"] - restricted.fit_stats["loglik"])
    if statistic < -1e-6:
        raise SpecificationError(
            "the restricted model has the higher likelihood; the models are not nested or an "
            "optimiser stopped early"
        )
    return HypothesisTest(
        name="Likelihood-ratio test",
        statistic=max(statistic, 0.0),
        pvalue=float(stats.chi2.sf(max(statistic, 0.0), df)),
        null="the restricted model is adequate",
        alternative="the additional parameters improve the likelihood",
        distribution=f"chi2({df})",
        notes=("not robust to heteroskedasticity or dependence",),
    )


def f_test_nested(restricted: EstimationResult, unrestricted: EstimationResult) -> HypothesisTest:
    r"""Classical F test comparing residual sums of squares of nested OLS models.

    Equivalent to the Wald F test with conventional standard errors, and like it only
    valid for homoskedastic, uncorrelated errors.
    """
    df = _check_nested(restricted, unrestricted)
    if not (hasattr(restricted.native, "ssr") and hasattr(unrestricted.native, "ssr")):
        raise SpecificationError("the F test needs two models from regression.ols")
    df_resid = float(unrestricted.native.df_resid)
    scale = unrestricted.native.ssr / df_resid
    statistic = float((restricted.native.ssr - unrestricted.native.ssr) / df / scale)
    return HypothesisTest(
        name="F test of nested models",
        statistic=statistic,
        pvalue=float(stats.f.sf(statistic, df, df_resid)),
        null="the restricted model is adequate",
        alternative="the additional regressors have non-zero coefficients",
        distribution=f"F({df}, {df_resid:g})",
        notes=("valid only for homoskedastic, uncorrelated errors",),
    )


def _check_nested(restricted: EstimationResult, unrestricted: EstimationResult) -> int:
    """Verify nesting as far as the models allow and return the number of restrictions."""
    if restricted.dependent != unrestricted.dependent or restricted.nobs != unrestricted.nobs:
        raise SpecificationError("both models must use the same dependent variable and sample")
    if restricted.sample.fingerprint != unrestricted.sample.fingerprint:
        raise SpecificationError("the models use different observations of the same sample size")
    effects = [
        tuple(bool(model.spec.get(name)) for name in ("entity_effects", "time_effects"))
        for model in (restricted, unrestricted)
    ]
    if effects[0] != effects[1]:
        raise SpecificationError(
            "the models absorb different fixed effects, which this test would not count as "
            "parameters; see panel.effects_f_test"
        )
    df = len(unrestricted.params) - len(restricted.params)
    if df <= 0:
        raise SpecificationError("the unrestricted model must have more parameters")
    small = getattr(getattr(restricted.native, "model", None), "exog", None)
    large = getattr(getattr(unrestricted.native, "model", None), "exog", None)
    if isinstance(small, np.ndarray) and isinstance(large, np.ndarray):
        projection = large @ np.linalg.lstsq(large, small, rcond=None)[0]
        gap = np.linalg.norm(small - projection) / np.linalg.norm(small)
        if gap > _SPAN_TOLERANCE:
            raise SpecificationError(
                "the models are not nested: some regressors of the restricted model are not "
                "in the unrestricted one, or the samples differ"
            )
    return df
