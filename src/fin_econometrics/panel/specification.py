"""Specification tests for panel models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from fin_econometrics.panel.models import PanelResult, _prepare, random_effects
from fin_econometrics.utils.design import MissingPolicy
from fin_econometrics.utils.exceptions import SpecificationError
from fin_econometrics.utils.results import HypothesisTest, wald_test

_INTERPRETATION = (
    "not a model-selection rule: failing to reject may reflect low power, and rejection "
    "does not show that fixed effects are free of other biases"
)


def hausman_test(fixed: PanelResult, random: PanelResult) -> HypothesisTest:
    r"""Classical Hausman test of random against fixed effects.

    .. math::
        H = (\hat\beta_{FE}-\hat\beta_{RE})'
            [V_{FE}-V_{RE}]^{-1}(\hat\beta_{FE}-\hat\beta_{RE}) \sim \chi^2_k

    The variance formula holds only if random effects is fully efficient under the null,
    which requires homoskedastic, serially uncorrelated errors. Both models must therefore
    be estimated with ``cov_type="conventional"``. For clustered data use
    :func:`mundlak_test`. If the variance difference is not positive definite the
    statistic is meaningless and an error is raised instead.
    """
    for model, expected in ((fixed, "Entity FE"), (random, "Random effects")):
        if model.estimator != expected:
            raise SpecificationError(f"expected a model of type {expected}, got {model.estimator}")
        if model.spec["cov_type"] != "conventional":
            raise SpecificationError(
                "the classical Hausman test requires cov_type='conventional' for both models; "
                "use mundlak_test for a version that is robust to clustering"
            )
    if fixed.nobs != random.nobs or fixed.dependent != random.dependent:
        raise SpecificationError("both models must use the same sample and dependent variable")
    names = [name for name in fixed.params.index if name in random.params.index]
    if not names:
        raise SpecificationError("the models share no coefficients")
    gap = (fixed.params[names] - random.params[names]).to_numpy()
    difference = (fixed.cov.loc[names, names] - random.cov.loc[names, names]).to_numpy()
    scale = np.sqrt(np.diag(fixed.cov.loc[names, names]))
    if np.linalg.eigvalsh(difference / np.outer(scale, scale)).min() <= 1e-10:
        raise SpecificationError(
            "V(FE) - V(RE) is not positive definite, so the Hausman statistic is undefined in "
            "this sample; use mundlak_test"
        )
    statistic = float(gap @ np.linalg.solve(difference, gap))
    return HypothesisTest(
        name="Hausman test",
        statistic=statistic,
        pvalue=float(stats.chi2.sf(statistic, len(names))),
        null="entity effects are uncorrelated with the regressors",
        alternative="they are correlated, so random effects is inconsistent",
        distribution=f"chi2({len(names)})",
        details={"coefficients compared": names},
        notes=(_INTERPRETATION,),
    )


def mundlak_test(
    data: pd.DataFrame,
    formula: str,
    *,
    entity: str,
    time: str,
    missing: MissingPolicy = "drop",
) -> HypothesisTest:
    """Mundlak's regression-based version of the Hausman test, robust to clustering.

    Entity means of the time-varying regressors are added to the random-effects model.
    Under the null their coefficients are zero. The test uses standard errors clustered by
    entity, so it stays valid with heteroskedasticity and serial correlation, and it works
    for unbalanced panels.
    """
    panel = _prepare(data, formula, entity, time, "cluster", None, missing, drop_intercept=False)
    X = panel.X.reset_index(drop=True)
    owner = panel.design.data[entity].to_numpy()
    means = X.groupby(owner).transform("mean")
    kept = X.copy()
    added: list[str] = []
    for position, name in enumerate(X.columns):
        candidate = means[name].rename(f"mean_{position}")
        # Time-invariant regressors equal their means, and in balanced panels the means of
        # period dummies are constant; both add nothing.
        trial = pd.concat([kept, candidate], axis=1)
        scaled = trial / np.linalg.norm(trial.to_numpy(), axis=0)
        if np.linalg.matrix_rank(scaled.to_numpy()) == trial.shape[1]:
            kept = trial
            added.append(str(candidate.name))
    if not added:
        raise SpecificationError("no regressor varies within entities")
    kept.columns = [f"x{j}" if c not in added else c for j, c in enumerate(kept.columns)]
    kept["y"] = panel.design.y.to_numpy()
    kept["entity"] = owner
    kept["time"] = panel.design.data[time].to_numpy()
    regressors = [name for name in kept.columns if name not in ("y", "entity", "time")]
    result = random_effects(kept, "y ~ 0 + " + " + ".join(regressors), entity="entity", time="time")
    test = wald_test(result, added)
    return HypothesisTest(
        name="Mundlak test (cluster-robust)",
        statistic=test.statistic,
        pvalue=test.pvalue,
        null="entity effects are uncorrelated with the regressors",
        alternative="they are correlated, so random effects is inconsistent",
        distribution=test.distribution,
        details={"entity means tested": [str(X.columns[int(n.split("_")[1])]) for n in added]},
        notes=(_INTERPRETATION,),
    )


def effects_f_test(fixed: PanelResult) -> HypothesisTest:
    """F test that all fixed effects are equal, so that pooled OLS would suffice.

    The test assumes independent, homoskedastic errors. It is nearly always rejected in
    firm panels and says nothing about whether the effects correlate with the regressors.
    """
    test = getattr(fixed.native, "f_pooled", None)
    if test is None:
        raise SpecificationError("the test needs a result from fixed_effects")
    return HypothesisTest(
        name="F test of fixed effects",
        statistic=float(test.stat),
        pvalue=float(test.pval),
        null="all effects are equal",
        alternative="effects differ",
        distribution=str(test.dist_name),
        notes=("assumes independent, homoskedastic errors",),
    )
