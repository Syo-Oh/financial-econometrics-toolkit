"""Result containers shared by all estimators and tests.

Estimators return an :class:`EstimationResult` (or a subclass) and hypothesis tests
return a :class:`HypothesisTest`. Both are thin: they put the numbers that every table
needs in one place and keep the object produced by the underlying library in
``native``, so nothing model-specific is hidden.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from fin_econometrics.utils.exceptions import SpecificationError

DEFAULT_STARS: tuple[tuple[float, str], ...] = ((0.01, "***"), (0.05, "**"), (0.10, "*"))


def significance_stars(pvalue: float, levels: Sequence[tuple[float, str]] = DEFAULT_STARS) -> str:
    """Return the star string for a p-value; missing p-values get no stars."""
    if not np.isfinite(pvalue):
        return ""
    for threshold, stars in sorted(levels):
        if pvalue < threshold:
            return stars
    return ""


@dataclass(frozen=True)
class SampleInfo:
    """How the estimation sample was obtained from the input data."""

    n_input: int
    n_used: int
    reasons: Mapping[str, int] = field(default_factory=dict)
    # Identifies the outcome values used, so that comparisons can insist on one sample.
    fingerprint: str = field(default="", repr=False, compare=False)

    def without(self, n_rows: int, reason: str) -> SampleInfo:
        """Return the record with ``n_rows`` further input rows that were not used."""
        return replace(
            self, n_input=self.n_input + n_rows, reasons={**self.reasons, reason: n_rows}
        )

    @property
    def n_dropped(self) -> int:
        """Number of input rows that did not enter the estimation."""
        return self.n_input - self.n_used

    def describe(self) -> str:
        """One-line description for summaries and table notes."""
        if self.n_dropped == 0:
            return f"{self.n_used} observations, none dropped"
        detail = "; ".join(f"{reason}: {count}" for reason, count in self.reasons.items())
        return (
            f"{self.n_used} of {self.n_input} observations used, "
            f"{self.n_dropped} dropped ({detail})"
        )


@dataclass(frozen=True)
class HypothesisTest:
    """Outcome of one hypothesis test, with its hypotheses spelled out."""

    name: str
    statistic: float
    pvalue: float
    null: str
    alternative: str
    distribution: str = ""
    critical_values: Mapping[str, float] = field(default_factory=dict)
    details: Mapping[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    native: Any = field(default=None, repr=False, compare=False)

    def rejects(self, alpha: float = 0.05) -> bool:
        """Whether the null is rejected at level ``alpha``."""
        if not np.isfinite(self.pvalue):
            raise SpecificationError(
                f"{self.name} has no finite p-value; compare the statistic with "
                "critical_values instead."
            )
        return bool(self.pvalue < alpha)

    def to_series(self) -> pd.Series:
        """Return the main fields as a Series, convenient for stacking tests."""
        return pd.Series(
            {
                "statistic": self.statistic,
                "pvalue": self.pvalue,
                "distribution": self.distribution,
                "null": self.null,
                "alternative": self.alternative,
            },
            name=self.name,
        )

    def summary(self, alpha: float = 0.05) -> str:
        """Readable multi-line summary."""
        lines = [
            self.name,
            f"  H0: {self.null}",
            f"  H1: {self.alternative}",
            f"  statistic = {self.statistic:.4f}"
            + (f"  [{self.distribution}]" if self.distribution else ""),
        ]
        if np.isfinite(self.pvalue):
            verdict = "reject H0" if self.rejects(alpha) else "do not reject H0"
            lines.append(f"  p-value   = {self.pvalue:.4f}  -> {verdict} at {alpha:.0%}")
        if self.critical_values:
            values = ", ".join(f"{k}: {v:.3f}" for k, v in self.critical_values.items())
            lines.append(f"  critical values: {values}")
        for key, value in self.details.items():
            shown = f"{value:.4g}" if isinstance(value, float) else value
            lines.append(f"  {key}: {shown}")
        lines += [f"  note: {note}" for note in self.notes]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def stack_tests(tests: Sequence[HypothesisTest]) -> pd.DataFrame:
    """Stack several tests into one table, one row per test."""
    return pd.DataFrame([test.to_series() for test in tests]).infer_objects()


@dataclass(frozen=True)
class EstimationResult:
    """Coefficients, inference and metadata of one estimated model.

    Attributes
    ----------
    estimator
        Short estimator name shown in tables, such as ``"OLS"``.
    dependent
        Name of the dependent variable.
    params, cov
        Point estimates and their estimated covariance matrix.
    nobs
        Observations used in estimation.
    cov_description
        Which standard errors these are, in words.
    df_inference
        Degrees of freedom of the t distribution used for p-values and confidence
        intervals; ``None`` means the standard normal.
    fit_stats
        Goodness-of-fit numbers that exist for this estimator.
    spec
        Everything needed to repeat the estimation.
    sample
        How many rows were used and why others were not.
    notes
        Warnings that belong next to the numbers in any report.
    native
        Result object of the underlying library.
    """

    estimator: str
    dependent: str
    params: pd.Series
    cov: pd.DataFrame
    nobs: int
    cov_description: str
    df_inference: float | None
    fit_stats: Mapping[str, float]
    spec: Mapping[str, Any]
    sample: SampleInfo
    notes: tuple[str, ...] = ()
    native: Any = field(default=None, repr=False, compare=False)

    @property
    def std_errors(self) -> pd.Series:
        """Standard errors, the square root of the diagonal of ``cov``."""
        variance = pd.Series(np.diag(self.cov), index=self.params.index, name="std_error")
        # Two-way clustering can give a negative variance, for which no error exists.
        return np.sqrt(variance.where(variance >= 0))

    @property
    def statistics(self) -> pd.Series:
        """Ratios of estimates to standard errors."""
        return (self.params / self.std_errors).rename("statistic")

    @property
    def pvalues(self) -> pd.Series:
        """Two-sided p-values for the null that each coefficient is zero."""
        values = 2 * self._distribution().sf(np.abs(self.statistics))
        return pd.Series(values, index=self.params.index, name="pvalue")

    def _distribution(self) -> Any:
        return stats.norm() if self.df_inference is None else stats.t(self.df_inference)

    def conf_int(self, level: float = 0.95) -> pd.DataFrame:
        """Confidence intervals at the given coverage level."""
        if not 0 < level < 1:
            raise SpecificationError(f"level must be in (0, 1), got {level}")
        critical = self._distribution().ppf(0.5 + level / 2)
        half_width = critical * self.std_errors
        return pd.DataFrame({"lower": self.params - half_width, "upper": self.params + half_width})

    def coef_table(self, level: float = 0.95) -> pd.DataFrame:
        """Return estimates, standard errors, statistics, p-values and intervals."""
        return pd.concat(
            [
                self.params.rename("coef"),
                self.std_errors,
                self.statistics,
                self.pvalues,
                self.conf_int(level),
            ],
            axis=1,
        )

    def summary(self, level: float = 0.95) -> str:
        """Readable text summary. The library's own summary is in ``native``."""
        reference = "z" if self.df_inference is None else f"t({self.df_inference:g})"
        lines = [
            f"{self.estimator}: {self.dependent}",
            f"Standard errors: {self.cov_description}; inference: {reference}",
            f"Sample: {self.sample.describe()}",
            "",
            self.coef_table(level).to_string(float_format=lambda v: f"{v:.4f}"),
            "",
            "  ".join(f"{key}={value:.4g}" for key, value in self.fit_stats.items()),
        ]
        lines += [f"Note: {note}" for note in self.notes]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def wald_test(
    result: EstimationResult,
    restrictions: str | Sequence[str] | Mapping[str, float],
    *,
    use_f: bool | None = None,
) -> HypothesisTest:
    r"""Wald test of linear restrictions :math:`R\beta = q` on any estimated model.

    The statistic uses the covariance matrix stored in ``result``, so it inherits
    whatever robustness was requested at estimation time.

    Parameters
    ----------
    result
        Any :class:`EstimationResult`.
    restrictions
        A string such as ``"x1 = x2, x3 = 0"``, a list of coefficient names that are
        jointly zero, or a mapping from names to hypothesised values.
    use_f
        Report the F version. Defaults to F when the model uses t inference.
    """
    names = list(result.params.index)
    if isinstance(restrictions, str):
        from patsy import DesignInfo, PatsyError

        try:
            constraint = DesignInfo(names).linear_constraint(restrictions)
        except PatsyError as error:
            raise SpecificationError(f"cannot parse {restrictions!r}: {error}") from error
        matrix, constants = np.asarray(constraint.coefs), np.asarray(constraint.constants).ravel()
        label = restrictions
    else:
        targets = (
            dict(restrictions)
            if isinstance(restrictions, Mapping)
            else dict.fromkeys(restrictions, 0.0)
        )
        unknown = [name for name in targets if name not in names]
        if unknown or not targets:
            raise SpecificationError(f"unknown coefficients {unknown}; available: {names}")
        matrix = np.array([[float(name == target) for name in names] for target in targets])
        constants = np.array(list(targets.values()), dtype=float)
        label = ", ".join(f"{name} = {value:g}" for name, value in targets.items())

    n_restrictions = matrix.shape[0]
    size = np.linalg.norm(matrix, axis=1)
    if (size == 0).any() or np.linalg.matrix_rank(matrix / size[:, None]) < n_restrictions:
        raise SpecificationError(f"the restrictions are redundant: {label}")
    gap = matrix @ result.params.to_numpy() - constants
    middle = matrix @ result.cov.to_numpy() @ matrix.T
    # Work with correlations: variables in very different units are not a singularity.
    deviation = np.sqrt(np.diag(middle).clip(min=0))
    singular = not np.isfinite(middle).all() or (deviation == 0).any()
    if not singular:
        middle = middle / np.outer(deviation, deviation)
        gap = gap / deviation
        singular = bool(np.linalg.matrix_rank(middle, hermitian=True) < n_restrictions)
    if singular:
        raise SpecificationError(
            "the covariance matrix of the restrictions is singular. With clustered "
            "errors this happens when restrictions outnumber clusters minus one."
        )
    chi2 = float(gap @ np.linalg.solve(middle, gap))

    if use_f is None:
        use_f = result.df_inference is not None
    if use_f:
        if result.df_inference is None:
            raise SpecificationError("an F test needs a model estimated with t inference")
        statistic = chi2 / n_restrictions
        pvalue = float(stats.f.sf(statistic, n_restrictions, result.df_inference))
        distribution = f"F({n_restrictions}, {result.df_inference:g})"
    else:
        statistic = chi2
        pvalue = float(stats.chi2.sf(chi2, n_restrictions))
        distribution = f"chi2({n_restrictions})"
    return HypothesisTest(
        name="Wald test",
        statistic=statistic,
        pvalue=pvalue,
        null=label,
        alternative="at least one restriction fails",
        distribution=distribution,
        details={"covariance": result.cov_description},
    )
