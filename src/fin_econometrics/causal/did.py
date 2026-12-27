r"""Difference-in-differences and dynamic event-study regressions.

Identification rests on **parallel trends**: without treatment, average outcomes of the
treated would have moved like those of the controls. The assumption concerns an
unobserved counterfactual, so it can be made plausible but never verified. It also
requires no anticipation of treatment and no spillovers to the controls.
"""

from __future__ import annotations

import keyword
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from fin_econometrics.panel.models import PanelResult, fixed_effects
from fin_econometrics.panel.transform import within_transform
from fin_econometrics.regression.linear import RegressionResult, ols
from fin_econometrics.utils.design import as_list, require_columns
from fin_econometrics.utils.exceptions import (
    DataError,
    DataHandlingWarning,
    IdentificationWarning,
    SpecificationError,
)
from fin_econometrics.utils.periods import calendar_code
from fin_econometrics.utils.results import HypothesisTest, wald_test

_STAGGERED_NOTE = (
    "treatment starts at different dates: two-way fixed effects also uses already treated "
    "units as controls and is biased when effects vary across cohorts or over time "
    "(Goodman-Bacon, 2021). Compare with causal.callaway_santanna"
)


@dataclass(frozen=True)
class TreatmentDesign:
    """Timing of an absorbing binary treatment."""

    cohorts: pd.Series
    n_never_treated: int
    n_always_treated: int

    @property
    def staggered(self) -> bool:
        """Whether units adopt treatment at different dates."""
        return len(self.cohorts) > 1


def _check_binary(data: pd.DataFrame, column: str) -> None:
    values = set(data[column].dropna().unique())
    if not values <= {0, 1}:
        raise DataError(f"{column!r} must contain only 0 and 1, found {sorted(values)[:5]}")
    if len(values) < 2:
        raise DataError(f"{column!r} does not vary")


def _named(formula_parts: Sequence[str]) -> str:
    """Join column names into a formula, quoting names that Python cannot parse."""
    return " + ".join(
        name if name.isidentifier() and not keyword.iskeyword(name) else f"Q({name!r})"
        for name in formula_parts
    )


def _require_counter(data: pd.DataFrame, time: str) -> None:
    """Refuse periods that cannot be told apart from the code 0 for "never treated"."""
    if not pd.api.types.is_numeric_dtype(data[time]):
        raise DataError(
            f"{time!r} must be an integer period, because 0 marks never-treated units; convert "
            "dates first, for example with data[time].dt.year"
        )
    if data[time].min() <= 0:
        raise DataError(
            f"{time!r} must be positive, because 0 marks never-treated units; add a constant to "
            "all periods"
        )
    if calendar_code(data[time].dropna().to_numpy()) in ("month", "day"):
        raise DataError(
            f"{time!r} holds codes such as {data[time].iloc[0]}, whose differences are not "
            "numbers of periods; number the periods consecutively, for example with "
            "year * 12 + month"
        )


def _treatment_start(data: pd.DataFrame, treatment: str, entity: str, time: str) -> pd.Series:
    """First treated period of each row's entity; missing for never-treated entities."""
    require_columns(data, [treatment, entity, time])
    _check_binary(data, treatment)
    if data[[treatment, entity, time]].isna().any(axis=None):
        raise DataError("treatment and identifiers must be complete")
    ordered = data.sort_values([entity, time])
    if (ordered.groupby(entity)[treatment].diff() < 0).any():
        raise SpecificationError(
            "some units leave treatment. These estimators assume absorbing treatment; "
            "reversible treatments need other methods (de Chaisemartin and D'Haultfoeuille, 2020)"
        )
    start = data[data[treatment] == 1].groupby(entity)[time].min()
    return data[entity].map(start).rename("first_treated")


def first_treatment_period(
    data: pd.DataFrame, treatment: str, *, entity: str, time: str
) -> pd.Series:
    """First treated period of each row's entity, with 0 for never-treated entities.

    Because 0 is reserved, periods must be positive integers such as years. Raises an
    error if a unit leaves treatment, because the estimators in this module assume that
    treatment is absorbing. A unit treated in every period gets the first sample period,
    although its treatment may have begun earlier.
    """
    start = _treatment_start(data, treatment, entity, time)
    _require_counter(data, time)
    return start.fillna(0).astype(data[time].dtype)


def describe_treatment(
    data: pd.DataFrame, first_treated: str, *, entity: str, time: str
) -> TreatmentDesign:
    """Count cohorts, never-treated and always-treated units.

    Units first treated after the last period of the sample count as never treated.
    """
    require_columns(data, [first_treated, entity, time])
    _require_counter(data, time)
    if data[first_treated].isna().any():
        raise DataError(f"{first_treated!r} has missing values; code never-treated units as 0")
    by_unit = data.groupby(entity)[first_treated]
    if (by_unit.min() != by_unit.max()).any():
        raise DataError(f"{first_treated!r} must be constant within {entity!r}")
    start = by_unit.first()
    return _design(start.where(start != 0), data[time])


def _design(start: pd.Series, periods: pd.Series) -> TreatmentDesign:
    """Classify units by their first treated period, which is missing if there is none."""
    earliest, latest = periods.min(), periods.max()
    never = start.isna() | (start > latest)
    always = ~never & (start <= earliest)
    cohorts = start[~never & ~always].value_counts().sort_index().rename("units")
    return TreatmentDesign(cohorts, int(never.sum()), int(always.sum()))


def did_two_by_two(
    data: pd.DataFrame,
    outcome: str,
    *,
    group: str,
    post: str,
    controls: str | Sequence[str] = (),
    cluster: str | Sequence[str] | None = None,
) -> RegressionResult:
    r"""Classical two-group, two-period difference-in-differences.

    .. math::
        y = \beta_0 + \beta_1\,group + \beta_2\,post + \delta\,(group\times post) + \varepsilon

    Without controls :math:`\hat\delta` equals
    :math:`(\bar y_{T,post}-\bar y_{T,pre})-(\bar y_{C,post}-\bar y_{C,pre})` and estimates
    the average effect on the treated under parallel trends. It is the coefficient
    ``did`` in the result.

    Parameters
    ----------
    data
        One row per unit and period, or repeated cross-sections.
    outcome
        Outcome column.
    group, post
        Binary indicators of the treated group and the period after treatment.
    controls
        Covariates. They must not be affected by the treatment.
    cluster
        Level at which treatment was assigned. Without it errors are only robust to
        heteroskedasticity, which understates uncertainty if units are observed
        repeatedly (Bertrand, Duflo and Mullainathan, 2004).
    """
    extra = as_list(controls)
    require_columns(data, [outcome, group, post, *extra, *as_list(cluster)])
    _check_binary(data, group)
    _check_binary(data, post)
    if len(data.groupby([group, post]).size()) < 4:
        raise DataError("all four combinations of group and post must be observed")
    # As numbers, booleans keep their names; as booleans they would become categories.
    frame = data.assign(**{name: data[name].astype(float) for name in (group, post)})
    frame["did"] = frame[group] * frame[post]
    formula = f"{_named([outcome])} ~ {_named([group, post, 'did', *extra])}"
    result = ols(frame, formula, cov_type="cluster" if cluster else "HC1", cluster=cluster)
    note = "causal interpretation requires parallel trends, no anticipation and no spillovers"
    return replace(result, estimator="DID 2x2", notes=(*result.notes, note))


def twfe_did(
    data: pd.DataFrame,
    outcome: str,
    treatment: str,
    *,
    entity: str,
    time: str,
    controls: str | Sequence[str] = (),
    cluster: str | Sequence[str] | None = None,
) -> PanelResult:
    r"""Two-way fixed-effects DID, :math:`y_{it}=\alpha_i+\lambda_t+\delta D_{it}+\varepsilon_{it}`.

    With one common adoption date this is the standard DID estimator. With staggered
    adoption :math:`\hat\delta` is a weighted average of all possible two-by-two
    comparisons, including ones that use already treated units as controls. If effects
    change with time since adoption those comparisons are biased, and :math:`\hat\delta`
    can even have the wrong sign. The function then issues an
    :class:`IdentificationWarning`; see :func:`bacon_decomposition` for a diagnosis and
    :func:`callaway_santanna` for a robust estimator. Units treated in every period are
    controls of the same kind and trigger the same warning.

    Parameters
    ----------
    treatment
        Binary indicator equal to one from the adoption period onwards.
    data, outcome, entity, time, controls, cluster
        As in :func:`did_two_by_two`; the default cluster is ``entity``.
    """
    extra = as_list(controls)
    require_columns(data, [outcome, treatment, entity, time, *extra])
    start = _treatment_start(data, treatment, entity, time)
    design = _design(start.groupby(data[entity]).first(), data[time])
    result = fixed_effects(
        data.assign(**{treatment: data[treatment].astype(float)}),
        f"{_named([outcome])} ~ {_named([treatment, *extra])}",
        entity=entity,
        time=time,
        time_effects=True,
        cluster=cluster,
    )
    notes = list(result.notes)
    if design.staggered:
        notes.append(_STAGGERED_NOTE)
        warnings.warn(_STAGGERED_NOTE, IdentificationWarning, stacklevel=2)
    if design.n_always_treated:
        notes.append(
            f"{design.n_always_treated} units are treated in every period and serve as controls: "
            "the estimate is biased if their effects still change. Consider excluding them"
        )
        warnings.warn(notes[-1], IdentificationWarning, stacklevel=2)
    return replace(result, estimator="TWFE DID", notes=tuple(notes))


@dataclass(frozen=True)
class EventStudyResult:
    """Dynamic treatment effects relative to the period before treatment.

    ``estimates`` is indexed by event time and can be passed to
    :func:`fin_econometrics.visualization.plot_event_time`.
    """

    estimates: pd.DataFrame
    reference: int
    regression: PanelResult = field(repr=False)
    binned: tuple[int, int] | None = None

    def _coefficients(self, first: int, last: int) -> list[str]:
        times = [t for t in self.estimates.index if first <= t <= last and t != self.reference]
        return [_event_name(int(t)) for t in times]

    def pretrend_test(self) -> HypothesisTest:
        """Joint test that all coefficients before treatment are zero.

        Passing is reassuring but weak evidence for parallel trends: the test often lacks
        the power to find violations large enough to matter, and conditioning the analysis
        on passing it distorts later inference (Roth, 2022).
        """
        leads = self._coefficients(-(10**9), -1)
        if not leads:
            raise SpecificationError("no pre-treatment coefficients besides the reference")
        test = wald_test(self.regression, leads)
        return replace(
            test,
            name="Joint pre-trend test",
            null="no differences in trends before treatment",
            alternative="treated and control units diverge before treatment",
            notes=("not rejecting does not establish parallel trends (Roth, 2022)",),
        )

    def average_effect(self, first: int, last: int) -> pd.Series:
        """Equally weighted average of the effects from event time ``first`` to ``last``."""
        names = self._coefficients(first, last)
        if not names:
            raise SpecificationError("no estimated coefficients in this range")
        params, cov = self.regression.params[names], self.regression.cov.loc[names, names]
        estimate = float(params.mean())
        error = float(np.sqrt(cov.to_numpy().sum()) / len(names))
        from scipy import stats

        critical = float(stats.t.ppf(0.975, self.regression.df_inference))
        return pd.Series(
            {
                "coef": estimate,
                "std_error": error,
                "lower": estimate - critical * error,
                "upper": estimate + critical * error,
            }
        )


def _event_name(event_time: int) -> str:
    return f"event_{'m' if event_time < 0 else 'p'}{abs(event_time)}"


def event_study(
    data: pd.DataFrame,
    outcome: str,
    first_treated: str,
    *,
    entity: str,
    time: str,
    window: tuple[int, int] = (-5, 5),
    reference: int = -1,
    controls: str | Sequence[str] = (),
    cluster: str | Sequence[str] | None = None,
) -> EventStudyResult:
    r"""Event-study regression with leads and lags of treatment.

    .. math::
        y_{it}=\alpha_i+\lambda_t+\sum_{k\ne -1}\delta_k 1(t-g_i=k)+\varepsilon_{it}

    Parameters
    ----------
    first_treated
        Column with the first treated period, 0 for never-treated units; see
        :func:`first_treatment_period`.
    window
        First and last event time. Periods outside are pooled into the end points, whose
        coefficients therefore mix several horizons and should not be interpreted.
    reference
        Omitted event time. All coefficients are differences from it.
    data, outcome, entity, time, controls, cluster
        As in :func:`twfe_did`. ``time`` must count periods in steps of one.

    Notes
    -----
    Without never-treated units a linear trend in event time cannot be separated from the
    two-way effects, so at least one such unit is required here. With several cohorts and
    heterogeneous effects each coefficient is contaminated by effects from other periods
    (Sun and Abraham, 2021), and even the leads stop being a valid pre-trend test.
    Units treated from the first period on have no reference period and are excluded, with
    a :class:`DataHandlingWarning`.
    """
    extra = as_list(controls)
    require_columns(data, [outcome, first_treated, entity, time, *extra])
    first, last = window
    if not first <= reference < 0 <= last:
        raise SpecificationError("need window[0] <= reference < 0 <= window[1]")
    if not pd.api.types.is_integer_dtype(data[time]):
        raise DataError(f"{time!r} must be an integer period counter for event time to be defined")
    design = describe_treatment(data, first_treated, entity=entity, time=time)
    if design.n_never_treated == 0:
        raise SpecificationError(
            "no never-treated units: leads, lags and two-way effects are collinear "
            "(Borusyak, Jaravel and Spiess, 2024)"
        )
    if len(design.cohorts) == 0:
        raise SpecificationError("no unit switches into treatment during the sample")

    always = (data[first_treated] != 0) & (data[first_treated] <= data[time].min())
    exclusion = f"{design.n_always_treated} always-treated units"
    if always.any():
        warnings.warn(
            f"excluded {exclusion} ({int(always.sum())} rows): they have no period before "
            "treatment",
            DataHandlingWarning,
            stacklevel=2,
        )
        data = data[~always]
    treated = (data[first_treated] > 0) & (data[first_treated] <= data[time].max())
    relative = data[time] - data[first_treated]
    clipped = relative.clip(first, last)
    complete = data[[outcome, *extra, *as_list(cluster)]].notna().all(axis=1)
    available = sorted(int(t) for t in clipped[treated & complete].unique())
    if reference not in available:
        raise SpecificationError(f"the reference period {reference} is never observed")
    used = [t for t in available if t != reference]
    dummies = pd.DataFrame(
        {_event_name(t): (treated & (clipped == t)).astype(float) for t in used}, index=data.index
    )
    frame = pd.concat([data, dummies], axis=1)
    regression = fixed_effects(
        frame,
        f"{_named([outcome])} ~ {_named([*dummies.columns, *extra])}",
        entity=entity,
        time=time,
        time_effects=True,
        cluster=cluster,
    )
    notes = list(regression.notes)
    outside = (relative[treated] < first).any(), (relative[treated] > last).any()
    if any(outside):
        notes.append(f"event times beyond {first} and {last} are pooled into the end points")
    if design.staggered:
        note = (
            "treatment is staggered: leads and lags are contaminated if effects differ across "
            "cohorts (Sun and Abraham, 2021). Compare with causal.callaway_santanna"
        )
        notes.append(note)
        warnings.warn(note, IdentificationWarning, stacklevel=2)
    sample = regression.sample
    if always.any():
        sample = sample.without(int(always.sum()), exclusion)
    regression = replace(regression, estimator="Event study", notes=tuple(notes), sample=sample)

    table = regression.coef_table().loc[[_event_name(t) for t in used]]
    table.index = pd.Index(used, name="event_time")
    table.loc[reference] = [0.0, 0.0, np.nan, np.nan, 0.0, 0.0]
    table["n_treated"] = [int((treated & complete & (clipped == t)).sum()) for t in table.index]
    return EventStudyResult(
        table.sort_index(), reference, regression, (first, last) if any(outside) else None
    )


def placebo_timing_test(
    data: pd.DataFrame,
    outcome: str,
    first_treated: str,
    *,
    entity: str,
    time: str,
    shift: int,
    controls: str | Sequence[str] = (),
    cluster: str | Sequence[str] | None = None,
) -> PanelResult:
    """Pretend that treatment began ``shift`` periods earlier, using only untreated data.

    All observations after the true treatment are discarded, so the estimate should be
    zero if trends are parallel and treatment was not anticipated.
    """
    if shift < 1:
        raise SpecificationError("shift must be at least 1")
    require_columns(data, [outcome, first_treated, entity, time])
    describe_treatment(data, first_treated, entity=entity, time=time)
    start = data[first_treated]
    before = data[(start == 0) | (data[time] < start)].copy()
    before["placebo"] = (
        (before[first_treated] > 0) & (before[time] >= before[first_treated] - shift)
    ).astype(int)
    if before["placebo"].nunique() < 2:
        raise SpecificationError("no placebo-treated periods remain")
    always = before[before[first_treated] > 0].groupby(entity)["placebo"].min() == 1
    if always.all():
        raise SpecificationError(f"no periods remain before the placebo date with shift {shift}")
    with warnings.catch_warnings():
        # Placebo dates inherit staggering, but under the null all effects are zero.
        warnings.simplefilter("ignore", IdentificationWarning)
        result = twfe_did(
            before, outcome, "placebo", entity=entity, time=time, controls=controls, cluster=cluster
        )
    notes = tuple(note for note in result.notes if note != _STAGGERED_NOTE)
    sample = result.sample.without(len(data) - len(before), "observations after treatment")
    return replace(result, estimator="Placebo DID", notes=notes, sample=sample)


@dataclass(frozen=True)
class PermutationResult:
    """Distribution of the TWFE estimate when treatment is reassigned at random."""

    estimate: float
    pvalue: float
    placebo_estimates: np.ndarray = field(repr=False)
    seed: int = 0


def permutation_test(
    data: pd.DataFrame,
    outcome: str,
    treatment: str,
    *,
    entity: str,
    time: str,
    controls: str | Sequence[str] = (),
    repetitions: int = 999,
    seed: int = 0,
) -> PermutationResult:
    """Randomisation inference for the TWFE estimate.

    Whole treatment histories are reassigned among units. The p-value is the share of
    reassignments, counting the actual one, with an estimate at least as large in absolute
    value. It is exact for the sharp null of no effect on any unit if treatment was
    randomly assigned, and does not depend on the number of clusters. The panel must be
    balanced so that histories can be exchanged.
    """
    extra = as_list(controls)
    require_columns(data, [outcome, treatment, entity, time, *extra])
    _treatment_start(data, treatment, entity, time)
    frame = data[[entity, time, outcome, treatment, *extra]].sort_values([entity, time])
    if frame.duplicated([entity, time]).any():
        raise DataError(f"repeated ({entity}, {time}) pairs")
    n_units, n_periods = frame[entity].nunique(), frame[time].nunique()
    if len(frame) != n_units * n_periods or frame.isna().any(axis=None):
        raise DataError("the permutation test needs a balanced panel without missing values")

    keys = [frame[entity], frame[time]]
    demeaned = within_transform(frame[[outcome, *extra]].astype(float), keys).to_numpy()
    y, X = demeaned[:, 0], demeaned[:, 1:]
    histories = frame[treatment].to_numpy(dtype=float).reshape(n_units, n_periods)

    def estimate(assignment: np.ndarray) -> float:
        # Balanced panels allow exact double demeaning in one step.
        d = assignment - assignment.mean(axis=1, keepdims=True) - assignment.mean(axis=0)
        d = (d + assignment.mean()).ravel()
        if X.shape[1]:
            d = d - X @ np.linalg.lstsq(X, d, rcond=None)[0]
        return float(d @ y / (d @ d))

    rng = np.random.default_rng(seed)
    actual = estimate(histories)
    draws = np.array([estimate(histories[rng.permutation(n_units)]) for _ in range(repetitions)])
    # A small tolerance keeps reassignments identical to the actual one in the count.
    extreme = np.sum(np.abs(draws) >= abs(actual) * (1 - 1e-12))
    return PermutationResult(actual, float((extreme + 1) / (repetitions + 1)), draws, seed)
