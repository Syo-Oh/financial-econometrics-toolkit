"""DID with staggered adoption: diagnosis and a heterogeneity-robust estimator.

Estimation is delegated to the ``diff-diff`` package, an optional dependency that is
installed with ``uv sync --extra did``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from fin_econometrics.causal.did import describe_treatment
from fin_econometrics.utils.design import as_list, require_columns
from fin_econometrics.utils.exceptions import (
    DataError,
    MissingDependencyError,
    SpecificationError,
)


def _backend() -> Any:
    try:
        import diff_diff
    except ImportError as error:
        raise MissingDependencyError(
            "this method needs the optional package diff-diff; run: uv sync --extra did"
        ) from error
    return diff_diff


def _check(
    data: pd.DataFrame, columns: list[str], first_treated: str, entity: str, time: str
) -> Any:
    require_columns(data, columns)
    if data[columns].isna().any(axis=None):
        raise DataError(f"missing values in {columns}; decide how to treat them first")
    if data.duplicated([entity, time]).any():
        raise DataError(f"repeated ({entity}, {time}) pairs")
    design = describe_treatment(data, first_treated, entity=entity, time=time)
    if len(design.cohorts) == 0:
        raise SpecificationError("no unit switches into treatment during the sample")
    return design


@dataclass(frozen=True)
class BaconResult:
    """Two-by-two comparisons behind a TWFE estimate and their weights."""

    estimate: float
    by_type: pd.DataFrame
    comparisons: pd.DataFrame = field(repr=False)
    native: Any = field(default=None, repr=False)

    @property
    def forbidden_weight(self) -> float:
        """Weight of comparisons that use already treated units as controls."""
        return float(self.by_type["weight"].get("later vs earlier treated", 0.0))


def bacon_decomposition(
    data: pd.DataFrame, outcome: str, first_treated: str, *, entity: str, time: str
) -> BaconResult:
    """Goodman-Bacon decomposition of the TWFE DID estimate without controls.

    The TWFE estimate is a weighted average of all two-group, two-period DIDs. The type
    "later vs earlier treated" uses units that are already treated as controls; its weight
    shows how exposed the estimate is to bias from effects that change over time. The
    panel must be balanced.
    """
    _check(data, [outcome, first_treated, entity, time], first_treated, entity, time)
    counts = data.groupby(entity).size()
    if counts.min() != counts.max() or counts.iloc[0] != data[time].nunique():
        raise DataError("the decomposition needs a balanced panel")
    native = (
        _backend()
        .BaconDecomposition(weights="exact")
        .fit(data, outcome=outcome, unit=entity, time=time, first_treat=first_treated)
    )
    names = {
        "treated_vs_never": "treated vs never treated",
        "earlier_vs_later": "earlier vs later treated",
        "later_vs_earlier": "later vs earlier treated",
    }
    comparisons = native.to_dataframe()
    comparisons = comparisons.assign(
        comparison_type=comparisons["comparison_type"].map(lambda kind: names.get(kind, kind))
    )
    grouped = comparisons.assign(product=comparisons["weight"] * comparisons["estimate"]).groupby(
        "comparison_type"
    )[["weight", "product"]]
    totals = grouped.sum()
    by_type = pd.DataFrame(
        {"weight": totals["weight"], "average_estimate": totals["product"] / totals["weight"]}
    )
    return BaconResult(float(native.twfe_estimate), by_type, comparisons, native)


@dataclass(frozen=True)
class StaggeredResult:
    """Callaway-Sant'Anna estimates.

    Attributes
    ----------
    overall
        Average effect on treated unit-periods.
    by_event_time
        Effects by time since adoption, ready for ``plot_event_time``.
    by_cohort
        Average effect for each adoption cohort.
    group_time
        All underlying ATT(g, t).
    """

    overall: pd.Series
    by_event_time: pd.DataFrame
    by_cohort: pd.DataFrame
    group_time: pd.DataFrame = field(repr=False)
    control_group: str
    n_units: int
    notes: tuple[str, ...]
    native: Any = field(default=None, repr=False)


def callaway_santanna(
    data: pd.DataFrame,
    outcome: str,
    first_treated: str,
    *,
    entity: str,
    time: str,
    control_group: Literal["never_treated", "not_yet_treated"] = "never_treated",
    controls: str | Sequence[str] = (),
    anticipation: int = 0,
    bootstrap: int = 0,
    seed: int = 0,
) -> StaggeredResult:
    r"""Callaway and Sant'Anna (2021) estimator for staggered adoption.

    For every cohort g and period t it estimates

    .. math::
        ATT(g,t) = E[Y_t - Y_{g-1}|G=g] - E[Y_t - Y_{g-1}|C]

    where C contains only units that are not treated by t, and then averages with
    non-negative weights. Effects may differ freely across cohorts and over time.

    Parameters
    ----------
    data
        Panel without missing values.
    outcome, entity, time
        Column names.
    first_treated
        First treated period, 0 for never-treated units.
    control_group
        ``"never_treated"`` or ``"not_yet_treated"``. The latter uses more data but needs
        parallel trends across cohorts too.
    controls
        Covariates for parallel trends conditional on their pre-treatment values, using
        the doubly robust estimator.
    anticipation
        Number of periods before adoption in which behaviour may already change.
    bootstrap
        Repetitions of the multiplier bootstrap; when positive, simultaneous bands for the
        event-time effects are added. Otherwise standard errors are analytic.
    seed
        Seed of the bootstrap.

    Notes
    -----
    Standard errors are clustered by ``entity``. Pre-treatment effects use consecutive
    periods ("varying" base period), so they are not directly comparable with the leads of
    an event-study regression.
    """
    extra = as_list(controls)
    columns = [outcome, first_treated, entity, time, *extra]
    design = _check(data, columns, first_treated, entity, time)
    if control_group not in ("never_treated", "not_yet_treated"):
        raise SpecificationError(f"unknown control group {control_group!r}")
    if control_group == "never_treated" and design.n_never_treated == 0:
        raise SpecificationError("no never-treated units; use control_group='not_yet_treated'")
    estimator = _backend().CallawaySantAnna(
        control_group=control_group,
        anticipation=anticipation,
        n_bootstrap=bootstrap,
        seed=seed if bootstrap else None,
        estimation_method="dr" if extra else "reg",
    )
    native = estimator.fit(
        data[columns],
        outcome=outcome,
        unit=entity,
        time=time,
        first_treat=first_treated,
        covariates=extra or None,
    )

    def table(level: str, label: str) -> pd.DataFrame:
        aggregate = native.aggregate(level)
        labels = aggregate.event_time if level == "event_study" else aggregate.label
        frame = pd.DataFrame(
            {
                "coef": aggregate.att,
                "std_error": aggregate.se,
                "pvalue": aggregate.p_value,
                "lower": aggregate.conf_int_lower,
                "upper": aggregate.conf_int_upper,
            },
            index=pd.Index([int(value) for value in labels], name=label),
        )
        if level == "event_study" and bootstrap:
            frame["sup_lower"] = aggregate.cband_lower
            frame["sup_upper"] = aggregate.cband_upper
        return frame

    simple = native.aggregate("simple")
    overall = pd.Series(
        {
            "coef": float(np.squeeze(simple.att)),
            "std_error": float(np.squeeze(simple.se)),
            "pvalue": float(np.squeeze(simple.p_value)),
            "lower": float(np.squeeze(simple.conf_int_lower)),
            "upper": float(np.squeeze(simple.conf_int_upper)),
        }
    )
    notes = [
        f"control group: {control_group.replace('_', ' ')} units",
        "standard errors: "
        + ("multiplier bootstrap" if bootstrap else "analytic")
        + f", clustered by {entity}",
        "requires parallel trends and no anticipation"
        + (" beyond the stated periods" if anticipation else ""),
    ]
    if design.n_always_treated:
        notes.append(f"{design.n_always_treated} always-treated units are not used")
    return StaggeredResult(
        overall=overall,
        by_event_time=table("event_study", "event_time"),
        by_cohort=table("group", "cohort"),
        group_time=native.to_dataframe(),
        control_group=control_group,
        n_units=int(data[entity].nunique()),
        notes=tuple(notes),
        native=native,
    )
