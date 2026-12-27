"""Linear panel data models."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from linearmodels.panel import (
    BetweenOLS,
    FirstDifferenceOLS,
    PanelOLS,
    PooledOLS,
    RandomEffects,
)

from fin_econometrics.data.validation import PanelStructure, panel_structure
from fin_econometrics.panel.transform import within_transform
from fin_econometrics.regression.linear import FEW_CLUSTERS, warn_negative_variances
from fin_econometrics.utils.design import (
    Design,
    MissingPolicy,
    as_list,
    build_design,
    sample_fingerprint,
)
from fin_econometrics.utils.exceptions import (
    DataError,
    DataHandlingWarning,
    EstimationWarning,
    SpecificationError,
)
from fin_econometrics.utils.periods import period_numbers
from fin_econometrics.utils.results import EstimationResult, SampleInfo

PanelCovariance = Literal["cluster", "conventional", "robust", "driscoll-kraay"]

# A regressor counts as absorbed when the effects explain all but this share of its size
# (root mean square, so that rounding errors of a constant do not look like variation).
_ABSORBED_TOLERANCE = 1e-8


@dataclass(frozen=True)
class PanelResult(EstimationResult):
    """Estimated panel model.

    ``structure`` describes the panel actually used and ``effects`` holds the estimated
    fixed or random effects where the estimator provides them.
    """

    structure: PanelStructure | None = None
    residuals: pd.Series = field(default_factory=pd.Series, repr=False, compare=False)
    effects: pd.Series | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class _Panel:
    """Estimation sample in the layout expected by linearmodels."""

    design: Design
    y: pd.Series
    X: pd.DataFrame
    entity: str
    time: str
    clusters: tuple[str, ...]
    structure: PanelStructure

    @property
    def cluster_frame(self) -> pd.DataFrame:
        """Integer cluster codes in row order."""
        codes = {name: pd.factorize(self.design.data[name])[0] for name in self.clusters}
        return pd.DataFrame(codes, index=self.y.index)


def _prepare(
    data: pd.DataFrame,
    formula: str,
    entity: str,
    time: str,
    cov_type: PanelCovariance,
    cluster: str | Sequence[str] | None,
    missing: MissingPolicy,
    *,
    drop_intercept: bool,
) -> _Panel:
    if cov_type not in ("cluster", "conventional", "robust", "driscoll-kraay"):
        raise SpecificationError(f"unknown cov_type {cov_type!r}")
    clusters = as_list(cluster)
    if clusters and cov_type != "cluster":
        raise SpecificationError("the cluster argument needs cov_type='cluster'")
    if cov_type == "cluster" and not clusters:
        clusters = [entity]
    if len(clusters) > 2:
        raise SpecificationError("at most two cluster dimensions are supported")
    design = build_design(
        data,
        formula,
        also_required=[entity, time, *clusters],
        missing=missing,
        drop_intercept=drop_intercept,
        caller_depth=3,
    )
    structure = panel_structure(design.data, entity, time)
    if structure.n_duplicates:
        raise DataError(
            f"{structure.n_duplicates} repeated ({entity}, {time}) pairs; a panel needs one row "
            "per entity and period"
        )
    if structure.n_periods < 2:
        raise DataError("a panel needs at least two periods")
    period = design.data[time]
    if not (pd.api.types.is_numeric_dtype(period) or pd.api.types.is_datetime64_any_dtype(period)):
        raise DataError(f"{time!r} must be numeric or datetime, got {period.dtype}")
    keys = pd.MultiIndex.from_arrays(
        [design.data[entity].to_numpy(), period.to_numpy()], names=[entity, time]
    )
    return _Panel(
        design=design,
        y=design.y.set_axis(keys, axis=0),
        X=design.X.set_axis(keys, axis=0),
        entity=entity,
        time=time,
        clusters=tuple(clusters),
        structure=structure,
    )


def pooled_ols(
    data: pd.DataFrame,
    formula: str,
    *,
    entity: str,
    time: str,
    cov_type: PanelCovariance = "cluster",
    cluster: str | Sequence[str] | None = None,
    missing: MissingPolicy = "drop",
) -> PanelResult:
    """Pooled OLS, which ignores the panel structure in estimation.

    It is consistent only if the regressors are uncorrelated with everything that is
    constant within an entity. Standard errors are clustered by entity by default.
    See :func:`fixed_effects` for the parameters.
    """
    panel = _prepare(data, formula, entity, time, cov_type, cluster, missing, drop_intercept=False)
    return _package("Pooled OLS", PooledOLS(panel.y, panel.X), panel, cov_type, formula, {}, [])


def fixed_effects(
    data: pd.DataFrame,
    formula: str,
    *,
    entity: str,
    time: str,
    entity_effects: bool = True,
    time_effects: bool = False,
    cov_type: PanelCovariance = "cluster",
    cluster: str | Sequence[str] | None = None,
    drop_singletons: bool = True,
    missing: MissingPolicy = "drop",
) -> PanelResult:
    r"""Fixed-effects (within) estimator, one-way or two-way.

    .. math:: y_{it} = \alpha_i + \lambda_t + x_{it}'\beta + \varepsilon_{it}

    Parameters
    ----------
    data
        Long panel with one row per entity and period.
    formula
        For example ``"investment ~ tobin_q + cash_flow"``. The intercept is absorbed.
    entity, time
        Identifier columns.
    entity_effects, time_effects
        Which effects to include.
    cov_type
        ``"cluster"`` (default) allows arbitrary correlation within clusters.
        ``"robust"`` allows heteroskedasticity only and is inconsistent for short panels
        with entity effects (Stock and Watson, 2008). ``"driscoll-kraay"`` allows
        cross-sectional and serial dependence and needs many periods. ``"conventional"``
        assumes independent, homoskedastic errors.
    cluster
        One or two columns; the entity by default.
    drop_singletons
        Remove entities (or periods) seen only once. They carry no information about the
        slopes but make clustered standard errors too small (Correia, 2015). The number
        removed is reported.
    missing
        ``"drop"`` or ``"raise"``.

    Notes
    -----
    Consistency requires strict exogeneity,
    :math:`E[\varepsilon_{it}|x_{i1},\dots,x_{iT},\alpha_i]=0`: shocks today must not
    affect regressors in any other period. Feedback from outcomes to regressors, and
    lagged dependent variables in short panels (Nickell bias), violate it. Time-varying
    omitted variables are not removed by fixed effects.

    Clustered standard errors use the finite-sample correction of Stata's ``reghdfe`` and
    R's ``fixest``: effects nested in the clusters do not count as parameters.
    """
    if not (entity_effects or time_effects):
        raise SpecificationError("choose entity_effects, time_effects or both; or use pooled_ols")
    panel = _prepare(data, formula, entity, time, cov_type, cluster, missing, drop_intercept=True)
    notes: list[str] = []
    if drop_singletons:
        panel = _without_singletons(panel, entity_effects, time_effects)
    groups = [name for name, used in ((entity, entity_effects), (time, time_effects)) if used]
    _refuse_absorbed(panel, groups)
    model = PanelOLS(panel.y, panel.X, entity_effects=entity_effects, time_effects=time_effects)
    name = "Two-way FE" if len(groups) == 2 else ("Entity FE" if entity_effects else "Time FE")
    options = {"entity_effects": entity_effects, "time_effects": time_effects}
    return _package(name, model, panel, cov_type, formula, options, notes, absorbed=groups)


def random_effects(
    data: pd.DataFrame,
    formula: str,
    *,
    entity: str,
    time: str,
    cov_type: PanelCovariance = "cluster",
    cluster: str | Sequence[str] | None = None,
    missing: MissingPolicy = "drop",
) -> PanelResult:
    r"""Random-effects (feasible GLS) estimator.

    It treats :math:`\alpha_i` as part of the error and is more efficient than fixed
    effects if :math:`E[\alpha_i|x_{i1},\dots,x_{iT}] = 0`. With observational corporate
    data that assumption is rarely credible. Coefficients of time-invariant variables can
    be estimated. See :func:`fixed_effects` for the parameters.
    """
    panel = _prepare(data, formula, entity, time, cov_type, cluster, missing, drop_intercept=False)
    return _package(
        "Random effects", RandomEffects(panel.y, panel.X), panel, cov_type, formula, {}, []
    )


def between_ols(
    data: pd.DataFrame,
    formula: str,
    *,
    entity: str,
    time: str,
    robust: bool = True,
    missing: MissingPolicy = "drop",
) -> PanelResult:
    """Regression of entity means on entity means.

    It uses only the variation that fixed effects discard and answers a different
    question: how entities differ from each other in the long run. The number of
    observations is the number of entities.
    """
    cov_type: PanelCovariance = "robust" if robust else "conventional"
    panel = _prepare(data, formula, entity, time, cov_type, None, missing, drop_intercept=False)
    return _package("Between", BetweenOLS(panel.y, panel.X), panel, cov_type, formula, {}, [])


def first_difference(
    data: pd.DataFrame,
    formula: str,
    *,
    entity: str,
    time: str,
    cov_type: PanelCovariance = "cluster",
    cluster: str | Sequence[str] | None = None,
    missing: MissingPolicy = "drop",
) -> PanelResult:
    """Regression in first differences, an alternative way to remove entity effects.

    With two periods it equals fixed effects. With more, a large gap between the two
    estimates suggests that strict exogeneity fails or that effects build up slowly.
    Differences across gaps of single entities are not used. A period in which no entity is
    observed does not count as a gap: with biennial data differences span two years. This is
    reported when the spacing is irregular (for dates only if they are periods or integers).
    """
    panel = _prepare(data, formula, entity, time, cov_type, cluster, missing, drop_intercept=True)
    invariant = [
        str(name)
        for name in panel.X.columns
        if panel.X[name].groupby(level=0).agg(np.ptp).max() == 0
    ]
    if invariant:
        raise SpecificationError(f"regressors do not vary over time: {invariant}")
    notes = ["R-squared refers to the differenced equation"]
    labels = panel.design.data[time]
    numbers = period_numbers(labels).to_numpy()
    unique, first = np.unique(numbers, return_index=True)
    steps = np.diff(unique)
    if steps.min() != steps.max():
        after = labels.iloc[first[1:][steps > steps.min()]].astype(str).tolist()
        notes.append(f"differences ending in {after} span periods that no entity is observed in")
        warnings.warn(notes[-1], DataHandlingWarning, stacklevel=2)
    return _package(
        "First difference",
        FirstDifferenceOLS(panel.y, panel.X),
        panel,
        cov_type,
        formula,
        {},
        notes,
    )


def _without_singletons(panel: _Panel, entity_effects: bool, time_effects: bool) -> _Panel:
    """Remove groups observed once, repeatedly, since each removal can create new ones."""
    keep = np.ones(len(panel.y), dtype=bool)
    levels = [level for level, used in ((0, entity_effects), (1, time_effects)) if used]
    while True:
        single = np.zeros(int(keep.sum()), dtype=bool)
        for level in levels:
            values = panel.y.index.get_level_values(level)[keep]
            single |= ~values.duplicated(keep=False)
        if not single.any():
            break
        keep[np.flatnonzero(keep)[single]] = False
    n_removed = int((~keep).sum())
    if n_removed == 0:
        return panel
    if not keep.any():
        raise DataError("every group is observed only once, so the effects absorb all data")
    warnings.warn(f"removed {n_removed} singleton rows", DataHandlingWarning, stacklevel=3)
    old = panel.design.sample
    sample = SampleInfo(
        old.n_input,
        old.n_used - n_removed,
        {**old.reasons, "singleton groups": n_removed},
        sample_fingerprint(panel.y[keep]),
    )
    data = panel.design.data.loc[keep]
    design = replace(panel.design, data=data, sample=sample)
    structure = panel_structure(data, panel.entity, panel.time)
    return replace(panel, design=design, y=panel.y[keep], X=panel.X.loc[keep], structure=structure)


def _refuse_absorbed(panel: _Panel, groups: list[str]) -> None:
    """Raise an error naming regressors that the fixed effects explain completely."""
    keys = [panel.design.data[name].to_numpy() for name in groups]
    demeaned = within_transform(panel.X.reset_index(drop=True), keys)
    size = np.sqrt((panel.X**2).mean()).to_numpy()
    remaining = demeaned.std().to_numpy()
    absorbed = [
        str(name)
        for name, left, total in zip(panel.X.columns, remaining, size, strict=True)
        if left <= _ABSORBED_TOLERANCE * total
    ]
    if absorbed:
        raise SpecificationError(
            f"the fixed effects in {groups} absorb {absorbed}. Entity effects absorb "
            "everything constant over time, time effects everything common to all entities "
            "(such as a national policy-uncertainty index); only interactions with variables "
            "that vary in the other dimension are identified."
        )


def _nested(inner: np.ndarray, outer: np.ndarray) -> bool:
    """Whether every value of ``inner`` occurs together with only one value of ``outer``."""
    pairs = pd.DataFrame({"inner": inner, "outer": outer}).drop_duplicates()
    return not pairs["inner"].duplicated().any()


def _cluster_factor(panel: _Panel, G: int, n_obs: int, absorbed: Sequence[str]) -> float:
    r"""Finite-sample factor :math:`\frac{G}{G-1}\frac{n-1}{n-K}` of reghdfe and fixest."""
    codes = panel.cluster_frame
    K = panel.X.shape[1]
    if absorbed:
        K += 1
        for name in absorbed:
            values = pd.factorize(panel.design.data[name])[0]
            if not any(_nested(values, codes[c].to_numpy()) for c in codes.columns):
                K += int(values.max())
    if n_obs <= K:
        raise SpecificationError("no residual degrees of freedom left for clustered inference")
    return G / (G - 1) * (n_obs - 1) / (n_obs - K)


def _package(
    estimator: str,
    model: Any,
    panel: _Panel,
    cov_type: PanelCovariance,
    formula: str,
    options: Mapping[str, Any],
    notes: list[str],
    absorbed: Sequence[str] = (),
) -> PanelResult:
    """Fit a linearmodels model and convert the result."""
    if cov_type == "cluster":
        codes = panel.cluster_frame
        counts = codes.nunique()
        if counts.min() < 2:
            raise SpecificationError(f"cannot cluster on a constant variable: {panel.clusters}")
        # The raw sandwich is requested here; the finite-sample factor follows below.
        plain: dict[str, Any] = {"debiased": False, "group_debias": False}
        if isinstance(model, PanelOLS):
            plain |= {"count_effects": False, "auto_df": False}
        if isinstance(model, FirstDifferenceOLS) or panel.clusters == (panel.entity,):
            if panel.clusters != (panel.entity,):
                raise SpecificationError("first differences support clustering by entity only")
            plain |= {"cluster_entity": True}
        else:
            plain |= {"clusters": codes}
        native = model.fit(cov_type="clustered", **plain)
        if isinstance(model, FirstDifferenceOLS):
            # Entities without two consecutive periods contribute no difference.
            counts[:] = native.resids.index.get_level_values(0).nunique()
        factor = _cluster_factor(panel, int(counts.min()), int(native.nobs), absorbed)
        covariance = native.cov * factor
        df: float | None = float(counts.min() - 1)
        label = " and ".join(f"{n} (G={g})" for n, g in counts.items())
        description = f"clustered by {label}"
        if counts.min() < FEW_CLUSTERS:
            notes.append(
                f"only {counts.min()} clusters: clustered standard errors are likely too small"
            )
            warnings.warn(notes[-1], EstimationWarning, stacklevel=3)
    else:
        name = {"conventional": "unadjusted", "robust": "robust", "driscoll-kraay": "kernel"}
        native = model.fit(cov_type=name[cov_type])
        covariance = native.cov
        df = float(native.df_resid)
        description = {
            "conventional": "conventional (independent, homoskedastic errors)",
            "robust": "heteroskedasticity-robust",
            "driscoll-kraay": "Driscoll-Kraay (cross-sectional and serial dependence)",
        }[cov_type]
        if cov_type == "robust" and panel.entity in absorbed and panel.structure.n_periods > 2:
            notes.append(
                "heteroskedasticity-robust errors are inconsistent for fixed effects with few "
                "periods (Stock and Watson, 2008); prefer clustering"
            )
        if cov_type == "driscoll-kraay" and panel.structure.n_periods < 20:
            notes.append(
                f"Driscoll-Kraay errors rely on many periods; there are {panel.structure.n_periods}"
            )

    warn_negative_variances(covariance, notes, stacklevel=4)
    statistics = {
        "r2": float(native.rsquared),
        "r2_within": float(native.rsquared_within),
        "r2_between": float(native.rsquared_between),
        "r2_overall": float(native.rsquared_overall),
        "loglik": float(native.loglik),
    }
    if absorbed:
        statistics["r2_within"] = statistics.pop("r2")
        statistics["r2"] = float(native.rsquared_inclusive)
    residuals = native.resids
    if len(residuals) == len(panel.y):
        residuals = pd.Series(np.asarray(residuals), panel.design.data.index, name="residual")
    effects = getattr(native, "estimated_effects", None)
    return PanelResult(
        estimator=estimator,
        dependent=formula.split("~")[0].strip(),
        params=native.params.rename("coef"),
        cov=covariance,
        nobs=int(native.nobs),
        cov_description=description,
        df_inference=df,
        fit_stats=statistics,
        spec={
            "formula": formula,
            "entity": panel.entity,
            "time": panel.time,
            "cov_type": cov_type,
            "cluster": list(panel.clusters) or None,
            **options,
        },
        sample=panel.design.sample,
        notes=tuple(notes),
        native=native,
        structure=panel.structure,
        residuals=residuals,
        effects=None if effects is None else effects.iloc[:, 0],
    )
