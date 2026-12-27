r"""Regression discontinuity designs, estimated with the ``rdrobust`` package.

Treatment changes at a cutoff of a running variable. If units just below and above the
cutoff are comparable, so that expected potential outcomes are continuous there, the jump
in the outcome is the effect of treatment **for units at the cutoff**; nothing is learned
about units far away. ``rdrobust`` and ``rddensity`` are optional dependencies under the
GPL-3 licence: ``uv sync --extra rdd``.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from fin_econometrics.utils.design import MissingPolicy, as_list, require_columns
from fin_econometrics.utils.exceptions import (
    DataError,
    DataHandlingWarning,
    MissingDependencyError,
    SpecificationError,
)
from fin_econometrics.utils.results import HypothesisTest

Kernel = Literal["triangular", "epanechnikov", "uniform"]


def _backend(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise MissingDependencyError(
            f"this method needs the optional package {name}; run: uv sync --extra rdd"
        ) from error


@dataclass(frozen=True)
class RDDResult:
    """Local polynomial estimate of the jump at the cutoff.

    ``estimate`` is the conventional point estimate. ``lower``, ``upper`` and ``pvalue``
    come from robust bias-corrected inference (Calonico, Cattaneo and Titiunik, 2014), so
    the interval is not centred at ``estimate``; the usual one ignores smoothing bias and
    is too short at the optimal bandwidth.
    """

    estimate: float
    std_error: float
    bias_corrected: float
    robust_std_error: float
    pvalue: float
    lower: float
    upper: float
    bandwidth: tuple[float, float]
    bias_bandwidth: tuple[float, float]
    n_total: tuple[int, int]
    n_effective: tuple[int, int]
    design: str
    spec: dict[str, Any]
    notes: tuple[str, ...]
    native: Any = field(repr=False, default=None)

    def to_series(self) -> pd.Series:
        """Main numbers as one table row."""
        return pd.Series(
            {
                "coef": self.estimate,
                "lower": self.lower,
                "upper": self.upper,
                "pvalue": self.pvalue,
                "bandwidth_left": self.bandwidth[0],
                "bandwidth_right": self.bandwidth[1],
                "n_left": self.n_effective[0],
                "n_right": self.n_effective[1],
            }
        )


def rdd(
    data: pd.DataFrame,
    outcome: str,
    running: str,
    *,
    cutoff: float = 0.0,
    treatment: str | None = None,
    controls: str | Sequence[str] = (),
    cluster: str | None = None,
    bandwidth: float | tuple[float, float] | None = None,
    bias_bandwidth: float | tuple[float, float] | None = None,
    order: int = 1,
    kernel: Kernel = "triangular",
    missing: MissingPolicy = "drop",
) -> RDDResult:
    """Sharp or fuzzy regression discontinuity estimate.

    Parameters
    ----------
    data
        One row per unit.
    outcome, running
        Outcome and running variable. Units with ``running >= cutoff`` are eligible.
    cutoff
        Value at which eligibility changes.
    treatment
        Treatment actually received. If given, the design is fuzzy and the estimate is
        the effect on compliers at the cutoff.
    controls
        Pre-determined covariates. They may improve precision but must not change the
        estimate much.
    cluster
        Cluster column for standard errors.
    bandwidth
        One value, or one for each side. By default the MSE-optimal bandwidth is used.
    bias_bandwidth
        Bandwidth for estimating the bias. It equals ``bandwidth`` if only that is given.
    order
        Order of the local polynomial. High-order global polynomials are misleading
        (Gelman and Imbens, 2019); 1 is the standard choice, 2 a robustness check.
    kernel
        Weighting function.
    missing
        ``"drop"`` (with a warning) or ``"raise"``.
    """
    extra = as_list(controls)
    # Discrete scores are often clustered by the score itself, so names may repeat.
    columns = [*dict.fromkeys([outcome, running, *as_list(treatment), *extra, *as_list(cluster)])]
    require_columns(data, columns)
    frame = _complete(data, columns, missing, stacklevel=3)
    if bias_bandwidth is not None and bandwidth is None:
        raise SpecificationError("bias_bandwidth needs bandwidth")
    if order not in (1, 2):
        raise SpecificationError("order must be 1 or 2")
    if kernel not in ("triangular", "epanechnikov", "uniform"):
        raise SpecificationError(f"unknown kernel {kernel!r}")
    score = frame[running].to_numpy(dtype=float)
    n_left, n_right = int((score < cutoff).sum()), int((score >= cutoff).sum())
    if min(n_left, n_right) < 20:
        raise DataError(f"too few observations: {n_left} below and {n_right} above the cutoff")

    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        native = _backend("rdrobust").rdrobust(
            y=frame[outcome].to_numpy(dtype=float),
            x=score,
            c=cutoff,
            fuzzy=None if treatment is None else frame[treatment].to_numpy(dtype=float),
            covs=frame[extra].to_numpy(dtype=float) if extra else None,
            cluster=None if cluster is None else pd.factorize(frame[cluster])[0],
            h=None if bandwidth is None else list(np.broadcast_to(bandwidth, 2)),
            b=None if bias_bandwidth is None else list(np.broadcast_to(bias_bandwidth, 2)),
            p=order,
            kernel=kernel[:3],
        )
    notes = [line.strip() for line in output.getvalue().splitlines() if line.strip()]
    notes.append("the effect refers to units at the cutoff" + (" who comply" if treatment else ""))
    robust = native.ci.iloc[2]
    return RDDResult(
        estimate=float(native.coef.iloc[0, 0]),
        std_error=float(native.se.iloc[0, 0]),
        bias_corrected=float(native.coef.iloc[2, 0]),
        robust_std_error=float(native.se.iloc[2, 0]),
        pvalue=float(native.pv.iloc[2, 0]),
        lower=float(robust.iloc[0]),
        upper=float(robust.iloc[1]),
        bandwidth=(float(native.bws.iloc[0, 0]), float(native.bws.iloc[0, 1])),
        bias_bandwidth=(float(native.bws.iloc[1, 0]), float(native.bws.iloc[1, 1])),
        n_total=(n_left, n_right),
        n_effective=(int(native.N_h[0]), int(native.N_h[1])),
        design="sharp" if treatment is None else "fuzzy",
        spec={
            "outcome": outcome,
            "running": running,
            "cutoff": cutoff,
            "treatment": treatment,
            "controls": extra,
            "cluster": cluster,
            "bandwidth": bandwidth or "MSE-optimal",
            "order": order,
            "kernel": kernel,
        },
        notes=tuple(notes),
        native=native,
    )


def _complete(
    data: pd.DataFrame, columns: list[str], missing: MissingPolicy, stacklevel: int
) -> pd.DataFrame:
    frame = data[columns]
    incomplete = frame.isna().any(axis=1)
    if incomplete.any():
        message = f"{int(incomplete.sum())} of {len(data)} rows have missing values"
        if missing == "raise":
            raise DataError(message)
        warnings.warn(f"dropped: {message}", DataHandlingWarning, stacklevel=stacklevel)
    return frame[~incomplete]


def _with_score(data: pd.DataFrame, running: str, missing: MissingPolicy) -> pd.DataFrame:
    """Rows with an observed score, reported before a selection on the score hides them."""
    require_columns(data, [running])
    _complete(data, [running], missing, stacklevel=4)
    return data[data[running].notna()]


def rdd_bandwidth_sensitivity(
    data: pd.DataFrame,
    outcome: str,
    running: str,
    *,
    multipliers: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
    **options: Any,
) -> pd.DataFrame:
    """Estimates at multiples of the optimal bandwidths for estimate and bias.

    Wider bandwidths reduce variance and raise bias. A credible effect does not depend on
    one particular choice. ``options`` are those of :func:`rdd`.
    """
    base = rdd(data, outcome, running, **options)
    rows = {}
    for multiplier in multipliers:
        scaled = {
            "bandwidth": (base.bandwidth[0] * multiplier, base.bandwidth[1] * multiplier),
            "bias_bandwidth": (
                base.bias_bandwidth[0] * multiplier,
                base.bias_bandwidth[1] * multiplier,
            ),
        }
        rows[multiplier] = rdd(data, outcome, running, **{**options, **scaled}).to_series()
    return pd.DataFrame(rows).T.rename_axis("multiplier")


def rdd_placebo_cutoffs(
    data: pd.DataFrame,
    outcome: str,
    running: str,
    *,
    cutoffs: Sequence[float],
    cutoff: float = 0.0,
    **options: Any,
) -> pd.DataFrame:
    """Estimates at false cutoffs, using only units on one side of the true one.

    Jumps where nothing changes indicate that the outcome is not smooth in the running
    variable. Treatment status is ignored, so estimates are always of the reduced form.
    """
    if options.pop("treatment", None) is not None:
        raise SpecificationError("placebo cutoffs test the reduced form; omit treatment")
    data = _with_score(data, running, options.get("missing", "drop"))
    rows = {}
    for placebo in cutoffs:
        if placebo == cutoff:
            raise SpecificationError("a placebo cutoff equals the true cutoff")
        side = data[running] >= cutoff if placebo > cutoff else data[running] < cutoff
        rows[placebo] = rdd(data[side], outcome, running, cutoff=placebo, **options).to_series()
    return pd.DataFrame(rows).T.rename_axis("cutoff")


def rdd_donut(
    data: pd.DataFrame,
    outcome: str,
    running: str,
    *,
    radii: Sequence[float],
    cutoff: float = 0.0,
    **options: Any,
) -> pd.DataFrame:
    """Estimates without units closer than each radius to the cutoff.

    If a few units manipulated their score to cross the cutoff, they sit right next to it.
    """
    data = _with_score(data, running, options.get("missing", "drop"))
    rows = {}
    for radius in radii:
        keep = (data[running] - cutoff).abs() >= radius
        rows[radius] = rdd(data[keep], outcome, running, cutoff=cutoff, **options).to_series()
    return pd.DataFrame(rows).T.rename_axis("radius")


def rdd_covariate_balance(
    data: pd.DataFrame, covariates: Sequence[str], running: str, **options: Any
) -> pd.DataFrame:
    """RDD estimates with pre-determined covariates as outcomes.

    They cannot be affected by treatment, so a jump indicates that units on the two sides
    differ. With many covariates some rejections occur by chance.
    """
    if options.get("treatment") is not None:
        raise SpecificationError("test covariates in the reduced form; omit treatment")
    rows = {name: rdd(data, name, running, **options).to_series() for name in covariates}
    return pd.DataFrame(rows).T.rename_axis("covariate")


def rdd_density_test(
    data: pd.DataFrame, running: str, *, cutoff: float = 0.0, missing: MissingPolicy = "drop"
) -> HypothesisTest:
    """Test for bunching of the running variable at the cutoff.

    Uses the local polynomial density estimator of Cattaneo, Jansson and Ma (2020), the
    successor of McCrary's (2008) test. A discontinuous density suggests that units sorted
    around the cutoff. Continuity is reassuring but neither necessary nor sufficient for
    identification.
    """
    require_columns(data, [running])
    frame = _complete(data, [running], missing, stacklevel=3)
    output = io.StringIO()
    with contextlib.redirect_stdout(output), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        native = _backend("rddensity").rddensity(frame[running].to_numpy(dtype=float), c=cutoff)
    messages = [line.strip() for line in output.getvalue().splitlines() if line.strip()]
    messages += [str(w.message) for w in caught]
    return HypothesisTest(
        name="Density discontinuity test",
        statistic=float(native.test["t_jk"]),
        pvalue=float(native.test["p_jk"]),
        null="the density of the running variable is continuous at the cutoff",
        alternative="the density jumps, which suggests manipulation",
        distribution="N(0,1)",
        details={
            "density left": float(native.hat["left"]),
            "density right": float(native.hat["right"]),
        },
        notes=tuple(dict.fromkeys(messages)),
        native=native,
    )
