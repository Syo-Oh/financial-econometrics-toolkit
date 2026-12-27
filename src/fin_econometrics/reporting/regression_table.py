"""Side-by-side tables of estimated models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np

from fin_econometrics.reporting.table import Cell, ResearchTable
from fin_econometrics.utils.exceptions import SpecificationError
from fin_econometrics.utils.results import DEFAULT_STARS, EstimationResult, significance_stars

# Order and names of fit statistics; only those a model has are printed.
FIT_LABELS: dict[str, str] = {
    "r2": "R-squared",
    "adj_r2": "Adj. R-squared",
    "r2_within": "Within R-squared",
    "r2_between": "Between R-squared",
    "r2_overall": "Overall R-squared",
    "avg_r2": "Average R-squared",
    "n_periods": "Periods",
    "first_stage_f": "Effective first-stage F",
    "loglik": "Log-likelihood",
    "aic": "AIC",
    "bic": "BIC",
}
_DEFAULT_FIT = ("r2", "adj_r2", "r2_within", "avg_r2", "first_stage_f", "n_periods")


def regression_table(
    models: Mapping[str, EstimationResult] | Sequence[EstimationResult],
    *,
    labels: Mapping[str, str] | None = None,
    keep: Sequence[str] | None = None,
    drop: Sequence[str] = (),
    uncertainty: Literal["std_error", "statistic", "conf_int"] = "std_error",
    fit: Sequence[str] = _DEFAULT_FIT,
    extra_rows: Mapping[str, Sequence[str]] | None = None,
    stars: Sequence[tuple[float, str]] | None = DEFAULT_STARS,
    decimals: int = 3,
    title: str = "",
    notes: Sequence[str] = (),
    label: str = "",
) -> ResearchTable:
    """Publication-style table with one column per model.

    Parameters
    ----------
    models
        Results in column order; mapping keys become column titles.
    labels
        Printed names of coefficients and dependent variables.
    keep
        Coefficients to show, in this order. Default: all, in order of appearance with
        the intercept last.
    drop
        Coefficients to hide. Hidden coefficients are named in the table notes.
    uncertainty
        What goes in parentheses below each estimate.
    fit
        Keys of :data:`FIT_LABELS` to print.
    extra_rows
        Additional rows such as ``{"Controls": ["No", "Yes"]}``.
    stars
        Pairs of threshold and symbol; ``None`` prints no stars.
    decimals
        Digits after the decimal point.
    title, notes, label
        Caption, additional notes and LaTeX label.
    """
    named = (
        dict(models)
        if isinstance(models, Mapping)
        else {f"({position})": model for position, model in enumerate(models, start=1)}
    )
    if not named:
        raise SpecificationError("no models to report")
    results = list(named.values())
    labels = labels or {}

    seen = list(dict.fromkeys(name for model in results for name in model.params.index))
    seen.sort(key=lambda name: name == "Intercept")
    if keep is not None:
        unknown = [name for name in keep if name not in seen]
        if unknown:
            raise SpecificationError(f"coefficients not found in any model: {unknown}")
        shown = list(keep)
    else:
        shown = [name for name in seen if name not in drop]
    hidden = [labels.get(name, name) for name in seen if name not in shown]

    body: list[tuple[Cell, ...]] = []
    for name in shown:
        estimates: list[Cell] = [labels.get(name, name)]
        below: list[Cell] = [""]
        for model in results:
            if name not in model.params.index:
                estimates.append("")
                below.append("")
                continue
            symbol = significance_stars(float(model.pvalues[name]), stars) if stars else ""
            estimates.append(f"{model.params[name]:.{decimals}f}{symbol}")
            below.append(_uncertainty(model, name, uncertainty, decimals))
        body += [tuple(estimates), tuple(below)]

    footer: list[tuple[Cell, ...]] = []
    for row_label, values in (extra_rows or {}).items():
        if len(values) != len(results):
            raise SpecificationError(f"extra row {row_label!r} needs {len(results)} values")
        footer.append((row_label, *values))
    footer.append(("Observations", *(model.nobs for model in results)))
    for key in fit:
        values_found = [model.fit_stats.get(key, np.nan) for model in results]
        if np.isfinite(values_found).any():
            footer.append((FIT_LABELS.get(key, key), *values_found))
    if len({model.estimator for model in results}) > 1:
        footer.append(("Estimator", *(model.estimator for model in results)))

    return ResearchTable(
        columns=("", *named),
        subheader=(
            "Dependent variable",
            *(labels.get(model.dependent, model.dependent) for model in results),
        ),
        sections=(tuple(body), tuple(footer)),
        title=title,
        notes=(*_automatic_notes(named, uncertainty, stars, hidden), *notes),
        decimals=decimals,
        label=label,
    )


def _uncertainty(model: EstimationResult, name: str, kind: str, decimals: int) -> str:
    if kind == "std_error":
        return f"({model.std_errors[name]:.{decimals}f})"
    if kind == "statistic":
        return f"({model.statistics[name]:.2f})"
    if kind == "conf_int":
        lower, upper = model.conf_int().loc[name]
        return f"[{lower:.{decimals}f}, {upper:.{decimals}f}]"
    raise SpecificationError(f"unknown uncertainty {kind!r}")


def _automatic_notes(
    named: Mapping[str, EstimationResult],
    uncertainty: str,
    stars: Sequence[tuple[float, str]] | None,
    hidden: Sequence[str],
) -> list[str]:
    """Collect everything a reader must know: standard errors, stars, samples, warnings."""
    kind = {
        "std_error": "Standard errors in parentheses",
        "statistic": "t or z statistics in parentheses",
        "conf_int": "95% confidence intervals in brackets",
    }[uncertainty]
    descriptions = {name: model.cov_description for name, model in named.items()}
    if len(set(descriptions.values())) == 1:
        notes = [f"{kind}: {next(iter(descriptions.values()))}."]
    else:
        detail = "; ".join(f"{name}: {text}" for name, text in descriptions.items())
        notes = [f"{kind}: {detail}."]
    if stars:
        ordered = sorted(stars, reverse=True)
        notes.append(", ".join(f"{symbol} p < {level:g}" for level, symbol in ordered) + ".")
    if hidden:
        # "C(year)[T.2011]" and its siblings are one set of dummies to the reader.
        terms = dict.fromkeys(name.split("[", 1)[0] for name in hidden)
        notes.append(f"Coefficients not shown: {', '.join(terms)}.")
    for name, model in named.items():
        if model.sample.n_dropped:
            notes.append(f"{name}: {model.sample.describe()}.")
        notes += [f"{name}: {note}." for note in model.notes]
    return notes
