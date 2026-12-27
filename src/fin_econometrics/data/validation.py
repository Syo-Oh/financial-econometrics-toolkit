"""Checks that find data problems without changing the data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from fin_econometrics.utils.design import require_columns
from fin_econometrics.utils.exceptions import DataError

Severity = Literal["error", "warning", "info"]
OutlierMethod = Literal["iqr", "zscore", "mad"]

# Scales the median absolute deviation to the standard deviation under normality.
_MAD_TO_SD = 1.482602218505602


@dataclass(frozen=True)
class Issue:
    """One finding of a validation run."""

    check: str
    severity: Severity
    message: str
    count: int = 0


@dataclass(frozen=True)
class ValidationReport:
    """All findings of :func:`validate`."""

    n_rows: int
    n_columns: int
    issues: tuple[Issue, ...]

    @property
    def ok(self) -> bool:
        """True when no finding has severity ``error``."""
        return not any(issue.severity == "error" for issue in self.issues)

    def to_frame(self) -> pd.DataFrame:
        """Return the findings as a table."""
        return pd.DataFrame(
            [vars(issue) for issue in self.issues],
            columns=["check", "severity", "message", "count"],
        )

    def raise_if_errors(self) -> None:
        """Raise :class:`DataError` listing every finding of severity ``error``."""
        errors = [issue.message for issue in self.issues if issue.severity == "error"]
        if errors:
            raise DataError("; ".join(errors))

    def __str__(self) -> str:
        header = f"Validation of {self.n_rows} rows x {self.n_columns} columns: "
        if not self.issues:
            return header + "no issues found"
        lines = [f"  [{issue.severity}] {issue.check}: {issue.message}" for issue in self.issues]
        return "\n".join([header + f"{len(self.issues)} finding(s)", *lines])


def missing_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Count missing values per column, with the longest consecutive run."""

    def longest_run(column: pd.Series) -> int:
        flags = column.isna()
        runs = flags.groupby((~flags).cumsum()).sum()
        return int(runs.max()) if len(runs) else 0

    return pd.DataFrame(
        {
            "n_missing": data.isna().sum(),
            "share_missing": data.isna().mean(),
            "longest_run": data.apply(longest_run) if len(data) else 0,
        }
    )


def find_duplicates(data: pd.DataFrame, keys: Sequence[str] | None = None) -> pd.DataFrame:
    """Return every row involved in a duplicate of ``keys`` (default: all columns)."""
    if keys is not None:
        require_columns(data, keys)
    return data[data.duplicated(subset=list(keys) if keys is not None else None, keep=False)]


def detect_outliers(
    data: pd.DataFrame,
    columns: Sequence[str] | None = None,
    *,
    method: OutlierMethod = "iqr",
    threshold: float | None = None,
) -> pd.DataFrame:
    """Flag outliers in numeric columns; nothing is removed.

    Parameters
    ----------
    data
        Input frame.
    columns
        Numeric columns to examine. Defaults to all of them.
    method
        ``"iqr"`` flags values outside the quartiles by ``threshold`` interquartile
        ranges, ``"zscore"`` uses standard deviations from the mean, ``"mad"`` uses
        robust standard deviations from the median. Financial returns are fat-tailed,
        so flagged values are often genuine; check them before acting.
    threshold
        Defaults to 1.5 for ``"iqr"``, 3 for ``"zscore"`` and 3.5 for ``"mad"``.

    Returns
    -------
    pandas.DataFrame
        Boolean frame aligned with ``data``. Missing values are never flagged.
    """
    selected = numeric_columns(data, columns)
    values = data[selected].astype(float)
    limit = {"iqr": 1.5, "zscore": 3.0, "mad": 3.5}.get(method) if threshold is None else threshold
    if limit is None:
        raise DataError(f"unknown outlier method {method!r}")
    if method == "iqr":
        low, high = values.quantile(0.25), values.quantile(0.75)
        spread = high - low
        return (values < low - limit * spread) | (values > high + limit * spread)
    if method == "zscore":
        center, scale = values.mean(), values.std()
    elif method == "mad":
        center = values.median()
        scale = _MAD_TO_SD * (values - center).abs().median()
    else:
        raise DataError(f"unknown outlier method {method!r}")
    return ((values - center).abs() / scale.replace(0.0, np.nan)) > limit


def numeric_columns(data: pd.DataFrame, columns: Sequence[str] | None = None) -> list[str]:
    """Return the requested numeric columns, or all numeric non-boolean ones."""
    if columns is None:
        found = data.select_dtypes("number").columns
        if len(found) == 0:
            raise DataError("the data have no numeric columns")
        return list(found)
    require_columns(data, columns)
    wrong = [name for name in columns if not pd.api.types.is_numeric_dtype(data[name])]
    if wrong:
        raise DataError(f"columns are not numeric: {wrong}")
    return list(columns)


def check_time_index(
    data: pd.DataFrame | pd.Series, *, frequency: str | None = None
) -> tuple[Issue, ...]:
    """Check that the index is a sorted, unique and regular DatetimeIndex.

    Parameters
    ----------
    data
        Object whose index is checked.
    frequency
        Expected pandas frequency, such as ``"B"`` or ``"ME"``. When given, missing
        dates are reported. Exchange holidays show up as gaps under ``"B"``.
    """
    index = data.index
    if isinstance(index, pd.PeriodIndex):
        index = index.to_timestamp(how="end").normalize()
    if not isinstance(index, pd.DatetimeIndex):
        return (Issue("time index", "error", f"index is {type(index).__name__}, not dates"),)
    issues = []
    n_missing = int(np.sum(index.isna()))
    if n_missing:
        issues.append(Issue("time index", "error", f"{n_missing} missing dates", n_missing))
        index = index[index.notna()]
    n_duplicates = int(index.duplicated().sum())
    if n_duplicates:
        issues.append(Issue("time index", "error", f"{n_duplicates} repeated dates", n_duplicates))
    if not index.is_monotonic_increasing:
        issues.append(Issue("time index", "error", "dates are not in increasing order"))
    unique = index.unique().sort_values()
    if frequency is not None and len(unique) > 1:
        expected = pd.date_range(unique[0], unique[-1], freq=frequency)
        gaps = expected.difference(unique)
        extra = unique.difference(expected)
        if len(gaps):
            issues.append(
                Issue(
                    "continuity",
                    "warning",
                    f"{len(gaps)} dates missing at frequency {frequency!r}, first {gaps[0].date()}",
                    len(gaps),
                )
            )
        if len(extra):
            issues.append(
                Issue(
                    "frequency",
                    "warning",
                    f"{len(extra)} dates do not belong to frequency {frequency!r}, "
                    f"first {extra[0].date()}",
                    len(extra),
                )
            )
    elif len(unique) > 2 and pd.infer_freq(unique) is None:
        issues.append(
            Issue("frequency", "info", "no regular frequency could be inferred from the dates")
        )
    return tuple(issues)


@dataclass(frozen=True)
class PanelStructure:
    """Shape of a panel dataset."""

    entity: str
    time: str
    n_entities: int
    n_periods: int
    n_observations: int
    n_duplicates: int
    n_singletons: int
    n_gaps: int
    min_periods: int
    median_periods: float
    max_periods: int

    @property
    def balanced(self) -> bool:
        """Every entity is observed in every period, exactly once."""
        return self.n_duplicates == 0 and self.n_observations == self.n_entities * self.n_periods

    def to_series(self) -> pd.Series:
        """Return the structure as a Series, including ``balanced``."""
        return pd.Series({**vars(self), "balanced": self.balanced})


def panel_structure(data: pd.DataFrame, entity: str, time: str) -> PanelStructure:
    """Describe entities, periods, duplicates and gaps of a panel.

    ``n_gaps`` counts entity-periods that are absent although the entity is observed
    both before and after; a row-based lag would silently jump over them.
    """
    require_columns(data, [entity, time])
    keys = data[[entity, time]]
    if keys.isna().any(axis=None):
        raise DataError(f"missing values in the panel identifiers {entity!r} or {time!r}")
    unique = keys.drop_duplicates()
    counts = unique.groupby(entity).size()
    position = unique[time].rank(method="dense").astype(int)
    span = position.groupby(unique[entity]).agg(lambda p: p.max() - p.min() + 1)
    return PanelStructure(
        entity=entity,
        time=time,
        n_entities=len(counts),
        n_periods=int(unique[time].nunique()),
        n_observations=len(data),
        n_duplicates=len(data) - len(unique),
        n_singletons=int((counts == 1).sum()),
        n_gaps=int((span - counts).sum()),
        min_periods=int(counts.min()),
        median_periods=float(counts.median()),
        max_periods=int(counts.max()),
    )


def validate(
    data: pd.DataFrame,
    *,
    required: Sequence[str] = (),
    dtypes: Mapping[str, Any] | None = None,
    unique_keys: Sequence[str] | None = None,
    entity: str | None = None,
    time: str | None = None,
    time_index: bool = False,
    frequency: str | None = None,
    outlier_method: OutlierMethod | None = None,
) -> ValidationReport:
    """Run the applicable checks and collect all findings.

    Parameters
    ----------
    data
        Input frame. It is never modified.
    required
        Columns that must exist and be fully observed.
    dtypes
        Expected kind per column: ``"numeric"``, ``"datetime"``, ``"string"`` or a dtype.
    unique_keys
        Columns that must identify rows uniquely.
    entity, time
        Panel identifiers. Giving both turns on the panel checks.
    time_index
        Check the index as a time index, optionally against ``frequency``.
    frequency
        Expected pandas frequency of the time index.
    outlier_method
        Count outliers with this method; off by default.
    """
    issues: list[Issue] = []
    absent = [column for column in required if column not in data.columns]
    if absent:
        issues.append(Issue("columns", "error", f"required columns absent: {absent}", len(absent)))
    if len(data) == 0:
        issues.append(Issue("rows", "error", "the data have no rows"))

    for column, count in data.isna().sum().items():
        if count:
            severity: Severity = "error" if column in required else "warning"
            message = f"{column!r} has {count} missing values ({count / len(data):.1%})"
            issues.append(Issue("missing", severity, message, int(count)))

    for column, expected in (dtypes or {}).items():
        if column not in data.columns:
            issues.append(Issue("dtype", "error", f"{column!r} is absent"))
        elif not _has_kind(data[column], expected):
            message = f"{column!r} is {data[column].dtype}, expected {expected}"
            issues.append(Issue("dtype", "error", message))

    if unique_keys is None and entity and time:
        unique_keys = [entity, time]
    duplicates = find_duplicates(data, unique_keys)
    if len(duplicates):
        scope = f"on {list(unique_keys)}" if unique_keys is not None else "on all columns"
        issues.append(
            Issue(
                "duplicates",
                "error" if unique_keys is not None else "warning",
                f"{len(duplicates)} rows share their values {scope}",
                len(duplicates),
            )
        )

    numeric = data.select_dtypes("number")
    for column in numeric.columns:
        values = numeric[column].to_numpy(dtype=float, na_value=np.nan)
        n_infinite = int(np.isinf(values).sum())
        if n_infinite:
            message = f"{column!r} has {n_infinite} infinite values"
            issues.append(Issue("infinite", "error", message, n_infinite))
        finite = values[np.isfinite(values)]
        if len(finite) > 1 and np.ptp(finite) == 0:
            issues.append(Issue("constant", "warning", f"{column!r} is constant"))

    if time_index:
        issues.extend(check_time_index(data, frequency=frequency))
    if entity and time and not data[[entity, time]].isna().any(axis=None) and len(data):
        structure = panel_structure(data, entity, time)
        if not structure.balanced:
            message = (
                f"unbalanced: {structure.n_observations} observations for "
                f"{structure.n_entities} entities x {structure.n_periods} periods"
            )
            issues.append(Issue("panel", "info", message))
        if structure.n_gaps:
            message = f"{structure.n_gaps} gaps inside entity histories"
            issues.append(Issue("panel", "warning", message, structure.n_gaps))
        if structure.n_singletons:
            message = f"{structure.n_singletons} entities are observed only once"
            issues.append(Issue("panel", "warning", message, structure.n_singletons))

    if outlier_method is not None and numeric.shape[1]:
        for column, count in detect_outliers(data, method=outlier_method).sum().items():
            if count:
                message = f"{column!r} has {count} values flagged by {outlier_method!r}"
                issues.append(Issue("outliers", "info", message, int(count)))
    return ValidationReport(len(data), data.shape[1], tuple(issues))


def _has_kind(column: pd.Series, expected: Any) -> bool:
    if expected == "numeric":
        return bool(pd.api.types.is_numeric_dtype(column))
    if expected == "datetime":
        return bool(pd.api.types.is_datetime64_any_dtype(column))
    if expected == "string":
        return bool(pd.api.types.is_string_dtype(column))
    return bool(column.dtype == expected)
