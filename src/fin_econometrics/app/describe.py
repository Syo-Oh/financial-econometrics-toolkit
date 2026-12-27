"""Descriptive tables of the app, as numbers for the screen and as tables for a paper."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from fin_econometrics.descriptive import (
    compare_groups,
    correlation_matrix,
    format_correlations,
    grouped_statistics,
    summary_statistics,
)
from fin_econometrics.reporting import ResearchTable, table_from_frame
from fin_econometrics.utils.exceptions import SpecificationError

MAX_GROUPS = 20
_PRINTED = ["N", "Mean", "SD", "Min", "P25", "Median", "P75", "Max"]
_FURTHER = ["Missing", "P1", "P99", "Skewness", "Kurtosis"]


@dataclass(frozen=True)
class Description:
    """One descriptive result: all numbers, and the part that is printed."""

    frame: pd.DataFrame
    table: ResearchTable


def summary(data: pd.DataFrame, variables: Sequence[str]) -> Description:
    """Summarise each variable over its own non-missing observations."""
    frame = summary_statistics(data, variables)
    counts = frame["N"]
    notes = []
    if counts.min() != counts.max():
        notes.append("N differs across variables because of missing values.")
    table = table_from_frame(
        frame[_PRINTED],
        title="Descriptive statistics",
        notes=notes,
        index_name="Variable",
        group_integers=True,
    )
    return Description(frame[[*_PRINTED, *_FURTHER]], table)


def correlations(data: pd.DataFrame, variables: Sequence[str], method: str) -> Description:
    """Pairwise correlations; ``method`` is ``pearson`` or ``spearman``."""
    if len(variables) < 2:
        raise SpecificationError("相关系数至少需要两个变量")
    values, pvalues, counts = correlation_matrix(
        data,
        variables,
        method=method,  # type: ignore[arg-type]
    )
    low, high = int(counts.to_numpy().min()), int(counts.to_numpy().max())
    sample = f"{high:,}" if low == high else f"{low:,} to {high:,} (pairwise)"
    table = table_from_frame(
        format_correlations(values, pvalues),
        title=f"{method.capitalize()} correlations",
        notes=[
            f"Observations: {sample}.",
            "* p < 0.1, ** p < 0.05, *** p < 0.01, assuming independent observations.",
        ],
    )
    return Description(values, table)


def by_group(data: pd.DataFrame, group: str, variables: Sequence[str]) -> Description:
    """Means within groups. Two groups are compared with Welch's t test."""
    names = [name for name in variables if name != group]
    if not names:
        raise SpecificationError("请选择分组变量以外的变量")
    levels = data[group].nunique()
    if levels > MAX_GROUPS:
        raise SpecificationError(f"{group} 有 {levels} 个取值，分组比较最多 {MAX_GROUPS} 组")
    if levels == 2:
        frame = compare_groups(data, group, names)
        frame = frame.astype({name: int for name in frame.columns if name.startswith("N (")})
        notes = [
            "Welch t test, assuming independent observations; repeated observations of the same "
            "unit make it too optimistic."
        ]
        title = f"Comparison of means by {group}"
        return Description(
            frame, table_from_frame(frame, title=title, notes=notes, group_integers=True)
        )
    wide = grouped_statistics(data, group, names, statistics=("mean", "std", "count"))
    frame = pd.concat({name: wide[name] for name in names}, names=["Variable"])
    frame = frame.set_axis(["Mean", "SD", "N"], axis="columns")
    title = f"Means by {group}"
    return Description(frame, table_from_frame(frame, title=title, group_integers=True))
