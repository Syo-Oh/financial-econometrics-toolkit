"""Descriptive statistics page."""

import streamlit as st

from fin_econometrics.app.describe import MAX_GROUPS, by_group, correlations, summary
from fin_econometrics.app.export import tables_report
from fin_econometrics.app.ui import (
    choose,
    choose_many,
    offer_downloads,
    plain,
    remember,
    require_workspace,
    show_error,
    show_figure,
    show_numbers,
    show_paper_table,
    source_key,
    switch,
)
from fin_econometrics.utils.exceptions import FinEconError
from fin_econometrics.visualization import plot_correlation_heatmap, plot_histogram

METHODS = {"pearson": "Pearson（线性）", "spearman": "Spearman（按排名，受极端值影响小）"}

workspace = require_workspace()
key, data = source_key(workspace.source), workspace.frame
variables = choose_many(
    "变量",
    workspace.numeric,
    key=f"describe_variables_{key}",
    default=workspace.variables[:8],
)
if not variables:
    st.info("请至少选择一个变量。")
    st.stop()

version = (key, workspace.choices, variables)
tables = []
statistics, related, distribution, groups = st.tabs(["描述统计", "相关系数", "分布", "分组比较"])
with statistics:
    result = remember("summary", version, lambda: summary(data, variables))
    tables.append(result.table)
    show_numbers(result.frame, "描述统计", index="变量")
    st.caption("Kurtosis 是超额峰度，正态分布为 0。每个变量使用自己的非缺失观测。")
with related:
    method = switch("相关系数的种类", METHODS, key="correlation_method")
    if len(variables) < 2:
        st.info("相关系数至少需要两个变量。")
    else:
        result = remember(
            "correlations", (version, method), lambda: correlations(data, variables, method)
        )
        tables.append(result.table)
        show_paper_table(result.table)
        if len(variables) <= 12:
            show_figure(
                plot_correlation_heatmap(result.frame), "相关系数热力图，数字与上面的表格相同"
            )
with distribution:
    shown = st.selectbox("查看哪个变量", variables, key=f"describe_histogram_{key}")
    if data[shown].notna().any():
        show_figure(plot_histogram(data[shown]), f"{shown} 的直方图")
        st.caption(f"{plain(shown)} 的分布，纵轴为观测数。")
    else:
        st.info("这个变量全部缺失。")
with groups:
    few = [str(name) for name in data.columns if 2 <= data[name].nunique() <= MAX_GROUPS]
    group = choose("分组变量", few, key=f"describe_group_{key}")
    if group:
        try:
            result = remember("groups", (version, group), lambda: by_group(data, group, variables))
        except FinEconError as error:
            show_error(error, "无法比较")
        else:
            tables.append(result.table)
            show_numbers(result.frame, f"按 {group} 分组的均值")
            st.caption("均值差异只是描述，不代表因果效应。")

offer_downloads(
    tables_report("描述统计", tables, workspace.source, workspace.prepared), "descriptive"
)
