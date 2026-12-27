"""Regression page: OLS and panel fixed effects."""

from typing import cast

import streamlit as st

from fin_econometrics.app.analysis import COVARIANCES, METHOD_NAMES, Method, Specification
from fin_econometrics.app.ui import (
    choose,
    choose_many,
    estimate,
    require_workspace,
    show_latest,
    source_key,
    switch,
)

ERRORS = {
    "ols": ["cluster", "HC1", "HC3", "conventional"],
    "fixed_effects": ["cluster", "robust", "driscoll-kraay"],
}

workspace = require_workspace()
key, entity, time = source_key(workspace.source), workspace.entity, workspace.time
columns = [str(name) for name in workspace.frame.columns]

method = cast(
    Method,
    switch("方法", {name: METHOD_NAMES[name] for name in ERRORS}, key="regression_method"),
)
if method == "fixed_effects" and not (entity and time):
    st.warning("面板固定效应需要个体变量和时间变量，请先在“数据”页面选择。")
    st.stop()

outcome = choose("被解释变量", workspace.numeric, key=f"regression_outcome_{key}")
regressors = choose_many(
    "解释变量和控制变量",
    [name for name in workspace.numeric if name != outcome],
    key=f"regression_regressors_{key}",
)
categories: tuple[str, ...] = ()
effects: tuple[str, ...] = ()
left, right = st.columns(2)
with left:
    if method == "ols":
        categories = choose_many(
            "以虚拟变量加入的分类变量",
            [name for name in columns if name not in (outcome, *regressors)],
            key=f"regression_categories_{key}",
            help="例如行业或年份：每个取值一个虚拟变量，系数不列在表中。",
        )
    else:
        names = {"entity": f"个体（{entity}）", "time": f"时间（{time}）"}
        effects = tuple(
            st.multiselect(
                "固定效应",
                list(names),
                default=list(names),
                format_func=lambda name: names[name],
                key=f"regression_effects_{key}",
                persist_state="session",
            )
        )
with right:
    options = ERRORS[method]
    covariance = st.selectbox(
        "标准误",
        options,
        index=0 if entity else options.index("HC1"),
        format_func=lambda name: COVARIANCES[name],
        key=f"regression_errors_{method}_{key}",
        persist_state="session",
        help="同一个体的多期观测通常相关，面板数据一般按个体聚类。",
    )
    cluster: tuple[str, ...] = ()
    if covariance == "cluster":
        cluster = choose_many(
            "聚类变量（最多两个）",
            columns,
            key=f"regression_cluster_{key}",
            default=[entity],
            max_selections=2,
            help="选择冲击或处理发生的层级。聚类太少（例如少于 40 个）时标准误不可靠。",
        )

panel = method == "fixed_effects"
spec = Specification(
    method=method,
    outcome=outcome,
    regressors=regressors,
    categories=categories,
    entity=entity if panel else "",
    time=time if panel else "",
    effects=effects,
    covariance=covariance,
    cluster=cluster,
)
if st.button("运行", type="primary", icon=":material/play_arrow:", key="run_regression"):
    estimate(workspace, spec, "regression")
show_latest(workspace, spec, "regression")
