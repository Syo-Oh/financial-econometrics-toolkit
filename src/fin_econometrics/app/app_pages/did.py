"""Difference-in-differences page."""

from typing import cast

import streamlit as st

from fin_econometrics.app.analysis import METHOD_NAMES, Method, Specification, describe_rollout
from fin_econometrics.app.datafile import binary_columns
from fin_econometrics.app.ui import (
    choose,
    choose_many,
    estimate,
    plain,
    remember,
    require_workspace,
    show_error,
    show_latest,
    source_key,
    switch,
)
from fin_econometrics.utils.exceptions import FinEconError

METHODS = {
    "did_2x2": "比较两组在政策前后的变化。需要两列 0/1 变量：是否属于处理组、是否在政策之后。",
    "twfe": "所有处理组同时受到政策影响时使用。需要一列 0/1 变量：该个体在当期是否已受到处理。",
    "event_study": "查看效应随时间的变化，并检查处理之前两组的走势是否相同。",
    "callaway_santanna": "各个体在不同时间受到处理时使用：只与尚未或从未受到处理的个体比较。",
}
CONTROLS = {
    "never_treated": "从未受到处理的个体",
    "not_yet_treated": "尚未受到处理的个体（包括从未受到处理的）",
}

workspace = require_workspace()
key, entity, time = source_key(workspace.source), workspace.entity, workspace.time
method = cast(
    Method,
    switch("方法", {name: METHOD_NAMES[name] for name in METHODS}, key="did_method"),
)
st.caption(METHODS[method])
if method != "did_2x2" and not (entity and time):
    st.warning("这种方法需要个体变量和时间变量，请先在“数据”页面选择。")
    st.stop()
binary = binary_columns(workspace.frame)
if not binary:
    st.warning("数据中没有只包含 0 和 1 的列，无法指定处理变量。请先在文件中生成它。")
    st.stop()

group = post = treatment = control_group = ""
window = rollout = None
if method == "did_2x2":
    left, right = st.columns(2)
    with left:
        group = choose("处理组（1 = 处理组）", binary, key=f"did_group_{key}")
    with right:
        post = choose("政策后（1 = 政策之后）", binary, key=f"did_post_{key}")
else:
    treatment = choose(
        "处理变量（1 = 当期已受到处理）",
        binary,
        key=f"did_treatment_{key}",
        help="处理开始之后必须一直为 1。",
    )
    if treatment:
        try:
            rollout = remember(
                "rollout",
                (key, workspace.choices, treatment, entity),
                lambda: describe_rollout(workspace.frame, treatment, entity=entity, time=time),
            )
        except FinEconError as error:
            show_error(error, "这个处理变量不能用于当前方法")
            st.stop()
        st.caption(plain(rollout.text))
        if rollout.staggered and method != "callaway_santanna":
            st.info("处理分批开始，建议以 Callaway–Sant'Anna 的结果为主，当前方法作为对照。")

used = (group, post, treatment)
outcome = choose(
    "被解释变量", [n for n in workspace.numeric if n not in used], key=f"did_outcome_{key}"
)
controls = choose_many(
    "控制变量（可以不选）",
    [name for name in workspace.numeric if name not in (outcome, entity, time, *used)],
    key=f"did_controls_{key}",
    help="只选择不受政策影响的变量；受政策影响的变量会带来偏误。",
)
if method == "event_study" and rollout is not None:
    left, right = st.columns(2)
    leads = left.number_input(
        "处理之前显示几期",
        1,
        max(rollout.leads, 1),
        min(max(rollout.leads, 1), 4),
        key=f"did_leads_{key}",
        persist_state="session",
    )
    lags = right.number_input(
        "处理之后显示几期",
        0,
        max(rollout.lags, 0),
        min(max(rollout.lags, 0), 5),
        key=f"did_lags_{key}",
        persist_state="session",
        help="更早和更晚的时期合并到两端。",
    )
    window = (-int(leads), int(lags))

cluster: tuple[str, ...] = ()
if method == "callaway_santanna":
    control_group = st.radio(
        "对照组",
        list(CONTROLS),
        format_func=lambda name: CONTROLS[name],
        key="did_control_group",
        persist_state="session",
    )
    st.caption("标准误按个体聚类。")
else:
    cluster = choose_many(
        "聚类变量（最多两个）",
        [str(name) for name in workspace.frame.columns],
        key=f"did_cluster_{key}",
        default=[entity],
        max_selections=2,
        help="按政策实施的层级聚类，例如政策按省份实施就选省份。",
    )

panel = method != "did_2x2"
spec = Specification(
    method=method,
    outcome=outcome,
    regressors=controls,
    entity=entity if panel else "",
    time=time,
    covariance="cluster" if cluster else ("HC1" if method == "did_2x2" else ""),
    cluster=cluster,
    treatment=treatment,
    group=group,
    post=post,
    window=window,
    control_group=control_group,
)
if st.button("运行", type="primary", icon=":material/play_arrow:", key="run_did"):
    estimate(workspace, spec, "did")
show_latest(workspace, spec, "did")
